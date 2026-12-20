//! Unified sigma schedule specifications (`SigmaScheduleSpec` / `SchedulerSpec`), SDXL
//! `scaled_linear` schedules (`Uniform`, `Karras`, `Exponential`, `Beta`), logit-normal quantile
//! schedules (`ndtri_f64`), and double-shifted UniPC schedules.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::TimestepSchedule;
use crate::{Error, Result};

/// Standard normal inverse CDF `Phi^{-1}(u)` (`torch.special.ndtri`) via Acklam's approximation
/// (max relative error `< 1.15e-9` on `(0, 1)`).
#[allow(clippy::excessive_precision)]
pub fn ndtri_f64(u: f64) -> f64 {
    if u.is_nan() { return f64::NAN; }
    if u <= 0.0 { return f64::NEG_INFINITY; }
    if u >= 1.0 { return f64::INFINITY; }
    const A: [f64; 6] = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239];
    const B: [f64; 5] = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
    const C: [f64; 6] = [-7.784894002430293e-3, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
    let tail = |q: f64| (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    if u < 0.02425 {
        tail((-2.0 * u.ln()).sqrt())
    } else if u <= 0.97575 {
        let (q, r) = (u - 0.5, (u - 0.5) * (u - 0.5));
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - u).ln()).sqrt())
    }
}

#[allow(clippy::excessive_precision)]
fn ln_gamma_f64(z: f64) -> f64 {
    const C: [f64; 9] = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.3234287776531,
        -176.6150291621406, 12.507343278686905, -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let x = C[0] + C.iter().enumerate().skip(1).map(|(i, &c)| c / (z + i as f64)).sum::<f64>();
    0.5 * std::f64::consts::TAU.ln() + (z + 0.5) * (z + 7.5).ln() - (z + 7.5) + x.ln()
}

fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 { return 0.0; }
    if x >= 1.0 { return 1.0; }
    let cf = |a: f64, b: f64, x: f64| -> f64 {
        let nz = |v: f64| if v.abs() < 1e-300 { 1e-300 } else { v };
        let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
        let (mut c, mut d) = (1.0, 1.0 / nz(1.0 - qab * x / qap));
        let mut h = d;
        for m in 1..=200 {
            let (mf, m2) = (m as f64, 2.0 * (m as f64));
            for aa in [mf * (b - mf) * x / ((qam + m2) * (a + m2)), -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))] {
                d = 1.0 / nz(1.0 + aa * d);
                c = nz(1.0 + aa / c);
                let del = d * c;
                h *= del;
                if (del - 1.0).abs() < 3e-15 { return h; }
            }
        }
        h
    };
    let ln_beta = ln_gamma_f64(a) + ln_gamma_f64(b) - ln_gamma_f64(a + b);
    let front = (a * x.ln() + b * (1.0 - x).ln() - ln_beta).exp();
    if x < (a + 1.0) / (a + b + 2.0) { front * cf(a, b, x) / a } else { 1.0 - front * cf(b, a, 1.0 - x) / b }
}

/// Inverse regularized incomplete Beta CDF `I_x^{-1}(alpha, beta)` (`scipy.stats.beta.ppf`) in FP64.
pub fn beta_ppf_f64(p: f64, alpha: f64, beta: f64) -> f64 {
    if p <= 0.0 { return 0.0; }
    if p >= 1.0 { return 1.0; }
    if (alpha - beta).abs() < 1e-15 && (p - 0.5).abs() < 1e-15 { return 0.5; }
    let ln_beta = ln_gamma_f64(alpha) + ln_gamma_f64(beta) - ln_gamma_f64(alpha + beta);
    let (mut lo, mut hi, mut x) = (0.0_f64, 1.0_f64, p.clamp(1e-6, 1.0 - 1e-6));
    for _ in 0..64 {
        let f = regularized_incomplete_beta(x, alpha, beta) - p;
        if f.abs() < 1e-13 || (hi - lo) < 1e-14 { break; }
        if f < 0.0 { lo = x; } else { hi = x; }
        let pdf = ((alpha - 1.0) * x.ln() + (beta - 1.0) * (1.0 - x).ln() - ln_beta).exp();
        let cand = if pdf > 1e-300 && pdf.is_finite() { x - f / pdf } else { 0.5 * (lo + hi) };
        x = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
    }
    x
}

/// Exact `scaled_linear` discrete `alphas_cumprod[0..num_train_timesteps]` table in FP64.
pub fn scaled_linear_alphas_cumprod(num_train_timesteps: usize, beta_start: f64, beta_end: f64) -> Vec<f64> {
    let (n, b0, b1, mut prod) = (num_train_timesteps.max(2), beta_start.sqrt(), beta_end.sqrt(), 1.0_f64);
    (0..n).map(|i| { prod *= 1.0 - (b0 + (b1 - b0) * (i as f64) / ((n - 1) as f64)).powi(2); prod }).collect()
}

/// Convert `alphas_cumprod` into training sigmas `sqrt((1 - alpha_bar) / alpha_bar)`.
pub fn alphas_cumprod_to_sigmas(alphas_cumprod: &[f64]) -> Vec<f64> {
    alphas_cumprod.iter().map(|&ab| ((1.0 - ab) / ab).sqrt()).collect()
}

/// VP-SDE `(alpha_t, sigma_t)`: `alpha_t = 1 / sqrt(sigma^2 + 1)`, `sigma_t = sigma * alpha_t`.
#[inline]
pub fn sigma_to_alpha_sigma_t(sigma: f64) -> (f64, f64) {
    let a = 1.0 / (sigma * sigma + 1.0).sqrt();
    (a, sigma * a)
}

/// VP-SDE log-SNR `lambda_t = ln(alpha_t) - ln(sigma_t)` (`+inf` when `sigma <= 0.0`).
#[inline]
pub fn sigma_to_lambda_vp(sigma: f64) -> f64 {
    if sigma <= 0.0 { return f64::INFINITY; }
    let (a, s) = sigma_to_alpha_sigma_t(sigma);
    a.ln() - s.ln()
}

/// Exact `EulerDiscreteScheduler.scale_model_input` multiplier: `1 / sqrt(sigma^2 + 1)`.
#[inline]
pub fn scale_model_input_factor(sigma: f64) -> f32 { (1.0 / (sigma * sigma + 1.0).sqrt()) as f32 }

/// Inverse log-sigma lookup matching Diffusers `EulerDiscreteScheduler._sigma_to_t`.
pub fn sigma_to_timestep_log(sigma: f64, log_sigmas: &[f64]) -> f64 {
    let (ls, n) = (sigma.max(1e-12).ln(), log_sigmas.len());
    if n == 0 || ls <= log_sigmas[0] { return 0.0; }
    if ls >= log_sigmas[n - 1] { return (n - 1) as f64; }
    let hi = log_sigmas.partition_point(|&v| v < ls).min(n - 1);
    let lo = hi.saturating_sub(1);
    let w = ((ls - log_sigmas[lo]) / (log_sigmas[hi] - log_sigmas[lo]).max(1e-12)).clamp(0.0, 1.0);
    (lo as f64) * (1.0 - w) + (hi as f64) * w
}

fn interp_train_sigma(train_sigmas: &[f64], t: f64) -> f64 {
    let c = t.clamp(0.0, (train_sigmas.len() - 1) as f64);
    let lo = c.floor() as usize;
    let hi = (lo + 1).min(train_sigmas.len() - 1);
    train_sigmas[lo] * (1.0 - (c - lo as f64)) + train_sigmas[hi] * (c - lo as f64)
}

/// Sigma spacing law for discrete VP-SDE `scaled_linear` schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdxlSigmaSpacing { Uniform, Karras, Exponential, Beta }

/// Discrete timestep spacing convention matching Diffusers `EulerDiscreteScheduler` / `DDIMScheduler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdxlTimestepSpacing { Leading, Linspace, Trailing }

/// Precomputed discrete VP-SDE schedule with model timesteps, sigmas, `init_noise_sigma`, and `alphas_cumprod`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscreteSchedule {
    pub timesteps: Vec<f64>,
    pub sigmas: Vec<f64>,
    pub init_noise_sigma: f64,
    pub alphas_cumprod: Vec<f64>,
}

/// Resolution-aware logit-normal schedule (`t(u) = clamp(1 / (1 + exp(mean + std * ndtri(u))))`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogitNormalSchedule {
    pub mean: f64,
    pub std: f64,
    pub logsnr_min: f64,
    pub logsnr_max: f64,
}

impl LogitNormalSchedule {
    #[allow(clippy::too_many_arguments)]
    pub fn for_resolution(
        width: u32, height: u32, ref_w: u32, ref_h: u32,
        mu: f64, std: f64, alpha: f64, logsnr_min: f64, logsnr_max: f64,
    ) -> Self {
        let ratio = (f64::from(width) * f64::from(height)).max(1.0) / (f64::from(ref_w) * f64::from(ref_h)).max(1.0);
        Self { mean: mu + alpha * ratio.ln(), std, logsnr_min, logsnr_max }
    }

    #[inline] pub fn t_min(&self) -> f64 { 1.0 / (1.0 + (0.5 * self.logsnr_max).exp()) }
    #[inline] pub fn t_max(&self) -> f64 { 1.0 / (1.0 + (0.5 * self.logsnr_min).exp()) }

    pub fn eval_t_f32(&self, u: f64) -> f32 {
        let y = self.mean + self.std * ndtri_f64(u);
        let t_raw = if y.is_infinite() { if y.is_sign_positive() { 0.0 } else { 1.0 } }
            else if y >= 0.0 { let e = (-y).exp(); e / (1.0 + e) } else { 1.0 / (1.0 + y.exp()) };
        t_raw.clamp(self.t_min(), self.t_max()) as f32
    }

    pub fn ascending_timesteps_f32(&self, num_steps: usize) -> Vec<f32> {
        let s = num_steps.max(1);
        (0..=s).map(|k| self.eval_t_f32(f64::from(((s - k) as f32) / (s as f32)))).collect()
    }
}

/// Canonical unified sigma schedule specification covering every diffusion & flow-matching family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SigmaScheduleSpec {
    Linear,
    RationalShift { alpha: f64 },
    ExponentialShift { mu: f64 },
    Flux2EmpiricalMu { image_seq_len: usize },
    DynamicLinearShift { base_seq_len: usize, max_seq_len: usize, base_shift: f64, max_shift: f64, seq_len: usize },
    SnappedGrid { total_steps: usize, shift: f64 },
    LogitNormal { mean: f64, std: f64, logsnr_min: f64, logsnr_max: f64 },
    SdxlScaledLinear { beta_start: f64, beta_end: f64, num_train_timesteps: usize, spacing: SdxlSigmaSpacing },
    ExplicitSigmas(Vec<f64>),
}

/// Canonical alias for [`SigmaScheduleSpec`].
pub type SchedulerSpec = SigmaScheduleSpec;

impl SigmaScheduleSpec {
    pub const fn standard_logit_normal() -> Self {
        Self::LogitNormal { mean: 0.0, std: 1.0, logsnr_min: -15.0, logsnr_max: 18.0 }
    }

    pub const fn sdxl_scaled_linear(spacing: SdxlSigmaSpacing) -> Self {
        Self::SdxlScaledLinear { beta_start: 0.00085, beta_end: 0.012, num_train_timesteps: 1000, spacing }
    }

    /// Build a validated immutable [`TimestepSchedule`] for `steps` denoising steps.
    pub fn build(&self, steps: usize) -> Result<TimestepSchedule> {
        let n = steps.max(1);
        let ensure = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(Error::Config(msg.into())) };
        match self {
            Self::Linear => Ok(TimestepSchedule::linear(n)),
            &Self::RationalShift { alpha } => { ensure(alpha.is_finite() && alpha > 0.0, "RationalShift alpha must be > 0")?; Ok(TimestepSchedule::shifted_rational(n, alpha)) }
            &Self::ExponentialShift { mu } => { ensure(mu.is_finite(), "ExponentialShift mu must be finite")?; Ok(TimestepSchedule::shifted_exponential(n, mu)) }
            &Self::Flux2EmpiricalMu { image_seq_len } => Ok(TimestepSchedule::empirical_mu(n, image_seq_len, None)),
            &Self::DynamicLinearShift { base_seq_len, max_seq_len, base_shift, max_shift, seq_len } => {
                Ok(TimestepSchedule::linear_seq_shift(n, seq_len, base_seq_len, max_seq_len, base_shift, max_shift))
            }
            &Self::SnappedGrid { total_steps, shift } => { ensure(shift.is_finite() && shift > 0.0, "SnappedGrid shift must be > 0")?; Ok(TimestepSchedule::snapped_grid(n, total_steps, shift, 1.0)) }
            &Self::LogitNormal { mean, std, logsnr_min, logsnr_max } => {
                ensure(mean.is_finite() && std.is_finite() && std > 0.0 && logsnr_min.is_finite() && logsnr_max.is_finite() && logsnr_min < logsnr_max, "invalid LogitNormal params")?;
                let s = LogitNormalSchedule { mean, std, logsnr_min, logsnr_max };
                TimestepSchedule::from_sigmas(s.ascending_timesteps_f32(n).into_iter().map(|t| (1.0 - f64::from(t)).clamp(0.0, 1.0)).collect())
            }
            &Self::SdxlScaledLinear { beta_start, beta_end, num_train_timesteps, spacing } => {
                let d = build_sdxl_discrete_schedule(beta_start, beta_end, num_train_timesteps, n, spacing, SdxlTimestepSpacing::Linspace, 0, false)?;
                TimestepSchedule::from_sigmas(d.sigmas)
            }
            Self::ExplicitSigmas(sigmas) => TimestepSchedule::from_sigmas(sigmas.clone()),
        }
    }
}

fn discrete_raw_timesteps(n: usize, steps: usize, spacing: SdxlTimestepSpacing, offset: usize, round_even: bool) -> Vec<f64> {
    let rnd = |v: f64| if round_even { v.round_ties_even() } else { v.round() };
    match spacing {
        SdxlTimestepSpacing::Linspace => if steps == 1 { vec![(n - 1) as f64] } else {
            (0..steps).map(|i| { let t = ((n - 1) as f64) * (1.0 - (i as f64) / ((steps - 1) as f64)); if round_even { t.round_ties_even() } else { t } }).collect()
        },
        SdxlTimestepSpacing::Leading => (0..steps).rev().map(|i| ((i * (n / steps) + offset).min(n - 1)) as f64).collect(),
        SdxlTimestepSpacing::Trailing => (0..steps).map(|i| (rnd((n as f64) - (i as f64) * (n as f64) / (steps as f64)) - 1.0).clamp(0.0, (n - 1) as f64)).collect(),
    }
}

/// Build an exact Diffusers-compatible discrete VP-SDE schedule (`timesteps`, `sigmas` ending in
/// `0.0`, `init_noise_sigma`, and `alphas_cumprod`).
#[allow(clippy::too_many_arguments)]
pub fn build_sdxl_discrete_schedule(
    beta_start: f64, beta_end: f64, num_train_timesteps: usize, steps: usize,
    spacing: SdxlSigmaSpacing, timestep_spacing: SdxlTimestepSpacing, steps_offset: usize, round_mapped_timesteps: bool,
) -> Result<DiscreteSchedule> {
    if !beta_start.is_finite() || !beta_end.is_finite() || beta_start <= 0.0 || beta_end <= beta_start || beta_end >= 1.0 {
        return Err(Error::Config(format!("invalid scaled_linear betas: {beta_start}..{beta_end}")));
    }
    let (steps, n) = (steps.max(1), num_train_timesteps.max(2));
    let alphas_cumprod = scaled_linear_alphas_cumprod(n, beta_start, beta_end);
    let train_sigmas = alphas_cumprod_to_sigmas(&alphas_cumprod);
    let log_train: Vec<f64> = train_sigmas.iter().map(|s| s.ln()).collect();
    let raw_t = discrete_raw_timesteps(n, steps, timestep_spacing, steps_offset, false);
    let ramp = |i: usize| if steps == 1 { 0.0 } else { (i as f64) / ((steps - 1) as f64) };
    let map_t = |s: f64| { let t = sigma_to_timestep_log(s, &log_train); if round_mapped_timesteps { t.round_ties_even() } else { t } };

    let (timesteps, mut sigmas) = match spacing {
        SdxlSigmaSpacing::Uniform => { let s = raw_t.iter().map(|&t| interp_train_sigma(&train_sigmas, t)).collect(); (raw_t, s) }
        SdxlSigmaSpacing::Karras => {
            const RHO: f64 = 7.0;
            let (smin, smax) = if round_mapped_timesteps { (train_sigmas[0], train_sigmas[n - 1]) } else {
                let it: Vec<f64> = raw_t.iter().map(|&t| interp_train_sigma(&train_sigmas, t)).collect();
                (it.iter().copied().fold(f64::INFINITY, f64::min).max(1e-8), it.iter().copied().fold(0.0, f64::max))
            };
            let (lo, hi) = (smin.powf(1.0 / RHO), smax.powf(1.0 / RHO));
            let s: Vec<f64> = (0..steps).map(|i| (hi + ramp(i) * (lo - hi)).powf(RHO)).collect();
            let t = s.iter().map(|&v| map_t(v)).collect();
            (t, s)
        }
        SdxlSigmaSpacing::Exponential => {
            let (lo, hi) = (train_sigmas[0].ln(), train_sigmas[n - 1].ln());
            let s: Vec<f64> = (0..steps).map(|i| (hi + ramp(i) * (lo - hi)).exp()).collect();
            let t = s.iter().map(|&v| map_t(v)).collect();
            (t, s)
        }
        SdxlSigmaSpacing::Beta => {
            let t: Vec<f64> = (0..steps).map(|i| { let v = beta_ppf_f64(1.0 - ramp(i), 0.6, 0.6) * ((n - 1) as f64); if round_mapped_timesteps { v.round_ties_even() } else { v } }).collect();
            let s = t.iter().map(|&v| interp_train_sigma(&train_sigmas, v)).collect();
            (t, s)
        }
    };
    let sigma_max = sigmas.iter().copied().fold(0.0_f64, f64::max);
    let init_noise_sigma = match timestep_spacing {
        SdxlTimestepSpacing::Leading => (sigma_max * sigma_max + 1.0).sqrt(),
        SdxlTimestepSpacing::Linspace | SdxlTimestepSpacing::Trailing => sigma_max,
    };
    sigmas.push(0.0);
    Ok(DiscreteSchedule { timesteps, sigmas, init_noise_sigma, alphas_cumprod })
}

/// Exact double-shifted UniPC `(timesteps, sigmas)` schedule (`FlowUniPCMultistepScheduler` / HiDream-O1).
pub fn double_shifted_unipc_schedule(steps: usize, shift: f64) -> (Vec<i64>, Vec<f32>) {
    let (steps, raw, sh) = (steps.max(1), (1.0_f64 - 0.001_f64) as f32, shift as f32);
    let base_start = f64::from(sh * raw / (1.0 + (sh - 1.0) * raw));
    let (mut timesteps, mut sigmas) = (Vec::with_capacity(steps), Vec::with_capacity(steps + 1));
    for i in 0..steps {
        let s = super::rational_time_shift(shift, base_start * (1.0 - (i as f64) / (steps as f64)));
        timesteps.push((s * 1000.0) as i64);
        sigmas.push(s as f32);
    }
    sigmas.push(0.0_f32);
    (timesteps, sigmas)
}

/// Discrete integer DDIM timesteps matching Diffusers `DDIMScheduler.set_timesteps`.
pub fn ddim_timesteps(num_train_timesteps: usize, steps: usize, spacing: SdxlTimestepSpacing, steps_offset: usize) -> Vec<usize> {
    let n = num_train_timesteps.max(2);
    discrete_raw_timesteps(n, steps.max(1), spacing, steps_offset, true).into_iter().map(|t| (t as usize).min(n - 1)).collect()
}

/// Starting step index for img2img given `strength in (0.0, 1.0]`.
#[inline]
pub fn img2img_start_step(num_steps: usize, strength: f64) -> usize {
    if num_steps == 0 { 0 } else { num_steps - (((num_steps as f64) * strength.clamp(0.0, 1.0)).floor().clamp(1.0, num_steps as f64) as usize) }
}

fn linear_noise_mix(a: f64, clean: &[f32], b: f64, noise: &[f32], out: &mut [f32], name: &str) -> Result<()> {
    if clean.len() != noise.len() || clean.len() != out.len() {
        return Err(Error::Config(format!("{name} length mismatch")));
    }
    for ((dst, &c), &e) in out.iter_mut().zip(clean).zip(noise) { *dst = (a * f64::from(c) + b * f64::from(e)) as f32; }
    Ok(())
}

/// Forward-noise `clean` to VP-SDE noise level `sigma`: `alpha_t * clean + sigma_t * noise`.
pub fn vp_add_noise(clean: &[f32], noise: &[f32], sigma: f64, out: &mut [f32]) -> Result<()> {
    let (a, s) = sigma_to_alpha_sigma_t(sigma);
    linear_noise_mix(a, clean, s, noise, out, "vp_add_noise")
}

/// Forward-noise `clean` to DDIM `alpha_cumprod`: `sqrt(a) * clean + sqrt(1 - a) * noise`.
pub fn ddim_add_noise(clean: &[f32], noise: &[f32], alpha_cumprod: f64, out: &mut [f32]) -> Result<()> {
    linear_noise_mix(alpha_cumprod.sqrt(), clean, (1.0 - alpha_cumprod).sqrt(), noise, out, "ddim_add_noise")
}
