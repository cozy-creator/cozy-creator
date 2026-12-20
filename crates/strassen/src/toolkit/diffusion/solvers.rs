//! Unified diffusion solver suite (`SolverKind` + `DiffusionSolver`), exact DDIM (`eta`),
//! ancestral Euler, clipped Flash sampler, and exact numerical parity tests.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::schedules::{SdxlSigmaSpacing, sigma_to_alpha_sigma_t};
use super::{DpmPlusPlus2M, Euler, FlowMatchEuler, PredictionKind, TimestepSchedule, UniPc};
use crate::{Error, Result};

/// Unified solver family selector for [`DiffusionSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SolverKind {
    FlowMatchEuler,
    EulerDiscrete,
    EulerAncestral,
    DpmPlusPlus2M { use_sde: bool, karras: bool },
    Ddim { eta: f64 },
    UniPc { order: usize },
    FlashSampler,
}

impl SolverKind {
    #[inline]
    pub const fn default_prediction(self) -> PredictionKind {
        match self {
            Self::FlowMatchEuler | Self::UniPc { .. } | Self::FlashSampler => PredictionKind::Velocity,
            Self::EulerDiscrete | Self::EulerAncestral | Self::DpmPlusPlus2M { .. } | Self::Ddim { .. } => PredictionKind::Epsilon,
        }
    }

    #[inline]
    pub const fn recommended_sdxl_spacing(self) -> SdxlSigmaSpacing {
        match self { Self::DpmPlusPlus2M { karras: true, .. } => SdxlSigmaSpacing::Karras, _ => SdxlSigmaSpacing::Uniform }
    }
}

/// Closed-form linear update coefficients for one unclipped DDIM step:
/// `x_{t-1} = sample_coeff * x_t + model_coeff * model_output + noise_coeff * variance_noise`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DdimStepCoeffs {
    pub sample_coeff: f64,
    pub model_coeff: f64,
    pub noise_coeff: f64,
}

/// Exact Diffusers `DDIMScheduler` closed-form step coefficients from `(alpha_t, alpha_prev)`.
pub fn ddim_step_coeffs_from_alphas(alpha_t: f64, alpha_prev: f64, eta: f64, prediction: PredictionKind) -> Result<DdimStepCoeffs> {
    if !eta.is_finite() || eta < 0.0 { return Err(Error::Config(format!("DDIM eta must be finite and >= 0, got {eta}"))); }
    let (beta_t, beta_prev) = (1.0 - alpha_t, 1.0 - alpha_prev);
    let var = if beta_t <= 0.0 || alpha_prev <= 0.0 { 0.0 } else { ((beta_prev / beta_t) * (1.0 - alpha_t / alpha_prev)).max(0.0) };
    let std_dev = eta * var.sqrt();
    let dir = (1.0 - alpha_prev - std_dev * std_dev).max(0.0).sqrt();
    let (sa_t, sb_t, sa_p) = (alpha_t.sqrt(), beta_t.sqrt(), alpha_prev.sqrt());
    let (sample_coeff, model_coeff) = match prediction {
        PredictionKind::Epsilon | PredictionKind::Velocity => (sa_p / sa_t, dir - (sa_p * sb_t) / sa_t),
        PredictionKind::VPrediction => (sa_p * sa_t + dir * sb_t, dir * sa_t - sa_p * sb_t),
        PredictionKind::Sample => (dir / sb_t.max(1e-12), sa_p - (dir * sa_t) / sb_t.max(1e-12)),
    };
    Ok(DdimStepCoeffs { sample_coeff, model_coeff, noise_coeff: if eta > 0.0 && std_dev > 0.0 { std_dev } else { 0.0 } })
}

/// Exact Diffusers `DDIMScheduler.step` in-place update from `(alpha_t, alpha_prev)`.
#[allow(clippy::too_many_arguments)]
pub fn ddim_step_from_alphas_in_place(
    sample: &mut [f32], model_output: &[f32], alpha_t: f64, alpha_prev: f64,
    eta: f64, prediction: PredictionKind, clip_sample_range: Option<f64>, variance_noise: Option<&[f32]>,
) -> Result<()> {
    if sample.len() != model_output.len() || variance_noise.is_some_and(|vn| vn.len() != sample.len()) {
        return Err(Error::Config("DDIM slice length mismatch".into()));
    }
    let c = ddim_step_coeffs_from_alphas(alpha_t, alpha_prev, eta, prediction)?;
    let noise = (c.noise_coeff > 0.0).then_some(variance_noise).flatten();
    let (sa_t, sb_t, sa_p) = (alpha_t.sqrt(), (1.0 - alpha_t).sqrt(), alpha_prev.sqrt());
    let dir = (1.0 - alpha_prev - c.noise_coeff * c.noise_coeff).max(0.0).sqrt();
    for (i, (x, &mo)) in sample.iter_mut().zip(model_output).enumerate() {
        let (xf, mof) = (f64::from(*x), f64::from(mo));
        let (mut x0, eps) = match prediction {
            PredictionKind::Epsilon | PredictionKind::Velocity => ((xf - sb_t * mof) / sa_t, mof),
            PredictionKind::VPrediction => (sa_t * xf - sb_t * mof, sa_t * mof + sb_t * xf),
            PredictionKind::Sample => (mof, (xf - sa_t * mof) / sb_t.max(1e-12)),
        };
        if let Some(clip) = clip_sample_range { x0 = x0.clamp(-clip, clip); }
        *x = (sa_p * x0 + dir * eps + noise.map_or(0.0, |vn| c.noise_coeff * f64::from(vn[i]))) as f32;
    }
    Ok(())
}

/// Stochastic ancestral discrete Euler solver (`EulerAncestralDiscreteScheduler`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerAncestral {
    pub prediction: PredictionKind,
    pub eta: f64,
}

impl Default for EulerAncestral {
    fn default() -> Self { Self { prediction: PredictionKind::Epsilon, eta: 1.0 } }
}

impl EulerAncestral {
    pub const fn new(prediction: PredictionKind, eta: f64) -> Self { Self { prediction, eta } }

    pub fn step_with_noise(
        &self, latent: &mut [f32], model_output: &[f32], sigma_now: f64, sigma_next: f64, noise: Option<&[f32]>,
    ) -> Result<()> {
        if latent.len() != model_output.len() { return Err(Error::Config("EulerAncestral length mismatch".into())); }
        if !self.eta.is_finite() || self.eta < 0.0 { return Err(Error::Config("EulerAncestral eta must be finite and >= 0".into())); }
        if sigma_next <= 0.0 || self.eta == 0.0 {
            return Euler::new(self.prediction).step(latent, model_output, sigma_now, sigma_next);
        }
        let (s2, sn2) = (sigma_now * sigma_now, sigma_next * sigma_next);
        let sigma_up = (((sn2 * (s2 - sn2).max(0.0)) / s2.max(1e-24)).sqrt()).min(sigma_next) * self.eta;
        let sigma_down = (sn2 - sigma_up * sigma_up).max(0.0).sqrt();
        Euler::new(self.prediction).step(latent, model_output, sigma_now, sigma_down)?;
        if sigma_up > 0.0 {
            let eps = noise.ok_or_else(|| Error::Config("EulerAncestral requires Gaussian noise when sigma_up > 0".into()))?;
            if eps.len() != latent.len() { return Err(Error::Config("EulerAncestral noise length mismatch".into())); }
            let up = sigma_up as f32;
            for (x, &n) in latent.iter_mut().zip(eps) { *x += up * n; }
        }
        Ok(())
    }
}

/// Clipped re-noising Flash flow-matching sampler (`s_noise = 7.5, clip = 2.5` defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashSampler {
    pub s_noise: f32,
    pub clip: f32,
}

impl Default for FlashSampler {
    fn default() -> Self { Self::new(7.5, 2.5) }
}

impl FlashSampler {
    pub const fn new(s_noise: f32, clip: f32) -> Self { Self { s_noise, clip } }

    /// Predict `x0 = sample - flow * sigma_now` and re-noise to `sigma_next` with Bessel-std clipping.
    pub fn step_with_noise(
        &self, latent: &mut [f32], flow: &[f32], sigma_now: f64, sigma_next: f64, noise: Option<&[f32]>,
    ) -> Result<()> {
        if latent.len() != flow.len() { return Err(Error::Config("FlashSampler length mismatch".into())); }
        let (sigma, following) = (sigma_now as f32, sigma_next as f32);
        if following <= 0.0 {
            for (s, &f) in latent.iter_mut().zip(flow) { *s -= f * sigma; }
            return Ok(());
        }
        let eps = noise.ok_or_else(|| Error::Config("FlashSampler requires Gaussian noise when sigma_next > 0".into()))?;
        if eps.len() != latent.len() { return Err(Error::Config("FlashSampler noise length mismatch".into())); }
        let bound = (self.clip > 0.0 && eps.len() > 1).then(|| {
            let n = eps.len() as f64;
            let mean = eps.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let var = eps.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / (n - 1.0);
            self.clip * (var.sqrt() as f32)
        });
        let (one_minus, noise_mul) = (1.0 - following, following * self.s_noise);
        for ((s, &f), &raw) in latent.iter_mut().zip(flow).zip(eps) {
            *s = noise_mul * bound.map_or(raw, |b| raw.clamp(-b, b)) + one_minus * (*s - f * sigma);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct DdimTable { alphas_cumprod: Vec<f64>, final_alpha_cumprod: f64, timesteps: Vec<usize> }

/// Unified stateful diffusion solver dispatching across all [`SolverKind`] variants.
#[derive(Debug, Clone)]
pub struct DiffusionSolver {
    kind: SolverKind,
    prediction: PredictionKind,
    eta_override: Option<f64>,
    flash: FlashSampler,
    clip_sample_range: Option<f64>,
    dpm: DpmPlusPlus2M,
    unipc: UniPc,
    ddim_table: Option<DdimTable>,
}

impl DiffusionSolver {
    pub fn new(kind: SolverKind, prediction: PredictionKind) -> Self {
        let (use_sde, karras) = match kind { SolverKind::DpmPlusPlus2M { use_sde, karras } => (use_sde, karras), _ => (false, false) };
        let order = match kind { SolverKind::UniPc { order } => order.clamp(1, 2), _ => 2 };
        Self {
            kind, prediction, eta_override: None, flash: FlashSampler::default(), clip_sample_range: None,
            dpm: DpmPlusPlus2M::with_options(prediction, use_sde, karras),
            unipc: UniPc::with_order(prediction, order), ddim_table: None,
        }
    }

    pub fn from_kind(kind: SolverKind) -> Self { Self::new(kind, kind.default_prediction()) }
    pub fn with_eta(mut self, eta: f64) -> Self { self.eta_override = Some(eta); self }
    pub fn with_flash_params(mut self, s_noise: f32, clip: f32) -> Self { self.flash = FlashSampler::new(s_noise, clip); self }
    pub fn with_lower_order_final(mut self, enabled: bool) -> Self { self.dpm.set_lower_order_final(enabled); self }
    pub fn with_clip_sample(mut self, range: Option<f64>) -> Self { self.clip_sample_range = range; self }

    pub fn with_ddim_schedule(mut self, alphas_cumprod: Vec<f64>, timesteps: Vec<usize>, set_alpha_to_one: bool) -> Self {
        let final_alpha_cumprod = if set_alpha_to_one { 1.0 } else { alphas_cumprod.first().copied().unwrap_or(1.0) };
        self.ddim_table = Some(DdimTable { alphas_cumprod, final_alpha_cumprod, timesteps });
        self
    }

    #[inline] pub const fn kind(&self) -> SolverKind { self.kind }
    #[inline] pub const fn prediction(&self) -> PredictionKind { self.prediction }
    pub fn reset(&mut self) { self.dpm.reset(); self.unipc.reset(); }

    fn effective_ddim_eta(&self) -> f64 {
        self.eta_override.unwrap_or(match self.kind { SolverKind::Ddim { eta } => eta, _ => 0.0 })
    }

    fn ddim_alphas_for_step(&self, step_idx: usize) -> Result<(f64, f64)> {
        let tbl = self.ddim_table.as_ref().ok_or_else(|| Error::Config("requires with_ddim_schedule(...)".into()))?;
        if step_idx >= tbl.timesteps.len() { return Err(Error::Config(format!("DDIM step_idx {step_idx} out of bounds"))); }
        let t = tbl.timesteps[step_idx];
        let prev = (t as isize) - ((tbl.alphas_cumprod.len() / tbl.timesteps.len()) as isize);
        Ok((tbl.alphas_cumprod[t], if prev >= 0 { tbl.alphas_cumprod[prev as usize] } else { tbl.final_alpha_cumprod }))
    }

    pub fn ddim_step_coeffs(&self, step_idx: usize) -> Result<DdimStepCoeffs> {
        let (a_t, a_p) = self.ddim_alphas_for_step(step_idx)?;
        ddim_step_coeffs_from_alphas(a_t, a_p, self.effective_ddim_eta(), self.prediction)
    }

    pub fn step(&mut self, latent: &mut [f32], model_output: &[f32], sigma_now: f64, sigma_next: f64) -> Result<()> {
        self.step_with_noise(latent, model_output, sigma_now, sigma_next, None)
    }

    pub fn step_with_noise(
        &mut self, latent: &mut [f32], model_output: &[f32], sigma_now: f64, sigma_next: f64, noise: Option<&[f32]>,
    ) -> Result<()> {
        match self.kind {
            SolverKind::FlowMatchEuler => FlowMatchEuler.step(latent, model_output, sigma_now, sigma_next),
            SolverKind::EulerDiscrete => Euler::new(self.prediction).step(latent, model_output, sigma_now, sigma_next),
            SolverKind::EulerAncestral => EulerAncestral::new(self.prediction, self.eta_override.unwrap_or(1.0))
                .step_with_noise(latent, model_output, sigma_now, sigma_next, noise),
            SolverKind::DpmPlusPlus2M { .. } => self.dpm.step_with_noise(latent, model_output, sigma_now, sigma_next, noise, false),
            SolverKind::Ddim { .. } => {
                let ((a_t, _), (a_n, _)) = (sigma_to_alpha_sigma_t(sigma_now), sigma_to_alpha_sigma_t(sigma_next));
                ddim_step_from_alphas_in_place(
                    latent, model_output, a_t * a_t, if sigma_next <= 0.0 { 1.0 } else { a_n * a_n },
                    self.effective_ddim_eta(), self.prediction, self.clip_sample_range, noise,
                )
            }
            SolverKind::UniPc { .. } => self.unipc.step(latent, model_output, sigma_now, sigma_next),
            SolverKind::FlashSampler => self.flash.step_with_noise(latent, model_output, sigma_now, sigma_next, noise),
        }
    }

    pub fn step_indexed(
        &mut self, latent: &mut [f32], model_output: &[f32],
        schedule: Option<&TimestepSchedule>, step_idx: usize, noise: Option<&[f32]>,
    ) -> Result<()> {
        if matches!(self.kind, SolverKind::Ddim { .. }) && self.ddim_table.is_some() {
            let (a_t, a_p) = self.ddim_alphas_for_step(step_idx)?;
            return ddim_step_from_alphas_in_place(
                latent, model_output, a_t, a_p, self.effective_ddim_eta(), self.prediction, self.clip_sample_range, noise,
            );
        }
        let sched = schedule.ok_or_else(|| Error::Config("step_indexed requires TimestepSchedule".into()))?;
        let (s_now, s_next) = sched.step_pair(step_idx).ok_or_else(|| Error::Config("step_idx out of bounds".into()))?;
        if matches!(self.kind, SolverKind::DpmPlusPlus2M { .. }) {
            let force_first = step_idx + 1 == sched.steps() && sched.steps() < 15 && self.dpm.lower_order_final();
            return self.dpm.step_with_noise(latent, model_output, s_now, s_next, noise, force_first);
        }
        self.step_with_noise(latent, model_output, s_now, s_next, noise)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::diffusion::schedules::*;
    use crate::toolkit::diffusion::{CfgArgs, SinusoidalTimestepConfig, cfg_blend_f32, sinusoidal_timestep_embedding};

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() <= tol, "{label}[{i}]: got={a:.8}, want={e:.8}");
        }
    }

    #[test]
    fn all_sigma_schedule_spec_variants_match_exact_references() {
        let lin = SchedulerSpec::Linear.build(10).unwrap();
        assert_eq!((lin.steps(), lin.sigmas()[0], *lin.sigmas().last().unwrap()), (10, 1.0, 0.0));
        let klein = SigmaScheduleSpec::RationalShift { alpha: 16.0 }.build(4).unwrap();
        for (a, e) in klein.sigmas().iter().zip([1.0, 48.0 / 49.0, 16.0 / 17.0, 16.0 / 19.0, 0.0]) { assert!((a - e).abs() < 1e-12); }
        let exp = SigmaScheduleSpec::ExponentialShift { mu: 1.15 }.build(8).unwrap();
        assert!((exp.sigmas()[4] - (1.15_f64.exp() / (1.15_f64.exp() + 1.0))).abs() < 1e-12);
        let flux2 = SigmaScheduleSpec::Flux2EmpiricalMu { image_seq_len: 4096 }.build(28).unwrap();
        assert_eq!((flux2.steps(), flux2.sigmas()[0], *flux2.sigmas().last().unwrap()), (28, 1.0, 0.0));
        assert!(flux2.sigmas().windows(2).all(|w| w[0] > w[1]));
        let qwen = SigmaScheduleSpec::DynamicLinearShift { base_seq_len: 256, max_seq_len: 8192, base_shift: 0.5, max_shift: 0.9, seq_len: 4096 }
            .build(20).unwrap().stretch_to_terminal(0.02).unwrap();
        assert!((qwen.sigmas()[19] - 0.02).abs() < 1e-12 && qwen.sigmas()[20] == 0.0);
        let moss = SigmaScheduleSpec::SnappedGrid { total_steps: 1000, shift: 5.0 }.build(20).unwrap();
        assert_eq!(*moss.sigmas().last().unwrap(), 0.0);
        assert!(moss.sigmas().windows(2).all(|w| w[0] > w[1]));

        assert!(ndtri_f64(0.5).abs() < 1e-9 && (ndtri_f64(0.8413447460685429) - 1.0).abs() < 1e-7);
        let ln = LogitNormalSchedule::for_resolution(1024, 1024, 512, 512, 1.25, 2.25, 0.25, -15.0, 18.0);
        let ln_s = SigmaScheduleSpec::LogitNormal { mean: ln.mean, std: ln.std, logsnr_min: ln.logsnr_min, logsnr_max: ln.logsnr_max }.build(12).unwrap();
        assert!(ln_s.sigmas().windows(2).all(|w| w[0] > w[1]));
        for (s, t) in ln_s.sigmas().iter().zip(ln.ascending_timesteps_f32(12)) { assert!((s - (1.0 - f64::from(t))).abs() < 1e-12); }

        for p in [0.1, 0.25, 0.5, 0.75, 0.9] {
            assert!((beta_ppf_f64(p, 1.0, 1.0) - p).abs() < 1e-11 && (beta_ppf_f64(p, 2.0, 1.0) - p.sqrt()).abs() < 1e-11);
            assert!((beta_ppf_f64(p, 0.5, 0.5) - (std::f64::consts::FRAC_PI_2 * p).sin().powi(2)).abs() < 1e-10);
            assert!((beta_ppf_f64(p, 0.6, 0.6) + beta_ppf_f64(1.0 - p, 0.6, 0.6) - 1.0).abs() < 1e-11);
        }
        for sp in [SdxlSigmaSpacing::Uniform, SdxlSigmaSpacing::Karras, SdxlSigmaSpacing::Exponential, SdxlSigmaSpacing::Beta] {
            let s = SigmaScheduleSpec::sdxl_scaled_linear(sp).build(30).unwrap();
            assert_eq!((s.steps(), s.sigmas()[30]), (30, 0.0));
            assert!((s.sigmas()[0] - 14.61464691).abs() < 2e-5 && (s.sigmas()[29] - 0.02916753).abs() < 2e-5);
            assert!(s.sigmas().windows(2).all(|w| w[0] > w[1]), "{sp:?}");
        }
        let exp_s = SigmaScheduleSpec::sdxl_scaled_linear(SdxlSigmaSpacing::Exponential).build(10).unwrap();
        let r0 = exp_s.sigmas()[1] / exp_s.sigmas()[0];
        assert!((1..9).all(|i| ((exp_s.sigmas()[i + 1] / exp_s.sigmas()[i]) - r0).abs() < 1e-12));
        let custom = [1.0, 0.6509, 0.4374, 0.2932, 0.0];
        assert_eq!(SigmaScheduleSpec::ExplicitSigmas(custom.to_vec()).build(99).unwrap().sigmas(), &custom);
    }

    #[test]
    fn dpmpp_2m_karras_and_sde_match_sdxl_diffusers_reference() {
        let d = build_sdxl_discrete_schedule(0.00085, 0.012, 1000, 30, SdxlSigmaSpacing::Karras, SdxlTimestepSpacing::Linspace, 0, true).unwrap();
        assert_eq!(d.timesteps, [999., 975., 949., 923., 894., 863., 830., 795., 757., 716., 672., 624., 572., 517., 458., 397., 334., 273., 214., 162., 117., 80., 53., 33., 20., 11., 6., 3., 1., 0.]);
        let sched = TimestepSchedule::from_sigmas(d.sigmas).unwrap();
        let (c_vec, x_init) = ([0.3_f32, -0.7, 0.5, -0.2], [1.2_f32, -0.8, 0.4, -1.5]);
        for (pred, refs) in [
            (PredictionKind::Epsilon, [(0usize, [1.1934689_f32, -0.6624998, 0.2913061, -1.5384371]), (1, [1.1934929, -0.5362273, 0.1902833, -1.5826682]), (14, [1.3214376, 1.4804136, -1.4486184, -2.4782763]), (29, [0.8555319, 1.8528782, -1.6534088, -1.9175456])]),
            (PredictionKind::VPrediction, [(0, [1.186918, -0.7821895, 0.388368, -1.4868288]), (1, [1.1722659, -0.7627283, 0.3757295, -1.4719063]), (14, [0.6262465, -0.1067894, -0.0398178, -0.8915559]), (29, [0.1750464, 0.4116635, -0.3643402, -0.4037345])]),
        ] {
            let mut solver = DiffusionSolver::new(SolverKind::DpmPlusPlus2M { use_sde: false, karras: true }, pred);
            let mut x = x_init.to_vec();
            for i in 0..sched.steps() {
                let sig = sched.sigmas()[i] as f32;
                let mo: Vec<f32> = x.iter().zip(c_vec).map(|(&xv, cv)| 0.6 * xv + cv * (1.0 + 0.05 * sig)).collect();
                solver.step_indexed(&mut x, &mo, Some(&sched), i, None).unwrap();
                if let Some(&(_, want)) = refs.iter().find(|&&(s, _)| s == i) { assert_close(&x, &want, 5e-5, &format!("dpm2m_{pred:?}_{i}")); }
            }
        }
        let mut sde = DiffusionSolver::new(SolverKind::DpmPlusPlus2M { use_sde: true, karras: true }, PredictionKind::Epsilon);
        let (noise, mo0) = ([0.25_f32, -0.5, 0.75, -1.0], [0.1_f32, -0.2, 0.3, -0.4]);
        let mut x_sde = x_init.to_vec();
        assert!(sde.step_indexed(&mut x_sde, &mo0, Some(&sched), 0, None).is_err());
        sde.step_indexed(&mut x_sde, &mo0, Some(&sched), 0, Some(&noise)).unwrap();
        let ((a0, s0), (a1, s1)) = (sigma_to_alpha_sigma_t(sched.sigmas()[0]), sigma_to_alpha_sigma_t(sched.sigmas()[1]));
        let h = sigma_to_lambda_vp(sched.sigmas()[1]) - sigma_to_lambda_vp(sched.sigmas()[0]);
        let e2 = -(-2.0 * h).exp_m1();
        let want: Vec<f32> = (0..4).map(|k| ((s1 / s0) * (-h).exp() * f64::from(x_init[k]) + a1 * e2 * ((f64::from(x_init[k]) - s0 * f64::from(mo0[k])) / a0) + s1 * e2.sqrt() * f64::from(noise[k])) as f32).collect();
        assert_close(&x_sde, &want, 1e-6, "dpm2m_sde_step0");
    }

    #[test]
    fn ddim_euler_discrete_and_ancestral_match_sdxl_reference() {
        let alphas = scaled_linear_alphas_cumprod(1000, 0.00085, 0.012);
        let ts = ddim_timesteps(1000, 30, SdxlTimestepSpacing::Leading, 1);
        assert_eq!((ts[0], ts[1], ts[28], ts[29]), (958, 925, 34, 1));
        let (x0_t, eps_t, vn) = ([0.5_f32, -1.25, 0.75, 2.0], [-0.4_f32, 0.8, 0.2, -0.6], [0.3_f32, -0.9, 1.1, -0.2]);
        for eta in [0.0, 1.0] {
            let mut se = DiffusionSolver::new(SolverKind::Ddim { eta }, PredictionKind::Epsilon).with_ddim_schedule(alphas.clone(), ts.clone(), false);
            let mut sv = DiffusionSolver::new(SolverKind::Ddim { eta }, PredictionKind::VPrediction).with_ddim_schedule(alphas.clone(), ts.clone(), false);
            for i in [0usize, 15, 29] {
                let a = alphas[ts[i]];
                let mut x_t = [0.0_f32; 4];
                ddim_add_noise(&x0_t, &eps_t, a, &mut x_t).unwrap();
                let v: Vec<f32> = x0_t.iter().zip(eps_t).map(|(&x0, e)| (a.sqrt() * f64::from(e) - (1.0 - a).sqrt() * f64::from(x0)) as f32).collect();
                let (mut xe, mut xv, n_opt) = (x_t.to_vec(), x_t.to_vec(), (eta > 0.0).then_some(vn.as_slice()));
                se.step_indexed(&mut xe, &eps_t, None, i, n_opt).unwrap();
                sv.step_indexed(&mut xv, &v, None, i, n_opt).unwrap();
                assert_close(&xe, &xv, 1e-6, "ddim_eps_vs_v");
                let c = se.ddim_step_coeffs(i).unwrap();
                let lin: Vec<f32> = (0..4).map(|k| x_t[k] * c.sample_coeff as f32 + eps_t[k] * c.model_coeff as f32 + if c.noise_coeff > 0.0 { vn[k] * c.noise_coeff as f32 } else { 0.0 }).collect();
                assert_close(&xe, &lin, 1e-6, "ddim_coeffs");
            }
        }
        let sdxl = build_sdxl_discrete_schedule(0.00085, 0.012, 1000, 20, SdxlSigmaSpacing::Uniform, SdxlTimestepSpacing::Leading, 1, false).unwrap();
        assert_eq!((sdxl.timesteps[0], sdxl.timesteps[19]), (951.0, 1.0));
        let sched = TimestepSchedule::from_sigmas(sdxl.sigmas).unwrap();
        for pred in [PredictionKind::Epsilon, PredictionKind::VPrediction] {
            let mut s = DiffusionSolver::new(SolverKind::EulerDiscrete, pred);
            let mut x: Vec<f32> = x0_t.iter().zip(eps_t).map(|(&x0, e)| x0 + (sched.sigmas()[0] as f32) * e).collect();
            for i in 0..sched.steps() {
                let (sg, inv) = (sched.sigmas()[i], f64::from(scale_model_input_factor(sched.sigmas()[i])));
                let mo: Vec<f32> = x.iter().zip(x0_t).map(|(&xi, x0)| {
                    let e = (f64::from(xi) - f64::from(x0)) / sg;
                    if pred == PredictionKind::Epsilon { e as f32 } else { (inv * (e - sg * f64::from(x0))) as f32 }
                }).collect();
                s.step_indexed(&mut x, &mo, Some(&sched), i, None).unwrap();
            }
            assert_close(&x, &x0_t, 1e-4, "euler_discrete");
        }
        let (mut a, mut b, mut c) = (x0_t.to_vec(), x0_t.to_vec(), x0_t.to_vec());
        DiffusionSolver::new(SolverKind::EulerAncestral, PredictionKind::Epsilon).with_eta(0.0).step(&mut a, &eps_t, 5.0, 3.0).unwrap();
        DiffusionSolver::new(SolverKind::EulerDiscrete, PredictionKind::Epsilon).step(&mut b, &eps_t, 5.0, 3.0).unwrap();
        assert_close(&a, &b, 1e-6, "ea0_eq_ed");
        DiffusionSolver::from_kind(SolverKind::EulerAncestral).step_with_noise(&mut c, &eps_t, 5.0, 3.0, Some(&vn)).unwrap();
        let (s_up, s_dn) = ((9.0_f64 * 16.0 / 25.0).sqrt(), (9.0_f64 - 9.0 * 16.0 / 25.0).sqrt());
        assert_close(&c, &(0..4).map(|k| x0_t[k] + eps_t[k] * (s_dn - 5.0) as f32 + (s_up as f32) * vn[k]).collect::<Vec<_>>(), 1e-6, "ea1_exact");
    }

    #[test]
    fn unipc_flash_flow_euler_and_canonical_helpers_match_hidream_reference() {
        let (ts, sigs_f32) = double_shifted_unipc_schedule(10, 3.0);
        assert_eq!((ts.len(), sigs_f32.len(), ts[0]), (10, 11, 999));
        let sched = TimestepSchedule::from_sigmas(sigs_f32.iter().map(|&s| f64::from(s)).collect()).unwrap();
        let (x0_t, eps) = ([0.25_f32, -0.5, 0.75, -0.1], [1.0_f32, -1.5, 0.5, 2.0]);
        let init: Vec<f32> = x0_t.iter().zip(eps).map(|(&x0, e)| (1.0 - sigs_f32[0]) * x0 + sigs_f32[0] * e).collect();
        let (mut z_u, mut z_f) = (init.clone(), init);
        let mut unipc = DiffusionSolver::new(SolverKind::UniPc { order: 2 }, PredictionKind::Velocity);
        let mut fm = DiffusionSolver::from_kind(SolverKind::FlowMatchEuler);
        for (i, &s) in sigs_f32.iter().enumerate().take(sched.steps()) {
            let fu: Vec<f32> = z_u.iter().zip(x0_t).map(|(&z, x0)| (z - x0) / s).collect();
            let ff: Vec<f32> = z_f.iter().zip(x0_t).map(|(&z, x0)| (z - x0) / s).collect();
            unipc.step_indexed(&mut z_u, &fu, Some(&sched), i, None).unwrap();
            fm.step_indexed(&mut z_f, &ff, Some(&sched), i, None).unwrap();
        }
        assert_close(&z_u, &x0_t, 1e-6, "unipc_bh2_linear");
        assert_close(&z_f, &x0_t, 1e-6, "flow_euler_linear");

        let mut u2 = DiffusionSolver::new(SolverKind::UniPc { order: 2 }, PredictionKind::Velocity);
        let mut u1 = DiffusionSolver::new(SolverKind::UniPc { order: 1 }, PredictionKind::Velocity);
        let (mut x2, mut x1) = (vec![1.0_f32, -0.5, 0.25, 0.8], vec![1.0_f32, -0.5, 0.25, 0.8]);
        for (i, &s) in sigs_f32.iter().enumerate().take(4) {
            let (f2, f1): (Vec<f32>, Vec<f32>) = (x2.iter().map(|&v| 0.4 * v + 0.1 * s).collect(), x1.iter().map(|&v| 0.4 * v + 0.1 * s).collect());
            u2.step_indexed(&mut x2, &f2, Some(&sched), i, None).unwrap();
            u1.step_indexed(&mut x1, &f1, Some(&sched), i, None).unwrap();
        }
        assert!(x2.iter().zip(&x1).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max) > 1e-4);

        let mut flash = DiffusionSolver::from_kind(SolverKind::FlashSampler);
        let (sample, flow, raw) = ([1.0_f32, -0.5, 2.0, 0.25], [0.5_f32, 0.2, -0.4, 0.1], [0.1_f32, 0.2, -0.1, 10.0]);
        let mut x_fl = sample.to_vec();
        flash.step_with_noise(&mut x_fl, &flow, 0.999, 0.987, Some(&raw)).unwrap();
        let mean = raw.iter().map(|&v| f64::from(v)).sum::<f64>() / 4.0;
        let bound = 2.5_f32 * ((raw.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / 3.0).sqrt() as f32);
        let want: Vec<f32> = (0..4).map(|k| 0.987_f32 * 7.5_f32 * raw[k].clamp(-bound, bound) + (1.0 - 0.987_f32) * (sample[k] - flow[k] * 0.999_f32)).collect();
        assert_close(&x_fl, &want, 1e-6, "flash_clipped");
        let mut x_end = sample.to_vec();
        flash.step_with_noise(&mut x_end, &flow, 0.008, 0.0, None).unwrap();
        assert_close(&x_end, &(0..4).map(|k| sample[k] - flow[k] * 0.008_f32).collect::<Vec<_>>(), 1e-6, "flash_final");

        assert_eq!(sinusoidal_timestep_embedding(&[0.0_f64], 8, SinusoidalTimestepConfig::unscaled_f64()).unwrap(), vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let mut cfg_out = [0.0_f32; 2];
        cfg_blend_f32(CfgArgs { cond: &[3.0, -1.0], uncond: &[1.0, 1.0], scale: 2.5 }, &mut cfg_out).unwrap();
        assert_close(&cfg_out, &[6.0, -4.0], 1e-6, "cfg_blend_f32");
    }
}
