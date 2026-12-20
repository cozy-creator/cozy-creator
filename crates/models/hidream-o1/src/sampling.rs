//! HiDream-O1 samplers & RNG (`packages/hidream-o1/hidream_o1/sampling.py`):
//!
//! - [`UniPCSampler`]: Wan's `FlowUniPCMultistepScheduler` (`bh2`, order 2, `x0` prediction,
//!   first-order final step, final sigma `0.0`, double-shifted sigmas).
//! - [`FlashSampler`]: HiDream's `FlashFlowMatchEulerDiscreteScheduler` on [`DEV_TIMESTEPS`]
//!   with clipped re-noising (`s_noise = 7.5`, `clip = 2.5`) sharing the initial noise RNG stream.
//! - [`DevEulerSampler`]: Diffusers' `FlowMatchEulerDiscreteScheduler` on [`DEV_TIMESTEPS`]
//!   (used for 1-reference Dev edits).
//! - [`HiDreamRng`]: deterministic Box-Muller Gaussian stream seeded at `seed + 1`.

use strassen::{Error, Result};

use crate::config::{HIDREAM_O1_DEV_FLASH_CLIP, HIDREAM_O1_DEV_FLASH_NOISE_SCALE, HIDREAM_O1_NOISE_SCALE};

/// Fixed 28 integer timesteps for HiDream-O1-Image-Dev (`DEFAULT_TIMESTEPS`).
pub const DEV_TIMESTEPS: [i64; 28] = [
    999, 987, 974, 960, 945, 929, 913, 895, 877, 857, 836, 814, 790, 764, 737, 707, 675, 640, 602,
    560, 515, 464, 409, 347, 278, 199, 110, 8,
];

/// Sampling recipe mirroring `packages/hidream-o1/hidream_o1/model.py::Recipe`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HiDreamSamplerRecipe {
    /// Full model: `UniPC-bh2` order 2 with double-shifted sigmas.
    UniPc {
        steps: usize,
        shift: f64,
        noise_scale: f32,
    },
    /// Dev model (T2I and `>= 2` references): clipped re-noising on `DEV_TIMESTEPS`.
    Flash {
        noise_scale: f32,
        clip: f32,
    },
    /// Dev model (1-reference edit): flow-match Euler on `DEV_TIMESTEPS`.
    DevEuler {
        noise_scale: f32,
    },
}

impl HiDreamSamplerRecipe {
    pub fn unipc(steps: usize, shift: f64) -> Self {
        Self::UniPc {
            steps,
            shift,
            noise_scale: HIDREAM_O1_NOISE_SCALE,
        }
    }

    pub fn dev_flash() -> Self {
        Self::Flash {
            noise_scale: HIDREAM_O1_DEV_FLASH_NOISE_SCALE,
            clip: HIDREAM_O1_DEV_FLASH_CLIP,
        }
    }

    pub fn dev_euler() -> Self {
        Self::DevEuler {
            noise_scale: HIDREAM_O1_NOISE_SCALE,
        }
    }

    pub fn noise_scale(&self) -> f32 {
        match *self {
            Self::UniPc { noise_scale, .. }
            | Self::Flash { noise_scale, .. }
            | Self::DevEuler { noise_scale } => noise_scale,
        }
    }
}

/// Deterministic stateful Gaussian RNG stream seeded at `seed + 1` (upstream convention:
/// one continuous stream supplies the initial noise and every subsequent `Flash` step).
#[derive(Debug, Clone)]
pub struct HiDreamRng {
    state: u64,
}

impl HiDreamRng {
    /// Initialize stream from user `seed` (applies upstream's `seed + 1` offset).
    pub fn from_seed(seed: u64) -> Self {
        let mut s = seed.wrapping_add(1);
        if s == 0 {
            s = 0x9E37_79B9_7F4A_7C15;
        }
        Self { state: s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Draw `len` standard normal (`N(0, 1)`) floats in `f32`.
    pub fn randn_f32(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_unit_f64().clamp(1e-15, 1.0 - 1e-15);
            let u2 = self.next_unit_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < len {
                out.push((r * theta.sin()) as f32);
            }
        }
        out
    }
}

/// Exact Wan / HiDream-O1 double-shifted UniPC `(timesteps, sigmas)` schedule
/// (`packages/hidream-o1/hidream_o1/sampling.py::UniPC.__init__`).
pub fn unipc_schedule(steps: usize, shift: f64) -> (Vec<i64>, Vec<f32>) {
    let steps = steps.max(1);
    // `base = 1.0 - np.linspace(1, 1/1000, 1000)[::-1]` in f32:
    // index 0 -> 1.0 - 0.001 = 0.999, index 999 -> 1.0 - 1.0 = 0.0.
    let base_start_raw = (1.0_f64 - 0.001_f64) as f32;
    let base_end_raw = 0.0_f32;
    let shift_f32 = shift as f32;
    let base_start = f64::from(shift_f32 * base_start_raw / (1.0 + (shift_f32 - 1.0) * base_start_raw));
    let base_end = f64::from(shift_f32 * base_end_raw / (1.0 + (shift_f32 - 1.0) * base_end_raw));

    let mut timesteps = Vec::with_capacity(steps);
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let frac = (i as f64) / (steps as f64);
        let lin = base_start + (base_end - base_start) * frac;
        let s = strassen::diffusion::rational_time_shift(shift, lin);
        timesteps.push((s * 1000.0) as i64);
        sigmas.push(s as f32);
    }
    sigmas.push(0.0_f32);
    (timesteps, sigmas)
}

/// Flow-match Euler sampler over integer timesteps (`DEV_TIMESTEPS` by default).
#[derive(Debug, Clone)]
pub struct DevEulerSampler {
    pub timesteps: Vec<i64>,
    pub sigmas: Vec<f32>,
}

impl DevEulerSampler {
    pub fn new(timesteps: &[i64]) -> Self {
        let mut sigmas = Vec::with_capacity(timesteps.len() + 1);
        for &t in timesteps {
            sigmas.push((t as f32) / 1000.0);
        }
        sigmas.push(0.0);
        Self {
            timesteps: timesteps.to_vec(),
            sigmas,
        }
    }

    pub fn dev_default() -> Self {
        Self::new(&DEV_TIMESTEPS)
    }

    pub fn step(&self, i: usize, flow: &[f32], sample: &[f32]) -> Result<Vec<f32>> {
        if flow.len() != sample.len() {
            return Err(Error::Config(format!(
                "DevEulerSampler: flow len {} != sample len {}",
                flow.len(),
                sample.len()
            )));
        }
        if i + 1 >= self.sigmas.len() {
            return Err(Error::Config(format!(
                "DevEulerSampler: step index {i} out of bounds (sigmas len {})",
                self.sigmas.len()
            )));
        }
        let dt = self.sigmas[i + 1] - self.sigmas[i];
        Ok(sample
            .iter()
            .zip(flow.iter())
            .map(|(&s, &f)| s + dt * f)
            .collect())
    }
}

/// HiDream's `FlashFlowMatchEulerDiscreteScheduler` (`s_noise = 7.5`, `clip = 2.5`).
#[derive(Debug, Clone)]
pub struct FlashSampler {
    pub timesteps: Vec<i64>,
    pub sigmas: Vec<f32>,
    pub s_noise: f32,
    pub clip: f32,
}

impl FlashSampler {
    pub fn new(timesteps: &[i64], s_noise: f32, clip: f32) -> Self {
        let mut sigmas = Vec::with_capacity(timesteps.len() + 1);
        for &t in timesteps {
            sigmas.push((t as f32) / 1000.0);
        }
        sigmas.push(0.0);
        Self {
            timesteps: timesteps.to_vec(),
            sigmas,
            s_noise,
            clip,
        }
    }

    pub fn dev_default() -> Self {
        Self::new(
            &DEV_TIMESTEPS,
            HIDREAM_O1_DEV_FLASH_NOISE_SCALE,
            HIDREAM_O1_DEV_FLASH_CLIP,
        )
    }

    /// Predict clean `x0 = sample - flow * sigma[i]` then re-noise to `sigma[i + 1]`.
    pub fn step(
        &self,
        i: usize,
        flow: &[f32],
        sample: &[f32],
        rng: &mut HiDreamRng,
    ) -> Result<Vec<f32>> {
        if flow.len() != sample.len() {
            return Err(Error::Config(format!(
                "FlashSampler: flow len {} != sample len {}",
                flow.len(),
                sample.len()
            )));
        }
        if i + 1 >= self.sigmas.len() {
            return Err(Error::Config(format!(
                "FlashSampler: step index {i} out of bounds (sigmas len {})",
                self.sigmas.len()
            )));
        }
        let sigma = self.sigmas[i];
        let following = self.sigmas[i + 1];
        let mut noise = rng.randn_f32(flow.len());
        if self.clip > 0.0 && noise.len() > 1 {
            let n = noise.len() as f64;
            let mean = noise.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            // PyTorch `Tensor.std()` uses Bessel's correction (`correction=1`).
            let var = noise
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (n - 1.0);
            let bound = self.clip * (var.sqrt() as f32);
            for v in &mut noise {
                *v = v.clamp(-bound, bound);
            }
        }
        let one_minus = 1.0 - following;
        let noise_mul = following * self.s_noise;
        Ok(sample
            .iter()
            .zip(flow.iter())
            .zip(noise.iter())
            .map(|((&s, &f), &eps)| {
                let denoised = s - f * sigma;
                noise_mul * eps + one_minus * denoised
            })
            .collect())
    }
}

/// UniPC-bh2 order-2 predictor-corrector predicting `x0` (`packages/hidream-o1/hidream_o1/sampling.py`).
#[derive(Debug, Clone)]
pub struct UniPCSampler {
    pub timesteps: Vec<i64>,
    pub sigmas: Vec<f32>,
    outputs: Vec<Vec<f32>>,
    last: Option<Vec<f32>>,
    order: usize,
}

impl UniPCSampler {
    pub fn new(steps: usize, shift: f64) -> Self {
        let (timesteps, sigmas) = unipc_schedule(steps, shift);
        Self {
            timesteps,
            sigmas,
            outputs: Vec::new(),
            last: None,
            order: 0,
        }
    }

    #[inline]
    fn lambda(&self, i: usize) -> f64 {
        let sigma = f64::from(self.sigmas[i]);
        (1.0 - sigma).ln() - sigma.ln()
    }

    /// Compute `(h_phi_1, b_h, rhos)` for `order` in `{1, 2}`.
    /// When `rks` is empty (`order == 1`), `rhos` is `[0.5]`.
    /// When `rks` has 1 element `[rk]` (`order == 2`), solves the exact 2×2 system
    /// `[[1, 1], [rk, 1]] * rho = [b0, b1]`.
    fn coefficients(h: f64, rk: Option<f64>) -> (f64, f64, [f64; 2]) {
        if !h.is_finite() {
            // Final step: sigma_t == 0 => lambda_t == +inf => h == +inf => expm1(-inf) == -1.
            return (-1.0, -1.0, [0.5, 0.0]);
        }
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = h_phi_1;
        let h_phi_k1 = h_phi_1 / hh - 1.0;
        let b0 = h_phi_k1 / b_h;
        match rk {
            None => (h_phi_1, b_h, [0.5, 0.0]),
            Some(rk_val) => {
                let h_phi_k2 = h_phi_k1 / hh - 0.5;
                let b1 = (h_phi_k2 * 2.0) / b_h;
                let det = 1.0 - rk_val;
                let rho0 = (b0 - b1) / det;
                let rho1 = (b1 - rk_val * b0) / det;
                (h_phi_1, b_h, [rho0, rho1])
            }
        }
    }

    fn update(&self, i: usize, x: &[f32], order: usize, corrected: Option<&[f32]>) -> Vec<f32> {
        let (t, s0) = if corrected.is_none() {
            (i + 1, i)
        } else {
            (i, i - 1)
        };
        let sigma_t = f64::from(self.sigmas[t]);
        let sigma_s0 = f64::from(self.sigmas[s0]);
        let alpha_t = 1.0 - sigma_t;
        let m0 = self.outputs.last().expect("UniPC m0 present");

        // Special-case exact final step (`sigma_t == 0.0`, predictor, order 1): `out = m0`.
        if sigma_t == 0.0 && corrected.is_none() && order <= 1 {
            return m0.clone();
        }

        let lambda_s0 = self.lambda(s0);
        let h = self.lambda(t) - lambda_s0;
        let rk_and_prev = if order >= 2 && self.outputs.len() >= 2 {
            let rk = (self.lambda(s0 - 1) - lambda_s0) / h;
            let prev = &self.outputs[self.outputs.len() - 2];
            Some((rk, prev))
        } else {
            None
        };

        let (h_phi_1, b_h, rhos) = Self::coefficients(h, rk_and_prev.map(|(rk, _)| rk));
        let x_scale = (sigma_t / sigma_s0) as f32;
        let m0_scale = (alpha_t * h_phi_1) as f32;
        let bh_scale = (alpha_t * b_h) as f32;

        let n = x.len();
        let mut out = Vec::with_capacity(n);
        match corrected {
            None => {
                if let Some((rk, prev)) = rk_and_prev {
                    let inv_rk = (0.5 / rk) as f32;
                    for idx in 0..n {
                        let base = x_scale * x[idx] - m0_scale * m0[idx];
                        let d1 = (prev[idx] - m0[idx]) * inv_rk;
                        out.push(base - bh_scale * d1);
                    }
                } else {
                    for idx in 0..n {
                        out.push(x_scale * x[idx] - m0_scale * m0[idx]);
                    }
                }
            }
            Some(corr) => {
                if let Some((rk, prev)) = rk_and_prev {
                    let rho0_div_rk = (rhos[0] / rk) as f32;
                    let rho1 = rhos[1] as f32;
                    for idx in 0..n {
                        let base = x_scale * x[idx] - m0_scale * m0[idx];
                        let residual = rho0_div_rk * (prev[idx] - m0[idx]) + rho1 * (corr[idx] - m0[idx]);
                        out.push(base - bh_scale * residual);
                    }
                } else {
                    let rho_last = rhos[0] as f32; // 0.5 for order == 1
                    for idx in 0..n {
                        let base = x_scale * x[idx] - m0_scale * m0[idx];
                        let residual = rho_last * (corr[idx] - m0[idx]);
                        out.push(base - bh_scale * residual);
                    }
                }
            }
        }
        out
    }

    pub fn step(&mut self, i: usize, flow: &[f32], sample: &[f32]) -> Result<Vec<f32>> {
        if flow.len() != sample.len() {
            return Err(Error::Config(format!(
                "UniPCSampler: flow len {} != sample len {}",
                flow.len(),
                sample.len()
            )));
        }
        if i >= self.timesteps.len() {
            return Err(Error::Config(format!(
                "UniPCSampler: step index {i} >= timesteps len {}",
                self.timesteps.len()
            )));
        }
        let sigma_i = self.sigmas[i];
        let x0: Vec<f32> = sample
            .iter()
            .zip(flow.iter())
            .map(|(&s, &f)| s - sigma_i * f)
            .collect();

        let current_sample = if i > 0
            && let Some(ref last) = self.last
        {
            self.update(i, last, self.order, Some(&x0))
        } else {
            sample.to_vec()
        };

        if self.outputs.len() >= 2 {
            self.outputs.remove(0);
        }
        self.outputs.push(x0);
        self.order = 2.min(self.timesteps.len() - i).min(i + 1);
        self.last = Some(current_sample.clone());
        Ok(self.update(i, &current_sample, self.order, None))
    }
}

/// Unified sampler enum driven by [`crate::pipeline::HiDreamO1Pipeline`].
#[derive(Debug, Clone)]
pub enum HiDreamSampler {
    UniPc(UniPCSampler),
    Flash(FlashSampler),
    DevEuler(DevEulerSampler),
}

impl HiDreamSampler {
    pub fn from_recipe(recipe: HiDreamSamplerRecipe) -> Self {
        match recipe {
            HiDreamSamplerRecipe::UniPc { steps, shift, .. } => {
                Self::UniPc(UniPCSampler::new(steps, shift))
            }
            HiDreamSamplerRecipe::Flash { noise_scale, clip } => {
                Self::Flash(FlashSampler::new(&DEV_TIMESTEPS, noise_scale, clip))
            }
            HiDreamSamplerRecipe::DevEuler { .. } => Self::DevEuler(DevEulerSampler::dev_default()),
        }
    }

    pub fn timesteps(&self) -> &[i64] {
        match self {
            Self::UniPc(s) => &s.timesteps,
            Self::Flash(s) => &s.timesteps,
            Self::DevEuler(s) => &s.timesteps,
        }
    }

    pub fn step(
        &mut self,
        i: usize,
        flow: &[f32],
        sample: &[f32],
        rng: &mut HiDreamRng,
    ) -> Result<Vec<f32>> {
        match self {
            Self::UniPc(s) => s.step(i, flow, sample),
            Self::Flash(s) => s.step(i, flow, sample, rng),
            Self::DevEuler(s) => s.step(i, flow, sample),
        }
    }
}
