//! Exact SDXL scheduler math (`EulerDiscreteScheduler`, `DPMSolverMultistepScheduler`
//! DPM++ 2M Karras, and `DDIMScheduler`), CFG blending, and micro-conditioning `time_ids`
//! (`[H, W, 0, 0, H, W]`) sinusoidal embeddings.
//!
//! Matches HuggingFace Diffusers `EulerDiscreteScheduler`, `DPMSolverMultistepScheduler`
//! (`scaled_linear`, `beta_start = 0.00085`, `beta_end = 0.012`, `num_train_timesteps = 1000`,
//! `algorithm_type = "dpmsolver++"`, `solver_order = 2`, `use_karras_sigmas = true`),
//! `DDIMScheduler` (`steps_offset = 1`, `timestep_spacing = "leading"`, `clip_sample = false`,
//! `set_alpha_to_one = false`), and `UNet2DConditionModel`
//! `Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)`.

use serde::{Deserialize, Serialize};
use strassen::scheduler::f32_to_bf16_bits;
use strassen_components::schedule::{
    SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16, sinusoidal_timestep_embedding_f32,
};

/// SDXL Base 1.0 default training timestep count.
pub const SDXL_NUM_TRAIN_TIMESTEPS: usize = 1000;
/// SDXL Base 1.0 default `beta_start` (`scaled_linear`).
pub const SDXL_BETA_START: f64 = 0.00085;
/// SDXL Base 1.0 default `beta_end` (`scaled_linear`).
pub const SDXL_BETA_END: f64 = 0.012;
/// SDXL default guidance scale (CFG 7.0).
pub const SDXL_DEFAULT_GUIDANCE: f32 = 7.0;
/// SDXL default inference step count (20 steps).
pub const SDXL_DEFAULT_STEPS: usize = 20;
/// SDXL DPM++ 2M Karras default inference step count (30 steps, matching `packages/sdxl`).
pub const SDXL_DPMPP_DEFAULT_STEPS: usize = 30;
/// Default Karras EDM sigma schedule exponent (`rho = 7.0`).
pub const SDXL_KARRAS_RHO: f64 = 7.0;
/// SDXL UNet sinusoidal timestep embedding width (`block_out_channels[0]`).
pub const SDXL_TIMESTEP_PROJ_DIM: usize = 320;
/// SDXL `addition_time_embed_dim` per micro-conditioning scalar (`6 * 256 = 1536`).
pub const SDXL_ADD_TIME_EMBED_DIM: usize = 256;

/// Timestep spacing convention matching Diffusers `EulerDiscreteScheduler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestepSpacing {
    Leading,
    Linspace,
    Trailing,
}

/// Noise sigma schedule law (standard discrete VP-SDE or Karras EDM rho=7).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SigmaSchedule {
    Standard,
    Karras { rho: f64 },
}

/// Model prediction target (`epsilon` for SDXL Base 1.0, `v_prediction` for v-pred checkpoints).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionType {
    Epsilon,
    VPrediction,
}

/// Default SDXL `EulerDiscreteScheduler` `steps_offset` (`1`, matching `stabilityai/sdxl` `scheduler_config.json`).
const fn default_sdxl_steps_offset() -> usize {
    1
}

/// Complete configuration of the SDXL `EulerDiscreteScheduler`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SdxlSchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub timestep_spacing: TimestepSpacing,
    pub sigma_schedule: SigmaSchedule,
    pub prediction_type: PredictionType,
    /// Offset added to `Leading` discrete timesteps (`1` in Diffusers SDXL `scheduler_config.json`).
    #[serde(default = "default_sdxl_steps_offset")]
    pub steps_offset: usize,
}

impl Default for SdxlSchedulerConfig {
    fn default() -> Self {
        Self::sdxl_base()
    }
}

impl SdxlSchedulerConfig {
    /// Standard SDXL Base 1.0 `EulerDiscreteScheduler` (`leading` spacing, `steps_offset = 1`, `epsilon` prediction).
    pub fn sdxl_base() -> Self {
        Self {
            num_train_timesteps: SDXL_NUM_TRAIN_TIMESTEPS,
            beta_start: SDXL_BETA_START,
            beta_end: SDXL_BETA_END,
            timestep_spacing: TimestepSpacing::Leading,
            sigma_schedule: SigmaSchedule::Standard,
            prediction_type: PredictionType::Epsilon,
            steps_offset: 1,
        }
    }

    /// SDXL EulerDiscrete with Karras EDM sigmas (`rho = 7.0`).
    pub fn sdxl_karras() -> Self {
        Self {
            sigma_schedule: SigmaSchedule::Karras { rho: 7.0 },
            ..Self::sdxl_base()
        }
    }

    /// Compute the exact `scaled_linear` discrete `alphas_cumprod[0..N]` table.
    pub fn alphas_cumprod(&self) -> Vec<f64> {
        scaled_linear_alphas_cumprod(self.num_train_timesteps, self.beta_start, self.beta_end)
    }

    /// Compute the discrete training sigma table `sigmas[t] = sqrt((1 - alpha_bar[t]) / alpha_bar[t])`.
    pub fn train_sigmas(&self) -> Vec<f64> {
        alphas_cumprod_to_sigmas(&self.alphas_cumprod())
    }
}

/// Exact `scaled_linear` discrete `alphas_cumprod[0..N]` table in FP64.
fn scaled_linear_alphas_cumprod(num_train_timesteps: usize, beta_start: f64, beta_end: f64) -> Vec<f64> {
    let n = num_train_timesteps.max(2);
    let b0 = beta_start.sqrt();
    let b1 = beta_end.sqrt();
    let mut out = Vec::with_capacity(n);
    let mut prod = 1.0_f64;
    for i in 0..n {
        let frac = (i as f64) / ((n - 1) as f64);
        let beta = (b0 + (b1 - b0) * frac).powi(2);
        prod *= 1.0 - beta;
        out.push(prod);
    }
    out
}

/// Convert discrete `alphas_cumprod` into training sigmas `sqrt((1 - alpha_bar) / alpha_bar)`.
fn alphas_cumprod_to_sigmas(alphas_cumprod: &[f64]) -> Vec<f64> {
    alphas_cumprod
        .iter()
        .map(|&ab| ((1.0 - ab) / ab).sqrt())
        .collect()
}

/// Precomputed denoising schedule for one SDXL inference run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SdxlSchedule {
    /// Model timesteps `t[0..steps]` passed to `UNet2DConditionModel`.
    pub timesteps: Vec<f64>,
    /// Noise levels `sigmas[0..=steps]` with trailing `0.0`.
    pub sigmas: Vec<f64>,
    /// Multiplier for unit Gaussian initial noise (`latents = noise * init_noise_sigma`).
    pub init_noise_sigma: f64,
}

/// Build an exact Diffusers-compatible SDXL `EulerDiscreteScheduler` schedule for `steps`.
pub fn build_sdxl_schedule(cfg: &SdxlSchedulerConfig, steps: usize) -> SdxlSchedule {
    let steps = steps.max(1);
    let n = cfg.num_train_timesteps.max(2);
    let train_sigmas = cfg.train_sigmas();

    let raw_timesteps: Vec<f64> = match cfg.timestep_spacing {
        TimestepSpacing::Linspace => {
            if steps == 1 {
                vec![(n - 1) as f64]
            } else {
                (0..steps)
                    .map(|i| ((n - 1) as f64) * (1.0 - (i as f64) / ((steps - 1) as f64)))
                    .collect()
            }
        }
        TimestepSpacing::Leading => {
            let step_ratio = n / steps;
            (0..steps)
                .rev()
                .map(|i| ((i * step_ratio + cfg.steps_offset).min(n - 1)) as f64)
                .collect()
        }
        TimestepSpacing::Trailing => {
            let step_ratio = (n as f64) / (steps as f64);
            (0..steps)
                .map(|i| {
                    let v = (n as f64) - (i as f64) * step_ratio;
                    (v.round() - 1.0).clamp(0.0, (n - 1) as f64)
                })
                .collect()
        }
    };

    let interp_sigma = |t: f64| -> f64 {
        let clamped = t.clamp(0.0, (n - 1) as f64);
        let lo = clamped.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let w = clamped - (lo as f64);
        train_sigmas[lo] * (1.0 - w) + train_sigmas[hi] * w
    };

    let (timesteps, mut sigmas) = match cfg.sigma_schedule {
        SigmaSchedule::Standard => {
            let sigs: Vec<f64> = raw_timesteps.iter().map(|&t| interp_sigma(t)).collect();
            (raw_timesteps, sigs)
        }
        SigmaSchedule::Karras { rho } => {
            let interp: Vec<f64> = raw_timesteps.iter().map(|&t| interp_sigma(t)).collect();
            let sigma_min = interp
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .max(1e-8);
            let sigma_max = interp.iter().copied().fold(0.0_f64, f64::max);
            let min_inv_rho = sigma_min.powf(1.0 / rho);
            let max_inv_rho = sigma_max.powf(1.0 / rho);
            let karras_sigmas: Vec<f64> = (0..steps)
                .map(|i| {
                    let ramp = if steps == 1 {
                        0.0
                    } else {
                        (i as f64) / ((steps - 1) as f64)
                    };
                    (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)).powf(rho)
                })
                .collect();
            let log_train: Vec<f64> = train_sigmas.iter().map(|s| s.ln()).collect();
            let mapped_t: Vec<f64> = karras_sigmas
                .iter()
                .map(|&s| sigma_to_timestep(s, &log_train))
                .collect();
            (mapped_t, karras_sigmas)
        }
    };

    let sigma_max = sigmas.iter().copied().fold(0.0_f64, f64::max);
    // Exact Diffusers `EulerDiscreteScheduler.init_noise_sigma`:
    // `linspace` / `trailing` start at `sigma_max`; `leading` starts at `sqrt(sigma_max^2 + 1)`.
    let init_noise_sigma = match cfg.timestep_spacing {
        TimestepSpacing::Leading => (sigma_max * sigma_max + 1.0).sqrt(),
        TimestepSpacing::Linspace | TimestepSpacing::Trailing => sigma_max,
    };
    sigmas.push(0.0);

    SdxlSchedule {
        timesteps,
        sigmas,
        init_noise_sigma,
    }
}

/// Inverse log-sigma lookup matching Diffusers `EulerDiscreteScheduler._sigma_to_t`.
fn sigma_to_timestep(sigma: f64, log_sigmas: &[f64]) -> f64 {
    let log_sigma = sigma.max(1e-12).ln();
    let n = log_sigmas.len();
    if log_sigma <= log_sigmas[0] {
        return 0.0;
    }
    if log_sigma >= log_sigmas[n - 1] {
        return (n - 1) as f64;
    }
    let idx = log_sigmas.partition_point(|&v| v < log_sigma);
    let hi = idx.min(n - 1);
    let lo = hi.saturating_sub(1);
    let denom = (log_sigmas[hi] - log_sigmas[lo]).max(1e-12);
    let w = ((log_sigma - log_sigmas[lo]) / denom).clamp(0.0, 1.0);
    (lo as f64) * (1.0 - w) + (hi as f64) * w
}

/// Exact `EulerDiscreteScheduler.scale_model_input(sample, sigma)` multiplier: `1 / sqrt(sigma^2 + 1)`.
#[inline]
pub fn scale_model_input_factor(sigma: f64) -> f32 {
    (1.0 / (sigma * sigma + 1.0).sqrt()) as f32
}

/// Exact Euler discrete denoising update in f32 (supports both `Epsilon` and `VPrediction`).
pub fn euler_discrete_step_f32(
    sample: &mut [f32],
    model_output: &[f32],
    sigma: f64,
    sigma_next: f64,
    prediction_type: PredictionType,
) {
    assert_eq!(sample.len(), model_output.len());
    let dt = (sigma_next - sigma) as f32;
    match prediction_type {
        PredictionType::Epsilon => {
            // pred_x0 = x - sigma * eps => d = (x - pred_x0) / sigma = eps => x_next = x + eps * dt.
            for (x, &eps) in sample.iter_mut().zip(model_output.iter()) {
                *x += eps * dt;
            }
        }
        PredictionType::VPrediction => {
            let s = sigma as f32;
            let s2_plus_1 = s * s + 1.0;
            let inv_sqrt = 1.0 / s2_plus_1.sqrt();
            for (x, &v) in sample.iter_mut().zip(model_output.iter()) {
                let pred_x0 = v * (-s * inv_sqrt) + (*x) / s2_plus_1;
                let deriv = (*x - pred_x0) / s.max(1e-12);
                *x += deriv * dt;
            }
        }
    }
}

/// Classifier-free guidance blend: `uncond + guidance * (cond - uncond)`.
#[cfg(test)]
pub fn sdxl_cfg_blend(uncond: &[f32], cond: &[f32], guidance: f32, out: &mut [f32]) {
    assert_eq!(uncond.len(), cond.len());
    assert_eq!(uncond.len(), out.len());
    for i in 0..out.len() {
        out[i] = uncond[i] + guidance * (cond[i] - uncond[i]);
    }
}

/// Exact SDXL micro-conditioning `time_ids` vector `[orig_h, orig_w, crop_top, crop_left, target_h, target_w]`.
#[inline]
pub fn sdxl_time_ids(height: u32, width: u32) -> [f32; 6] {
    [height as f32, width as f32, 0.0, 0.0, height as f32, width as f32]
}

/// Exact Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// sinusoidal embedding of scalar `value` (note: SDXL passes raw `t` without `* 1000.0`).
pub fn sdxl_sinusoidal_embedding_f32(value: f64, dim: usize) -> Vec<f32> {
    sinusoidal_timestep_embedding_f32(&[value], dim, SinusoidalTimestepConfig::unscaled_f64())
        .expect("sdxl_sinusoidal_embedding_f32 requires finite value and positive even dim")
}

/// Same as [`sdxl_sinusoidal_embedding_f32`], encoded directly as little-endian BF16 bytes.
pub fn sdxl_sinusoidal_embedding_bf16(value: f64, dim: usize) -> Vec<u8> {
    sinusoidal_timestep_embedding_bf16(&[value], dim, SinusoidalTimestepConfig::unscaled_f64())
        .expect("sdxl_sinusoidal_embedding_bf16 requires finite value and positive even dim")
}

/// Project SDXL's 6 micro-conditioning `time_ids` scalars through `Timesteps(256)` -> `1536` floats,
/// matching `UNet2DConditionModel.add_time_proj`.
pub fn sdxl_added_time_embeds_f32(time_ids: [f32; 6], projection_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(6 * projection_dim);
    for scalar in time_ids {
        out.extend(sdxl_sinusoidal_embedding_f32(f64::from(scalar), projection_dim));
    }
    out
}

/// Concatenate `[text_embeds (1280), add_time_embeds (1536)]` -> `[2816]` little-endian BF16 bytes
/// for `add_embedding.linear_1` (`[1280, 2816]`).
pub fn sdxl_pack_add_embedding_input_bf16(
    pooled_text_embeds: &[f32],
    time_ids: [f32; 6],
    projection_dim: usize,
) -> Vec<u8> {
    let time_feats = sdxl_added_time_embeds_f32(time_ids, projection_dim);
    let mut out = Vec::with_capacity((pooled_text_embeds.len() + time_feats.len()) * 2);
    for &v in pooled_text_embeds.iter().chain(time_feats.iter()) {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

// ============================================================================
// DPMSolverMultistepScheduler (DPM++ 2M Karras, matching Diffusers 0.40)
// ============================================================================

/// Final trailing sigma convention for [`DpmSolverMultistepScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinalSigmasType {
    /// Trailing sigma is `0.0` (Diffusers default for `algorithm_type = "dpmsolver++"`).
    Zero,
    /// Trailing sigma is `train_sigmas[0]`.
    SigmaMin,
}

/// Configuration for [`DpmSolverMultistepScheduler`] (`algorithm_type = "dpmsolver++"`,
/// `solver_type = "midpoint"`).
///
/// Defaults match SDXL's production DPM++ 2M Karras sampler (`packages/sdxl`:
/// `beta_start = 0.00085`, `beta_end = 0.012`, `num_train_timesteps = 1000`,
/// `solver_order = 2`, `use_karras_sigmas = true`, `lower_order_final = true`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DpmSolverMultistepConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub solver_order: usize,
    pub prediction_type: PredictionType,
    pub use_karras_sigmas: bool,
    pub karras_rho: f64,
    pub lower_order_final: bool,
    pub final_sigmas_type: FinalSigmasType,
    pub timestep_spacing: TimestepSpacing,
    pub steps_offset: usize,
}

impl Default for DpmSolverMultistepConfig {
    fn default() -> Self {
        Self::sdxl_dpmpp_2m_karras()
    }
}

impl DpmSolverMultistepConfig {
    /// Standard SDXL DPM++ 2M Karras (`epsilon` prediction, `solver_order = 2`, `rho = 7.0`).
    pub fn sdxl_dpmpp_2m_karras() -> Self {
        Self {
            num_train_timesteps: SDXL_NUM_TRAIN_TIMESTEPS,
            beta_start: SDXL_BETA_START,
            beta_end: SDXL_BETA_END,
            solver_order: 2,
            prediction_type: PredictionType::Epsilon,
            use_karras_sigmas: true,
            karras_rho: SDXL_KARRAS_RHO,
            lower_order_final: true,
            final_sigmas_type: FinalSigmasType::Zero,
            timestep_spacing: TimestepSpacing::Linspace,
            steps_offset: 0,
        }
    }

    /// SDXL DPM++ 2M Karras configured for `v_prediction` checkpoints.
    #[cfg(test)]
    pub fn sdxl_dpmpp_2m_karras_v_prediction() -> Self {
        Self {
            prediction_type: PredictionType::VPrediction,
            ..Self::sdxl_dpmpp_2m_karras()
        }
    }

    /// Compute the exact `scaled_linear` discrete `alphas_cumprod[0..N]` table in FP64.
    pub fn alphas_cumprod(&self) -> Vec<f64> {
        scaled_linear_alphas_cumprod(self.num_train_timesteps, self.beta_start, self.beta_end)
    }

    /// Compute the discrete training sigma table `sqrt((1 - alpha_bar[t]) / alpha_bar[t])`.
    pub fn train_sigmas(&self) -> Vec<f64> {
        alphas_cumprod_to_sigmas(&self.alphas_cumprod())
    }
}

/// Pure-Rust HuggingFace Diffusers `DPMSolverMultistepScheduler` (`algorithm_type = "dpmsolver++"`,
/// `solver_type = "midpoint"`, 1st/2nd-order multistep data-prediction ODE solver).
///
/// Precomputes the full `scaled_linear` beta schedule, Karras sigmas (`rho = 7.0`), rounded
/// discrete timesteps, and log-SNR `lambda_t = ln(alpha_t) - ln(sigma_t)` in FP64.
/// Supports text-to-image, img2img (`set_begin_index` + `add_noise`), and inpainting.
#[derive(Debug, Clone)]
pub struct DpmSolverMultistepScheduler {
    config: DpmSolverMultistepConfig,
    alphas_cumprod: Vec<f64>,
    train_sigmas: Vec<f64>,
    sigmas: Vec<f64>,
    timesteps: Vec<f64>,
    lambdas: Vec<f64>,
    prev_model_output: Option<Vec<f32>>,
    lower_order_nums: usize,
    begin_index: usize,
    step_index: usize,
}

impl DpmSolverMultistepScheduler {
    /// Construct a new `DpmSolverMultistepScheduler` and precompute its training noise tables.
    ///
    /// Call [`Self::set_timesteps`] before running inference steps (or use
    /// [`Self::sdxl_dpmpp_2m_karras`] to construct and initialize in one call).
    pub fn new(config: DpmSolverMultistepConfig) -> Self {
        let alphas_cumprod = config.alphas_cumprod();
        let train_sigmas = alphas_cumprod_to_sigmas(&alphas_cumprod);
        Self {
            config,
            alphas_cumprod,
            train_sigmas,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            lambdas: Vec::new(),
            prev_model_output: None,
            lower_order_nums: 0,
            begin_index: 0,
            step_index: 0,
        }
    }

    /// Construct an SDXL DPM++ 2M Karras scheduler initialized for `num_inference_steps`.
    pub fn sdxl_dpmpp_2m_karras(num_inference_steps: usize) -> Self {
        let mut sched = Self::new(DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras());
        sched.set_timesteps(num_inference_steps);
        sched
    }

    /// Scheduler configuration.
    #[inline]
    pub fn config(&self) -> &DpmSolverMultistepConfig {
        &self.config
    }

    /// Full training `alphas_cumprod[0..num_train_timesteps]` table (FP64).
    #[inline]
    pub fn alphas_cumprod(&self) -> &[f64] {
        &self.alphas_cumprod
    }

    /// Full training `sigmas[0..num_train_timesteps]` table (`sqrt((1 - alpha_bar) / alpha_bar)`).
    #[inline]
    pub fn train_sigmas(&self) -> &[f64] {
        &self.train_sigmas
    }

    /// Active inference `sigmas[0..=steps]` (trailing `0.0` for [`FinalSigmasType::Zero`]).
    #[inline]
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    /// Active inference `timesteps[0..steps]` passed to `UNet2DConditionModel`.
    #[inline]
    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }

    /// Active log-SNR `lambdas[0..=steps]` where `lambda_t = ln(alpha_t) - ln(sigma_t)`
    /// (`+inf` at trailing `sigma = 0.0`).
    #[inline]
    pub fn lambdas(&self) -> &[f64] {
        &self.lambdas
    }

    /// Number of configured inference steps (`timesteps().len()`).
    #[inline]
    pub fn num_inference_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Configured starting step index (`0` for text-to-image, `first_step` for img2img).
    #[inline]
    pub fn begin_index(&self) -> usize {
        self.begin_index
    }

    /// Current internal step index counter.
    #[inline]
    pub fn step_index(&self) -> usize {
        self.step_index
    }

    /// Standard deviation of the initial noise distribution (`1.0` for VP-SDE DPM-Solver++).
    #[inline]
    pub fn init_noise_sigma(&self) -> f64 {
        1.0
    }

    /// Compute the starting step index for img2img given `strength` in `(0.0, 1.0]`,
    /// matching `packages/sdxl`: `steps - max(1, min(steps, int(steps * strength)))`.
    #[inline]
    pub fn img2img_start_step(&self, strength: f64) -> usize {
        let steps = self.timesteps.len();
        if steps == 0 {
            return 0;
        }
        let active = ((steps as f64) * strength.clamp(0.0, 1.0))
            .floor()
            .clamp(1.0, steps as f64) as usize;
        steps - active
    }

    /// Convert a noise level `sigma` to VP-SDE `(alpha_t, sigma_t)`:
    /// `alpha_t = 1 / sqrt(sigma^2 + 1)`, `sigma_t = sigma * alpha_t`.
    #[inline]
    pub fn sigma_to_alpha_sigma_t(sigma: f64) -> (f64, f64) {
        let alpha_t = 1.0 / (sigma * sigma + 1.0).sqrt();
        let sigma_t = sigma * alpha_t;
        (alpha_t, sigma_t)
    }

    /// Compute log-SNR `lambda_t = ln(alpha_t) - ln(sigma_t)` for noise level `sigma`.
    /// Returns `+inf` when `sigma <= 0.0`.
    #[inline]
    pub fn sigma_to_lambda(sigma: f64) -> f64 {
        if sigma <= 0.0 {
            return f64::INFINITY;
        }
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(sigma);
        alpha_t.ln() - sigma_t.ln()
    }

    /// Reset multistep solver history (`prev_model_output`, `lower_order_nums`) without changing
    /// the precomputed schedule.
    pub fn reset(&mut self) {
        self.prev_model_output = None;
        self.lower_order_nums = 0;
        self.step_index = self.begin_index;
    }

    /// Set the starting step index (e.g., for img2img) and reset multistep solver history.
    pub fn set_begin_index(&mut self, begin_index: usize) {
        self.begin_index = begin_index;
        self.reset();
    }

    /// Precompute the discrete timesteps, sigmas (`len = steps + 1`), and log-SNR `lambdas`
    /// for `num_inference_steps`, matching Diffusers `DPMSolverMultistepScheduler.set_timesteps`.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let steps = num_inference_steps.max(1);
        let n = self.train_sigmas.len();

        let (timesteps, mut sigmas) = if self.config.use_karras_sigmas {
            let sigma_min = self.train_sigmas[0];
            let sigma_max = self.train_sigmas[n - 1];
            let rho = self.config.karras_rho;
            let min_inv_rho = sigma_min.powf(1.0 / rho);
            let max_inv_rho = sigma_max.powf(1.0 / rho);
            let karras_sigmas: Vec<f64> = (0..steps)
                .map(|i| {
                    let ramp = if steps == 1 {
                        0.0
                    } else {
                        (i as f64) / ((steps - 1) as f64)
                    };
                    (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)).powf(rho)
                })
                .collect();
            let log_train: Vec<f64> = self.train_sigmas.iter().map(|s| s.ln()).collect();
            let mapped_t: Vec<f64> = karras_sigmas
                .iter()
                .map(|&s| sigma_to_timestep(s, &log_train).round_ties_even())
                .collect();
            (mapped_t, karras_sigmas)
        } else {
            let raw_t: Vec<f64> = match self.config.timestep_spacing {
                TimestepSpacing::Linspace => (0..steps)
                    .map(|i| {
                        let t = ((n - 1) as f64) * ((steps - i) as f64) / (steps as f64);
                        t.round_ties_even()
                    })
                    .collect(),
                TimestepSpacing::Leading => {
                    let step_ratio = n / (steps + 1);
                    (1..=steps)
                        .rev()
                        .map(|i| ((i * step_ratio + self.config.steps_offset).min(n - 1)) as f64)
                        .collect()
                }
                TimestepSpacing::Trailing => {
                    let step_ratio = (n as f64) / (steps as f64);
                    (0..steps)
                        .map(|i| {
                            let v = (n as f64) - (i as f64) * step_ratio;
                            (v.round_ties_even() - 1.0).clamp(0.0, (n - 1) as f64)
                        })
                        .collect()
                }
            };
            let interp_sigmas: Vec<f64> = raw_t
                .iter()
                .map(|&t| {
                    let clamped = t.clamp(0.0, (n - 1) as f64);
                    let lo = clamped.floor() as usize;
                    let hi = (lo + 1).min(n - 1);
                    let w = clamped - (lo as f64);
                    self.train_sigmas[lo] * (1.0 - w) + self.train_sigmas[hi] * w
                })
                .collect();
            (raw_t, interp_sigmas)
        };

        let sigma_last = match self.config.final_sigmas_type {
            FinalSigmasType::Zero => 0.0,
            FinalSigmasType::SigmaMin => self.train_sigmas[0],
        };
        sigmas.push(sigma_last);

        let lambdas: Vec<f64> = sigmas.iter().map(|&s| Self::sigma_to_lambda(s)).collect();

        self.timesteps = timesteps;
        self.sigmas = sigmas;
        self.lambdas = lambdas;
        self.begin_index = 0;
        self.reset();
    }

    /// Scale model input before passing to the UNet.
    ///
    /// For `DPMSolverMultistepScheduler`, latents remain in VP-SDE scale so this is the identity.
    #[inline]
    pub fn scale_model_input<'a>(&self, sample: &'a [f32], _step_idx: usize) -> &'a [f32] {
        sample
    }

    /// Convert raw UNet prediction (`epsilon` or `v_prediction`) to data prediction `x0`
    /// at `step_idx`, matching Diffusers `DPMSolverMultistepScheduler.convert_model_output`
    /// for `algorithm_type = "dpmsolver++"`.
    pub fn convert_model_output(
        &self,
        model_output: &[f32],
        step_idx: usize,
        sample: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; sample.len()];
        self.convert_model_output_into(model_output, step_idx, sample, &mut out);
        out
    }

    /// Zero-allocation version of [`Self::convert_model_output`].
    pub fn convert_model_output_into(
        &self,
        model_output: &[f32],
        step_idx: usize,
        sample: &[f32],
        out: &mut [f32],
    ) {
        assert_eq!(sample.len(), model_output.len());
        assert_eq!(sample.len(), out.len());
        assert!(
            step_idx < self.timesteps.len(),
            "step_idx ({step_idx}) out of bounds for {} inference steps",
            self.timesteps.len()
        );
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(self.sigmas[step_idx]);
        match self.config.prediction_type {
            PredictionType::Epsilon => {
                let inv_alpha = 1.0 / alpha_t;
                for ((dst, &x), &eps) in out.iter_mut().zip(sample.iter()).zip(model_output.iter()) {
                    *dst = ((f64::from(x) - sigma_t * f64::from(eps)) * inv_alpha) as f32;
                }
            }
            PredictionType::VPrediction => {
                for ((dst, &x), &v) in out.iter_mut().zip(sample.iter()).zip(model_output.iter()) {
                    *dst = (alpha_t * f64::from(x) - sigma_t * f64::from(v)) as f32;
                }
            }
        }
    }

    /// First-order DPM-Solver++ data-prediction update from `step_idx` to `step_idx + 1`:
    /// `x_{t} = (sigma_t / sigma_s) * x_s - alpha_t * (exp(-h) - 1) * x0`,
    /// where `h = lambda_t - lambda_s`.
    pub fn first_order_update(&self, x0: &[f32], step_idx: usize, sample: &[f32]) -> Vec<f32> {
        let mut next = sample.to_vec();
        self.first_order_update_in_place(&mut next, x0, step_idx);
        next
    }

    /// In-place version of [`Self::first_order_update`].
    pub fn first_order_update_in_place(&self, sample: &mut [f32], x0: &[f32], step_idx: usize) {
        assert_eq!(sample.len(), x0.len());
        assert!(
            step_idx < self.timesteps.len(),
            "step_idx ({step_idx}) out of bounds for {} inference steps",
            self.timesteps.len()
        );
        let sigma_next_raw = self.sigmas[step_idx + 1];
        if sigma_next_raw <= 0.0 {
            // At sigma_t = 0, alpha_t = 1, lambda_t = +inf, exp(-h) = 0 -> x_t = x0.
            sample.copy_from_slice(x0);
            return;
        }
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(sigma_next_raw);
        let (_alpha_s, sigma_s) = Self::sigma_to_alpha_sigma_t(self.sigmas[step_idx]);
        let h = self.lambdas[step_idx + 1] - self.lambdas[step_idx];
        let sample_coeff = sigma_t / sigma_s;
        let x0_coeff = -alpha_t * (-h).exp_m1();
        for (x, &d0) in sample.iter_mut().zip(x0.iter()) {
            *x = (sample_coeff * f64::from(*x) + x0_coeff * f64::from(d0)) as f32;
        }
    }

    /// Second-order multistep DPM-Solver++ (`midpoint`) data-prediction update from `step_idx`
    /// to `step_idx + 1`, matching Diffusers `multistep_dpm_solver_second_order_update`:
    ///
    /// - `h_i = lambda_{i+1} - lambda_i`
    /// - `h_{i-1} = lambda_i - lambda_{i-1}`
    /// - `r = h_{i-1} / h_i`
    /// - `D_1 = (1 + 1 / (2r)) * x0_i - (1 / (2r)) * x0_{i-1}`
    /// - `x_{i+1} = (sigma_{i+1} / sigma_i) * x_i - alpha_{i+1} * (exp(-h_i) - 1) * D_1`
    pub fn second_order_update(
        &self,
        x0_curr: &[f32],
        x0_prev: &[f32],
        step_idx: usize,
        sample: &[f32],
    ) -> Vec<f32> {
        let mut next = sample.to_vec();
        self.second_order_update_in_place(&mut next, x0_curr, x0_prev, step_idx);
        next
    }

    /// In-place version of [`Self::second_order_update`].
    pub fn second_order_update_in_place(
        &self,
        sample: &mut [f32],
        x0_curr: &[f32],
        x0_prev: &[f32],
        step_idx: usize,
    ) {
        assert_eq!(sample.len(), x0_curr.len());
        assert_eq!(sample.len(), x0_prev.len());
        assert!(
            step_idx >= 1 && step_idx < self.timesteps.len(),
            "second_order_update requires 1 <= step_idx < {} (got {step_idx})",
            self.timesteps.len()
        );
        let sigma_next_raw = self.sigmas[step_idx + 1];
        if sigma_next_raw <= 0.0 {
            self.first_order_update_in_place(sample, x0_curr, step_idx);
            return;
        }
        let h = self.lambdas[step_idx + 1] - self.lambdas[step_idx];
        let h_0 = self.lambdas[step_idx] - self.lambdas[step_idx - 1];
        if h.abs() < 1e-12 || h_0.abs() < 1e-12 {
            // Degenerate duplicate sigma (e.g. Karras final step with FinalSigmasType::SigmaMin).
            self.first_order_update_in_place(sample, x0_curr, step_idx);
            return;
        }
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(sigma_next_raw);
        let (_alpha_s0, sigma_s0) = Self::sigma_to_alpha_sigma_t(self.sigmas[step_idx]);
        let r0 = h_0 / h;
        let sample_coeff = sigma_t / sigma_s0;
        let x0_scale = -alpha_t * (-h).exp_m1();
        let inv_2r = 0.5 / r0;
        let curr_coeff = x0_scale * (1.0 + inv_2r);
        let prev_coeff = -x0_scale * inv_2r;
        for ((x, &m0), &m1) in sample.iter_mut().zip(x0_curr.iter()).zip(x0_prev.iter()) {
            *x = (sample_coeff * f64::from(*x)
                + curr_coeff * f64::from(m0)
                + prev_coeff * f64::from(m1)) as f32;
        }
    }

    /// Execute one full DPM-Solver++ multistep denoising step at `step_idx`, updating internal
    /// solver history and returning the denoised latent for `step_idx + 1`.
    ///
    /// Uses 1st-order update on the first executed step (`lower_order_nums == 0`, e.g. step 0
    /// or `begin_index`), when `solver_order == 1`, and on the final step when
    /// `final_sigmas_type == Zero` or (`lower_order_final && steps < 15`); uses 2nd-order
    /// multistep update on all intermediate steps.
    pub fn step(&mut self, model_output: &[f32], step_idx: usize, sample: &[f32]) -> Vec<f32> {
        let mut next = sample.to_vec();
        self.step_in_place(&mut next, model_output, step_idx);
        next
    }

    /// In-place version of [`Self::step`].
    pub fn step_in_place(&mut self, sample: &mut [f32], model_output: &[f32], step_idx: usize) {
        assert_eq!(sample.len(), model_output.len());
        assert!(
            step_idx < self.timesteps.len(),
            "step_idx ({step_idx}) out of bounds for {} inference steps",
            self.timesteps.len()
        );

        let x0 = self.convert_model_output(model_output, step_idx, sample);
        let last_step = step_idx + 1 == self.timesteps.len();
        let lower_order_final = last_step
            && (self.config.final_sigmas_type == FinalSigmasType::Zero
                || (self.config.lower_order_final && self.timesteps.len() < 15));

        let use_first_order = self.config.solver_order <= 1
            || self.lower_order_nums < 1
            || step_idx == 0
            || lower_order_final
            || self.prev_model_output.is_none();

        if use_first_order {
            self.first_order_update_in_place(sample, &x0, step_idx);
        } else if let Some(ref prev_x0) = self.prev_model_output {
            self.second_order_update_in_place(sample, &x0, prev_x0, step_idx);
        }

        self.prev_model_output = Some(x0);
        if self.lower_order_nums < self.config.solver_order.clamp(1, 2) {
            self.lower_order_nums += 1;
        }
        self.step_index = step_idx + 1;
    }

    /// Forward-noise `clean_latents` to step `step_idx` for img2img and inpainting:
    /// `noisy = alpha_t * clean + sigma_t * noise`, where `(alpha_t, sigma_t)` are computed
    /// directly from `sigmas[step_idx]` matching Diffusers `DPMSolverMultistepScheduler.add_noise`.
    pub fn add_noise(&self, clean_latents: &[f32], noise: &[f32], step_idx: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; clean_latents.len()];
        self.add_noise_into(clean_latents, noise, step_idx, &mut out);
        out
    }

    /// Zero-allocation version of [`Self::add_noise`].
    pub fn add_noise_into(
        &self,
        clean_latents: &[f32],
        noise: &[f32],
        step_idx: usize,
        out: &mut [f32],
    ) {
        assert_eq!(clean_latents.len(), noise.len());
        assert_eq!(clean_latents.len(), out.len());
        assert!(
            step_idx < self.sigmas.len(),
            "step_idx ({step_idx}) out of bounds for {} sigmas",
            self.sigmas.len()
        );
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(self.sigmas[step_idx]);
        for ((dst, &clean), &eps) in out.iter_mut().zip(clean_latents.iter()).zip(noise.iter()) {
            *dst = (alpha_t * f64::from(clean) + sigma_t * f64::from(eps)) as f32;
        }
    }
}

// ============================================================================
// DDIMScheduler (matching Diffusers SDXL & HiDiffusion η=1.0)
// ============================================================================

/// Configuration for [`DdimScheduler`] matching HuggingFace Diffusers `DDIMScheduler`.
///
/// Defaults match `stabilityai/sdxl` `scheduler_config.json` + HiDiffusion (`scaled_linear`,
/// `beta_start = 0.00085`, `beta_end = 0.012`, `num_train_timesteps = 1000`,
/// `timestep_spacing = Leading`, `steps_offset = 1`, `clip_sample = false`,
/// `set_alpha_to_one = false`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DdimSchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub prediction_type: PredictionType,
    pub timestep_spacing: TimestepSpacing,
    #[serde(default = "default_sdxl_steps_offset")]
    pub steps_offset: usize,
    pub clip_sample: bool,
    pub clip_sample_range: f64,
    pub set_alpha_to_one: bool,
}

impl Default for DdimSchedulerConfig {
    fn default() -> Self {
        Self::sdxl_ddim()
    }
}

impl DdimSchedulerConfig {
    /// Standard SDXL `DDIMScheduler` (`leading`, `steps_offset = 1`, `clip_sample = false`,
    /// `set_alpha_to_one = false`, `epsilon` prediction).
    pub fn sdxl_ddim() -> Self {
        Self {
            num_train_timesteps: SDXL_NUM_TRAIN_TIMESTEPS,
            beta_start: SDXL_BETA_START,
            beta_end: SDXL_BETA_END,
            prediction_type: PredictionType::Epsilon,
            timestep_spacing: TimestepSpacing::Leading,
            steps_offset: 1,
            clip_sample: false,
            clip_sample_range: 1.0,
            set_alpha_to_one: false,
        }
    }

    /// SDXL `DDIMScheduler` configured for `v_prediction` checkpoints.
    #[cfg(test)]
    pub fn sdxl_ddim_v_prediction() -> Self {
        Self {
            prediction_type: PredictionType::VPrediction,
            ..Self::sdxl_ddim()
        }
    }

    /// Compute the exact `scaled_linear` discrete `alphas_cumprod[0..N]` table in FP64.
    pub fn alphas_cumprod(&self) -> Vec<f64> {
        scaled_linear_alphas_cumprod(self.num_train_timesteps, self.beta_start, self.beta_end)
    }
}

/// Closed-form linear coefficients for one unclipped DDIM denoising step:
/// `x_{t-1} = sample_coeff * x_t + model_coeff * model_output + noise_coeff * variance_noise`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DdimStepCoeffs {
    /// Multiplier applied to the current latent `x_t`.
    pub sample_coeff: f64,
    /// Multiplier applied to the CFG-blended UNet output (`epsilon` or `v_prediction`).
    pub model_coeff: f64,
    /// Standard deviation applied to unit Gaussian `variance_noise` (`0.0` when `eta == 0.0`).
    pub noise_coeff: f64,
}

/// Pure-Rust HuggingFace Diffusers `DDIMScheduler` supporting both deterministic DDIM (`eta = 0.0`)
/// and stochastic DDIM (`eta = 1.0`, used by HiDiffusion), `Epsilon` and `VPrediction`, and
/// img2img (`img2img_start_step` + `add_noise`).
#[derive(Debug, Clone)]
pub struct DdimScheduler {
    config: DdimSchedulerConfig,
    alphas_cumprod: Vec<f64>,
    final_alpha_cumprod: f64,
    timesteps: Vec<usize>,
}

impl DdimScheduler {
    /// Construct a new `DdimScheduler` and precompute its `alphas_cumprod` table.
    pub fn new(config: DdimSchedulerConfig) -> Self {
        let alphas_cumprod = config.alphas_cumprod();
        let final_alpha_cumprod = if config.set_alpha_to_one {
            1.0
        } else {
            alphas_cumprod[0]
        };
        Self {
            config,
            alphas_cumprod,
            final_alpha_cumprod,
            timesteps: Vec::new(),
        }
    }

    /// Construct an SDXL `DDIMScheduler` initialized for `num_inference_steps`.
    pub fn sdxl_ddim(num_inference_steps: usize) -> Self {
        let mut sched = Self::new(DdimSchedulerConfig::sdxl_ddim());
        sched.set_timesteps(num_inference_steps);
        sched
    }

    /// Scheduler configuration.
    #[inline]
    pub fn config(&self) -> &DdimSchedulerConfig {
        &self.config
    }

    /// Full training `alphas_cumprod[0..num_train_timesteps]` table (FP64).
    #[inline]
    pub fn alphas_cumprod(&self) -> &[f64] {
        &self.alphas_cumprod
    }

    /// Final cumulative alpha (`1.0` if `set_alpha_to_one`, else `alphas_cumprod[0]`).
    #[inline]
    pub fn final_alpha_cumprod(&self) -> f64 {
        self.final_alpha_cumprod
    }

    /// Active discrete inference timesteps `t[0..steps]` in descending order.
    #[inline]
    pub fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    /// Number of configured inference steps (`timesteps().len()`).
    #[inline]
    pub fn num_inference_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Standard deviation of the initial noise distribution (`1.0` for DDIM).
    #[inline]
    pub fn init_noise_sigma(&self) -> f64 {
        1.0
    }

    /// Compute the starting step index for img2img given `strength` in `(0.0, 1.0]`.
    #[inline]
    pub fn img2img_start_step(&self, strength: f64) -> usize {
        let steps = self.timesteps.len();
        if steps == 0 {
            return 0;
        }
        let active = ((steps as f64) * strength.clamp(0.0, 1.0))
            .floor()
            .clamp(1.0, steps as f64) as usize;
        steps - active
    }

    /// Precompute discrete inference timesteps matching Diffusers `DDIMScheduler.set_timesteps`.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let steps = num_inference_steps.max(1);
        let n = self.config.num_train_timesteps.max(2);
        self.timesteps = match self.config.timestep_spacing {
            TimestepSpacing::Leading => {
                let step_ratio = n / steps;
                (0..steps)
                    .rev()
                    .map(|i| (i * step_ratio + self.config.steps_offset).min(n - 1))
                    .collect()
            }
            TimestepSpacing::Linspace => {
                if steps == 1 {
                    vec![n - 1]
                } else {
                    (0..steps)
                        .map(|i| {
                            let t = ((n - 1) as f64) * (1.0 - (i as f64) / ((steps - 1) as f64));
                            (t.round_ties_even() as usize).min(n - 1)
                        })
                        .collect()
                }
            }
            TimestepSpacing::Trailing => {
                let step_ratio = (n as f64) / (steps as f64);
                (0..steps)
                    .map(|i| {
                        let v = (n as f64) - (i as f64) * step_ratio;
                        (v.round_ties_even() - 1.0).clamp(0.0, (n - 1) as f64) as usize
                    })
                    .collect()
            }
        };
    }

    /// Scale model input before passing to the UNet (identity for DDIM).
    #[inline]
    pub fn scale_model_input<'a>(&self, sample: &'a [f32], _step_idx: usize) -> &'a [f32] {
        sample
    }

    /// Forward-noise `clean_latents` to `step_idx` matching Diffusers `DDIMScheduler.add_noise`:
    /// `noisy = sqrt(alpha_bar_t) * clean + sqrt(1 - alpha_bar_t) * noise`.
    pub fn add_noise(&self, clean_latents: &[f32], noise: &[f32], step_idx: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; clean_latents.len()];
        self.add_noise_into(clean_latents, noise, step_idx, &mut out);
        out
    }

    /// Zero-allocation version of [`Self::add_noise`].
    pub fn add_noise_into(
        &self,
        clean_latents: &[f32],
        noise: &[f32],
        step_idx: usize,
        out: &mut [f32],
    ) {
        assert_eq!(clean_latents.len(), noise.len());
        assert_eq!(clean_latents.len(), out.len());
        assert!(
            step_idx < self.timesteps.len(),
            "step_idx ({step_idx}) out of bounds for {} inference steps",
            self.timesteps.len()
        );
        let alpha_prod_t = self.alphas_cumprod[self.timesteps[step_idx]];
        let sqrt_alpha = alpha_prod_t.sqrt();
        let sqrt_one_minus_alpha = (1.0 - alpha_prod_t).sqrt();
        for ((dst, &clean), &eps) in out.iter_mut().zip(clean_latents.iter()).zip(noise.iter()) {
            *dst = (sqrt_alpha * f64::from(clean) + sqrt_one_minus_alpha * f64::from(eps)) as f32;
        }
    }

    /// Exact Diffusers `DDIMScheduler._get_variance(timestep, prev_timestep)`.
    #[inline]
    pub fn variance(&self, timestep: usize, prev_timestep: isize) -> f64 {
        let alpha_prod_t = self.alphas_cumprod[timestep];
        let alpha_prod_t_prev = if prev_timestep >= 0 {
            self.alphas_cumprod[prev_timestep as usize]
        } else {
            self.final_alpha_cumprod
        };
        let beta_prod_t = 1.0 - alpha_prod_t;
        let beta_prod_t_prev = 1.0 - alpha_prod_t_prev;
        ((beta_prod_t_prev / beta_prod_t) * (1.0 - alpha_prod_t / alpha_prod_t_prev)).max(0.0)
    }

    /// Compute the exact closed-form linear update coefficients (`sample_coeff`, `model_coeff`,
    /// `noise_coeff`) for one unclipped DDIM step at `step_idx` so GPU-resident FP32 stepping
    /// stays algebraically identical to [`Self::step_in_place`].
    pub fn step_coeffs(&self, step_idx: usize, eta: f64) -> DdimStepCoeffs {
        assert!(
            step_idx < self.timesteps.len(),
            "step_idx ({step_idx}) out of bounds for {} inference steps",
            self.timesteps.len()
        );
        let steps = self.timesteps.len();
        let n = self.config.num_train_timesteps.max(2);
        let timestep = self.timesteps[step_idx];
        let prev_timestep = (timestep as isize) - ((n / steps) as isize);

        let alpha_prod_t = self.alphas_cumprod[timestep];
        let alpha_prod_t_prev = if prev_timestep >= 0 {
            self.alphas_cumprod[prev_timestep as usize]
        } else {
            self.final_alpha_cumprod
        };
        let beta_prod_t = 1.0 - alpha_prod_t;
        let sqrt_alpha_t = alpha_prod_t.sqrt();
        let sqrt_beta_t = beta_prod_t.sqrt();
        let sqrt_alpha_prev = alpha_prod_t_prev.sqrt();

        let variance = self.variance(timestep, prev_timestep);
        let std_dev_t = eta * variance.sqrt();
        let dir_coeff = (1.0 - alpha_prod_t_prev - std_dev_t * std_dev_t)
            .max(0.0)
            .sqrt();

        let (sample_coeff, model_coeff) = match self.config.prediction_type {
            PredictionType::Epsilon => (
                sqrt_alpha_prev / sqrt_alpha_t,
                dir_coeff - (sqrt_alpha_prev * sqrt_beta_t) / sqrt_alpha_t,
            ),
            PredictionType::VPrediction => (
                sqrt_alpha_prev * sqrt_alpha_t + dir_coeff * sqrt_beta_t,
                dir_coeff * sqrt_alpha_t - sqrt_alpha_prev * sqrt_beta_t,
            ),
        };
        let noise_coeff = if eta > 0.0 && std_dev_t > 0.0 {
            std_dev_t
        } else {
            0.0
        };
        DdimStepCoeffs {
            sample_coeff,
            model_coeff,
            noise_coeff,
        }
    }

    /// Execute one exact Diffusers `DDIMScheduler.step` update at `step_idx` with stochasticity
    /// parameter `eta` (`0.0` = deterministic DDIM, `1.0` = HiDiffusion stochastic DDIM) and
    /// optional unit Gaussian `variance_noise` (applied when `eta > 0.0`).
    pub fn step(
        &self,
        model_output: &[f32],
        step_idx: usize,
        sample: &[f32],
        eta: f64,
        variance_noise: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut next = sample.to_vec();
        self.step_in_place(&mut next, model_output, step_idx, eta, variance_noise);
        next
    }

    /// In-place version of [`Self::step`].
    pub fn step_in_place(
        &self,
        sample: &mut [f32],
        model_output: &[f32],
        step_idx: usize,
        eta: f64,
        variance_noise: Option<&[f32]>,
    ) {
        assert_eq!(sample.len(), model_output.len());
        assert!(
            step_idx < self.timesteps.len(),
            "step_idx ({step_idx}) out of bounds for {} inference steps",
            self.timesteps.len()
        );
        if let Some(vn) = variance_noise {
            assert_eq!(sample.len(), vn.len());
        }

        let steps = self.timesteps.len();
        let n = self.config.num_train_timesteps.max(2);
        let timestep = self.timesteps[step_idx];
        let prev_timestep = (timestep as isize) - ((n / steps) as isize);

        let alpha_prod_t = self.alphas_cumprod[timestep];
        let alpha_prod_t_prev = if prev_timestep >= 0 {
            self.alphas_cumprod[prev_timestep as usize]
        } else {
            self.final_alpha_cumprod
        };
        let beta_prod_t = 1.0 - alpha_prod_t;
        let sqrt_alpha_t = alpha_prod_t.sqrt();
        let sqrt_beta_t = beta_prod_t.sqrt();
        let sqrt_alpha_prev = alpha_prod_t_prev.sqrt();

        let variance = self.variance(timestep, prev_timestep);
        let std_dev_t = eta * variance.sqrt();
        let dir_coeff = (1.0 - alpha_prod_t_prev - std_dev_t * std_dev_t)
            .max(0.0)
            .sqrt();

        let clip_range = self.config.clip_sample_range;
        let apply_noise = eta > 0.0 && std_dev_t > 0.0;

        for (i, (x, &mo)) in sample.iter_mut().zip(model_output.iter()).enumerate() {
            let xf = f64::from(*x);
            let mof = f64::from(mo);
            let (mut pred_x0, pred_eps) = match self.config.prediction_type {
                PredictionType::Epsilon => ((xf - sqrt_beta_t * mof) / sqrt_alpha_t, mof),
                PredictionType::VPrediction => (
                    sqrt_alpha_t * xf - sqrt_beta_t * mof,
                    sqrt_alpha_t * mof + sqrt_beta_t * xf,
                ),
            };
            if self.config.clip_sample {
                pred_x0 = pred_x0.clamp(-clip_range, clip_range);
            }
            let mut prev = sqrt_alpha_prev * pred_x0 + dir_coeff * pred_eps;
            if apply_noise && let Some(vn) = variance_noise {
                prev += std_dev_t * f64::from(vn[i]);
            }
            *x = prev as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_slice_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: actual={a:.8}, expected={e:.8}, diff={diff:.3e} > tol={tol:.3e}"
            );
        }
    }

    #[test]
    fn dpmpp_2m_karras_30_step_schedule_matches_diffusers_reference() {
        let sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(30);
        assert_eq!(sched.num_inference_steps(), 30);
        assert_eq!(sched.sigmas().len(), 31);
        assert_eq!(sched.lambdas().len(), 31);
        assert_eq!(sched.init_noise_sigma(), 1.0);

        // Diffusers 0.40.0 DPMSolverMultistepScheduler (SDXL scaled_linear, 30 steps, Karras rho=7).
        let ref_timesteps: [f64; 30] = [
            999.0, 975.0, 949.0, 923.0, 894.0, 863.0, 830.0, 795.0, 757.0, 716.0, 672.0, 624.0,
            572.0, 517.0, 458.0, 397.0, 334.0, 273.0, 214.0, 162.0, 117.0, 80.0, 53.0, 33.0, 20.0,
            11.0, 6.0, 3.0, 1.0, 0.0,
        ];
        assert_eq!(sched.timesteps(), &ref_timesteps);

        // Diffusers 0.40.0 FP32 reference sigmas (FP64 matches within < 1e-5 abs / < 1e-6 rel).
        let ref_sigmas: [f64; 31] = [
            14.61464691, 12.66060829, 10.93492794, 9.41491795, 8.07973289, 6.91025162, 5.88896942,
            4.99989414, 4.22844362, 3.56135345, 2.98658323, 2.49323058, 2.07144833, 1.71236622,
            1.40801644, 1.15126240, 0.93573231, 0.75575602, 0.60630518, 0.48293737, 0.38174310,
            0.29929653, 0.23260899, 0.17908585, 0.13648613, 0.10288504, 0.07663929, 0.05635500,
            0.04085816, 0.02916753, 0.0,
        ];
        for (i, (&s, &r)) in sched.sigmas().iter().zip(ref_sigmas.iter()).enumerate() {
            assert!(
                (s - r).abs() < 2e-5,
                "sigma[{i}]: actual={s:.10}, ref={r:.10}"
            );
        }
        assert_eq!(*sched.sigmas().last().unwrap(), 0.0);
        for w in sched.sigmas().windows(2) {
            assert!(w[0] > w[1], "sigmas must be strictly decreasing");
        }

        // Exact alpha_t, sigma_t, and lambda_t = ln(alpha_t / sigma_t) checks.
        let lambda_checks = [
            (0usize, 0.0682648867_f64, 0.9976671934_f64, -2.6820242162_f64),
            (1, 0.0787399188, 0.9968952537, -2.5384954490),
            (15, 0.6557687521, 0.7549619079, -0.1408590801),
            (29, 0.9995748401, 0.0291551314, 3.5346990960),
        ];
        for (idx, ref_a, ref_sg, ref_lam) in lambda_checks {
            let (a, sg) = DpmSolverMultistepScheduler::sigma_to_alpha_sigma_t(sched.sigmas()[idx]);
            assert!((a * a + sg * sg - 1.0).abs() < 1e-14, "VP identity alpha^2 + sigma^2 == 1");
            assert!((a - ref_a).abs() < 1e-5);
            assert!((sg - ref_sg).abs() < 1e-5);
            assert!((sched.lambdas()[idx] - ref_lam).abs() < 2e-5);
        }
        assert!(sched.lambdas()[30].is_infinite() && sched.lambdas()[30].is_sign_positive());
        for w in sched.lambdas()[..30].windows(2) {
            assert!(w[1] > w[0], "lambda_t must be strictly increasing");
        }

        // scale_model_input must be the exact identity for DPM++.
        let sample = [1.25_f32, -0.5, 0.0, 3.75];
        assert_eq!(sched.scale_model_input(&sample, 0), &sample);
        assert_eq!(sched.scale_model_input(&sample, 29), &sample);
    }

    #[test]
    fn dpmpp_2m_10_step_karras_and_non_karras_spacings_match_diffusers() {
        let k10 = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(10);
        assert_eq!(
            k10.timesteps(),
            &[999.0, 916.0, 815.0, 687.0, 523.0, 327.0, 146.0, 41.0, 7.0, 0.0]
        );
        let k10_ref_sigmas = [
            14.61464691, 9.10293674, 5.47840118, 3.16861105, 1.74942315, 0.91407651, 0.44692090,
            0.20139986, 0.08191105, 0.02916753, 0.0,
        ];
        for (i, (&s, &r)) in k10.sigmas().iter().zip(k10_ref_sigmas.iter()).enumerate() {
            assert!((s - r).abs() < 2e-5, "k10 sigma[{i}]: {s} vs {r}");
        }

        // Non-Karras linspace, leading, trailing spacings.
        let mut lin = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
            use_karras_sigmas: false,
            timestep_spacing: TimestepSpacing::Linspace,
            ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
        });
        lin.set_timesteps(10);
        assert_eq!(
            lin.timesteps(),
            &[999.0, 899.0, 799.0, 699.0, 599.0, 500.0, 400.0, 300.0, 200.0, 100.0]
        );

        let mut lead = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
            use_karras_sigmas: false,
            timestep_spacing: TimestepSpacing::Leading,
            ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
        });
        lead.set_timesteps(10);
        assert_eq!(
            lead.timesteps(),
            &[900.0, 810.0, 720.0, 630.0, 540.0, 450.0, 360.0, 270.0, 180.0, 90.0]
        );

        let mut trail = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
            use_karras_sigmas: false,
            timestep_spacing: TimestepSpacing::Trailing,
            ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
        });
        trail.set_timesteps(10);
        assert_eq!(
            trail.timesteps(),
            &[999.0, 899.0, 799.0, 699.0, 599.0, 499.0, 399.0, 299.0, 199.0, 99.0]
        );
    }

    #[test]
    fn dpmpp_convert_model_output_epsilon_and_v_prediction_are_consistent() {
        let eps_sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(30);
        let mut v_sched = DpmSolverMultistepScheduler::new(
            DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras_v_prediction(),
        );
        v_sched.set_timesteps(30);

        let x0_true = [0.5_f32, -1.25, 0.75, 2.0];
        let noise = [-0.4_f32, 0.8, 0.2, -0.6];

        for step_idx in [0usize, 1, 10, 24, 29] {
            let (alpha_t, sigma_t) =
                DpmSolverMultistepScheduler::sigma_to_alpha_sigma_t(eps_sched.sigmas()[step_idx]);
            let sample = eps_sched.add_noise(&x0_true, &noise, step_idx);
            let v_true: Vec<f32> = x0_true
                .iter()
                .zip(noise.iter())
                .map(|(&x0, &e)| (alpha_t * f64::from(e) - sigma_t * f64::from(x0)) as f32)
                .collect();

            let x0_from_eps = eps_sched.convert_model_output(&noise, step_idx, &sample);
            let x0_from_v = v_sched.convert_model_output(&v_true, step_idx, &sample);

            assert_slice_close(&x0_from_eps, &x0_true, 1e-5, "x0_from_eps");
            assert_slice_close(&x0_from_v, &x0_true, 1e-5, "x0_from_v");
        }
    }

    #[test]
    fn dpmpp_add_noise_matches_diffusers_reference() {
        let sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(30);
        let clean = [0.5_f32, -1.25, 0.75, 2.0];
        let noise = [-0.4_f32, 0.8, 0.2, -0.6];

        assert_slice_close(
            &sched.add_noise(&clean, &noise, 0),
            &[-0.3649344, 0.7128026, 0.2507321, -0.4620706],
            1e-5,
            "add_noise_step0",
        );
        assert_slice_close(
            &sched.add_noise(&clean, &noise, 10),
            &[-0.2205499, 0.3617234, 0.4277804, 0.0660570],
            1e-5,
            "add_noise_step10",
        );
        assert_slice_close(
            &sched.add_noise(&clean, &noise, 24),
            &[0.441314, -1.1303315, 0.7701569, 1.9004884],
            1e-5,
            "add_noise_step24",
        );
        assert_slice_close(
            &sched.add_noise(&clean, &noise, 29),
            &[0.4881254, -1.2261444, 0.7555121, 1.9816566],
            1e-5,
            "add_noise_step29",
        );
        assert_eq!(sched.img2img_start_step(0.2), 24);
        assert_eq!(sched.img2img_start_step(1.0), 0);
    }

    #[test]
    fn dpmpp_2m_karras_30_step_time_varying_trajectory_matches_diffusers() {
        // Exercises 1st-order step 0, 2nd-order multistep D_1 correction on steps 1..28,
        // and 1st-order final step 29 for both Epsilon and VPrediction.
        let c_vec = [0.3_f32, -0.7, 0.5, -0.2];
        let x_init = [1.2_f32, -0.8, 0.4, -1.5];

        let run = |pred: PredictionType| -> [(usize, Vec<f32>); 6] {
            let mut sched = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
                prediction_type: pred,
                ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
            });
            sched.set_timesteps(30);
            let mut x = x_init.to_vec();
            let mut snaps: Vec<(usize, Vec<f32>)> = Vec::new();
            for i in 0..sched.num_inference_steps() {
                let sig = sched.sigmas()[i] as f32;
                let mo: Vec<f32> = x
                    .iter()
                    .zip(c_vec.iter())
                    .map(|(&xv, &cv)| 0.6 * xv + cv * (1.0 + 0.05 * sig))
                    .collect();
                x = sched.step(&mo, i, &x);
                if matches!(i, 0 | 1 | 2 | 14 | 28 | 29) {
                    snaps.push((i, x.clone()));
                }
            }
            snaps.try_into().unwrap()
        };

        let eps_snaps = run(PredictionType::Epsilon);
        let eps_refs: [(usize, [f32; 4]); 6] = [
            (0, [1.1934689, -0.6624998, 0.2913061, -1.5384371]),
            (1, [1.1934929, -0.5362273, 0.1902833, -1.5826682]),
            (2, [1.1970565, -0.4085833, 0.0874554, -1.6326296]),
            (14, [1.3214376, 1.4804136, -1.4486184, -2.4782763]),
            (28, [0.8793093, 1.8642639, -1.6672727, -1.9568002]),
            (29, [0.8555319, 1.8528782, -1.6534088, -1.9175456]),
        ];
        for ((step, actual), (ref_step, expected)) in eps_snaps.iter().zip(eps_refs.iter()) {
            assert_eq!(step, ref_step);
            assert_slice_close(actual, expected, 5e-5, &format!("tv30_eps_step{step}"));
        }

        let v_snaps = run(PredictionType::VPrediction);
        let v_refs: [(usize, [f32; 4]); 6] = [
            (0, [1.186918, -0.7821895, 0.388368, -1.4868288]),
            (1, [1.1722659, -0.7627283, 0.3757295, -1.4719063]),
            (2, [1.1554407, -0.7407354, 0.3615002, -1.4546463]),
            (14, [0.6262465, -0.1067894, -0.0398178, -0.8915559]),
            (28, [0.1871593, 0.3983631, -0.3561224, -0.4170468]),
            (29, [0.1750464, 0.4116635, -0.3643402, -0.4037345]),
        ];
        for ((step, actual), (ref_step, expected)) in v_snaps.iter().zip(v_refs.iter()) {
            assert_eq!(step, ref_step);
            assert_slice_close(actual, expected, 5e-5, &format!("tv30_vpred_step{step}"));
        }

        // Verify 2nd-order update strictly differs from 1st-order on step 1 for non-constant x0.
        let mut s_order1 = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
            solver_order: 1,
            ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
        });
        s_order1.set_timesteps(30);
        let mut x1 = x_init.to_vec();
        for i in 0..2 {
            let sig = s_order1.sigmas()[i] as f32;
            let mo: Vec<f32> = x1
                .iter()
                .zip(c_vec.iter())
                .map(|(&xv, &cv)| 0.6 * xv + cv * (1.0 + 0.05 * sig))
                .collect();
            x1 = s_order1.step(&mo, i, &x1);
        }
        let max_order_diff = x1
            .iter()
            .zip(eps_snaps[1].1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_order_diff > 1e-3,
            "2nd-order multistep D_1 correction must differ from 1st-order: diff={max_order_diff}"
        );
    }

    #[test]
    fn dpmpp_2m_karras_30_step_converges_on_analytic_linear_field() {
        let x0_true = [0.5_f32, -1.25, 0.75, 2.0];
        let eps_true = [-0.4_f32, 0.8, 0.2, -0.6];

        for pred in [PredictionType::Epsilon, PredictionType::VPrediction] {
            let mut sched = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
                prediction_type: pred,
                ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
            });
            sched.set_timesteps(30);
            let mut x = sched.add_noise(&x0_true, &eps_true, 0);
            for i in 0..sched.num_inference_steps() {
                let (ai, sgi) =
                    DpmSolverMultistepScheduler::sigma_to_alpha_sigma_t(sched.sigmas()[i]);
                let mo: Vec<f32> = x
                    .iter()
                    .zip(x0_true.iter())
                    .map(|(&xi, &x0)| {
                        let eps_est = (f64::from(xi) - ai * f64::from(x0)) / sgi;
                        match pred {
                            PredictionType::Epsilon => eps_est as f32,
                            PredictionType::VPrediction => {
                                (ai * eps_est - sgi * f64::from(x0)) as f32
                            }
                        }
                    })
                    .collect();
                sched.step_in_place(&mut x, &mo, i);
            }
            assert_slice_close(&x, &x0_true, 1e-5, &format!("analytic_30step_{pred:?}"));
        }
    }

    #[test]
    fn dpmpp_2m_karras_img2img_begin_index_and_sigma_min_edge_cases() {
        // Img2img partial schedule starting at begin_index = 24 (strength = 0.2 of 30 steps).
        let clean = [0.5_f32, -1.25, 0.75, 2.0];
        let noise = [-0.4_f32, 0.8, 0.2, -0.6];
        let c_vec = [0.3_f32, -0.7, 0.5, -0.2];

        let mut sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(30);
        let first_step = sched.img2img_start_step(0.2);
        assert_eq!(first_step, 24);
        sched.set_begin_index(first_step);
        let mut x = sched.add_noise(&clean, &noise, first_step);
        for i in first_step..sched.num_inference_steps() {
            let sig = sched.sigmas()[i] as f32;
            let mo: Vec<f32> = x
                .iter()
                .zip(c_vec.iter())
                .map(|(&xv, &cv)| 0.6 * xv + cv * (1.0 + 0.05 * sig))
                .collect();
            x = sched.step(&mo, i, &x);
        }
        assert_slice_close(
            &x,
            &[0.3708551, -0.9588825, 0.6503, 1.7937633],
            5e-5,
            "img2img_24_30",
        );

        // FinalSigmasType::SigmaMin with Karras (degenerate final h=0 must stay finite & match Diffusers).
        let x_init = [1.2_f32, -0.8, 0.4, -1.5];
        for lof in [true, false] {
            let mut s = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
                final_sigmas_type: FinalSigmasType::SigmaMin,
                lower_order_final: lof,
                ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
            });
            s.set_timesteps(10);
            let mut cur = x_init.to_vec();
            for i in 0..s.num_inference_steps() {
                let sig = s.sigmas()[i] as f32;
                let mo: Vec<f32> = cur
                    .iter()
                    .zip(c_vec.iter())
                    .map(|(&xv, &cv)| 0.6 * xv + cv * (1.0 + 0.05 * sig))
                    .collect();
                cur = s.step(&mo, i, &cur);
            }
            assert!(cur.iter().all(|v| v.is_finite()));
            assert_slice_close(
                &cur,
                &[0.8978809, 1.5992259, -1.4589573, -1.8915851],
                5e-5,
                &format!("sigma_min_lof_{lof}"),
            );
        }

        // 1-step edge case must complete cleanly without NaN or panic.
        let mut s1 = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(1);
        let x1 = s1.step(&noise, 0, &clean);
        assert!(x1.iter().all(|v| v.is_finite()));
        assert_eq!(x1, s1.convert_model_output(&noise, 0, &clean));
    }

    #[test]
    fn euler_discrete_schedule_matches_diffusers_steps_offset_and_init_noise_sigma() {
        // SDXL base uses `leading` spacing with `steps_offset = 1`:
        // 20 steps -> [951, 901, ..., 51, 1], `init_noise_sigma = sqrt(sigma_max^2 + 1)`.
        let base_cfg = SdxlSchedulerConfig::sdxl_base();
        assert_eq!(base_cfg.steps_offset, 1);
        let lead = build_sdxl_schedule(&base_cfg, 20);
        assert_eq!(lead.timesteps[0], 951.0);
        assert_eq!(lead.timesteps[1], 901.0);
        assert_eq!(*lead.timesteps.last().unwrap(), 1.0);
        let lead_max = lead.sigmas[0];
        let expected_lead_init = (lead_max * lead_max + 1.0).sqrt();
        assert!(
            (lead.init_noise_sigma - expected_lead_init).abs() < 1e-12,
            "Leading init_noise_sigma={} != sqrt(sigma_max^2 + 1)={}",
            lead.init_noise_sigma,
            expected_lead_init
        );

        // `linspace` and `trailing` use `init_noise_sigma = sigma_max` (NOT sqrt(sigma_max^2 + 1)).
        for spacing in [TimestepSpacing::Linspace, TimestepSpacing::Trailing] {
            let sched = build_sdxl_schedule(
                &SdxlSchedulerConfig {
                    timestep_spacing: spacing,
                    ..SdxlSchedulerConfig::sdxl_base()
                },
                20,
            );
            let smax = sched.sigmas[0];
            assert!(
                (sched.init_noise_sigma - smax).abs() < 1e-12,
                "{spacing:?} init_noise_sigma={} != sigma_max={smax}",
                sched.init_noise_sigma
            );
        }

        // Exact FP32 Euler convergence for both Epsilon and VPrediction on an analytic trajectory.
        let x0_true = [0.5_f32, -1.25, 0.75, 2.0];
        let eps_true = [-0.4_f32, 0.8, 0.2, -0.6];
        for pred in [PredictionType::Epsilon, PredictionType::VPrediction] {
            let mut x: Vec<f32> = x0_true
                .iter()
                .zip(eps_true.iter())
                .map(|(&x0, &e)| x0 + (lead.sigmas[0] as f32) * e)
                .collect();
            for w in lead.sigmas.windows(2) {
                let s = w[0];
                let s_next = w[1];
                let inv_sqrt = 1.0 / (s * s + 1.0).sqrt();
                let mo: Vec<f32> = x
                    .iter()
                    .zip(x0_true.iter())
                    .map(|(&xi, &x0)| {
                        let eps_est = (f64::from(xi) - f64::from(x0)) / s;
                        match pred {
                            PredictionType::Epsilon => eps_est as f32,
                            PredictionType::VPrediction => {
                                (inv_sqrt * (eps_est - s * f64::from(x0))) as f32
                            }
                        }
                    })
                    .collect();
                euler_discrete_step_f32(&mut x, &mo, s, s_next, pred);
            }
            assert_slice_close(&x, &x0_true, 1e-4, &format!("euler_f32_{pred:?}"));
        }
    }

    #[test]
    fn ddim_30_step_schedule_matches_diffusers_sdxl_config() {
        let sched = DdimScheduler::sdxl_ddim(30);
        assert_eq!(sched.num_inference_steps(), 30);
        assert_eq!(sched.init_noise_sigma(), 1.0);
        assert!(!sched.config().clip_sample);
        assert!(!sched.config().set_alpha_to_one);
        assert_eq!(sched.config().steps_offset, 1);
        assert_eq!(sched.config().timestep_spacing, TimestepSpacing::Leading);
        assert_eq!(sched.final_alpha_cumprod(), sched.alphas_cumprod()[0]);

        // Exact Diffusers DDIMScheduler (num_train_timesteps=1000, steps=30, leading, offset=1):
        // step_ratio = 1000 // 30 = 33 -> [958, 925, 892, ..., 67, 34, 1].
        let expected: Vec<usize> = (0..30).rev().map(|i| i * 33 + 1).collect();
        assert_eq!(sched.timesteps(), expected.as_slice());
        assert_eq!(sched.timesteps()[0], 958);
        assert_eq!(sched.timesteps()[1], 925);
        assert_eq!(sched.timesteps()[28], 34);
        assert_eq!(sched.timesteps()[29], 1);

        assert_eq!(sched.img2img_start_step(0.2), 24);
        assert_eq!(sched.img2img_start_step(1.0), 0);

        let sample = [1.0_f32, -2.0, 0.5, 3.0];
        assert_eq!(sched.scale_model_input(&sample, 0), &sample);
    }

    #[test]
    fn ddim_eta_zero_vs_eta_one_and_epsilon_vs_v_prediction_consistency() {
        let sched_eps = DdimScheduler::sdxl_ddim(30);
        let mut sched_v = DdimScheduler::new(DdimSchedulerConfig::sdxl_ddim_v_prediction());
        sched_v.set_timesteps(30);

        let x0_true = [0.5_f32, -1.25, 0.75, 2.0];
        let eps_true = [-0.4_f32, 0.8, 0.2, -0.6];
        let var_noise = [0.3_f32, -0.9, 1.1, -0.2];

        for step_idx in [0usize, 5, 15, 28, 29] {
            let t = sched_eps.timesteps()[step_idx];
            let alpha_t = sched_eps.alphas_cumprod()[t];
            let sqrt_a = alpha_t.sqrt();
            let sqrt_b = (1.0 - alpha_t).sqrt();

            let x_t = sched_eps.add_noise(&x0_true, &eps_true, step_idx);
            let v_true: Vec<f32> = x0_true
                .iter()
                .zip(eps_true.iter())
                .map(|(&x0, &e)| (sqrt_a * f64::from(e) - sqrt_b * f64::from(x0)) as f32)
                .collect();

            // eta=0.0 ignores variance_noise and matches between Epsilon and VPrediction.
            let det_none = sched_eps.step(&eps_true, step_idx, &x_t, 0.0, None);
            let det_with_vn = sched_eps.step(&eps_true, step_idx, &x_t, 0.0, Some(&var_noise));
            assert_eq!(det_none, det_with_vn);

            let det_v = sched_v.step(&v_true, step_idx, &x_t, 0.0, None);
            assert_slice_close(&det_none, &det_v, 1e-5, &format!("ddim_eta0_step{step_idx}"));

            // eta=1.0 adds stochastic variance_noise and matches between Epsilon and VPrediction.
            let stoch_eps = sched_eps.step(&eps_true, step_idx, &x_t, 1.0, Some(&var_noise));
            let stoch_v = sched_v.step(&v_true, step_idx, &x_t, 1.0, Some(&var_noise));
            assert_slice_close(&stoch_eps, &stoch_v, 1e-5, &format!("ddim_eta1_step{step_idx}"));

            // Stochastic eta=1.0 step strictly differs from deterministic eta=0.0 step.
            let diff = det_none
                .iter()
                .zip(stoch_eps.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                diff > 1e-4,
                "DDIM eta=1.0 must differ from eta=0.0 at step {step_idx} (diff={diff})"
            );
        }
    }

    #[test]
    fn ddim_30_step_converges_on_analytic_linear_field() {
        let x0_true = [0.5_f32, -1.25, 0.75, 2.0];
        let eps_true = [-0.4_f32, 0.8, 0.2, -0.6];

        for set_alpha_to_one in [false, true] {
            for pred in [PredictionType::Epsilon, PredictionType::VPrediction] {
                let mut sched = DdimScheduler::new(DdimSchedulerConfig {
                    prediction_type: pred,
                    set_alpha_to_one,
                    ..DdimSchedulerConfig::sdxl_ddim()
                });
                sched.set_timesteps(30);
                let mut x = sched.add_noise(&x0_true, &eps_true, 0);
                for step_idx in 0..sched.num_inference_steps() {
                    let t = sched.timesteps()[step_idx];
                    let alpha_t = sched.alphas_cumprod()[t];
                    let sqrt_a = alpha_t.sqrt();
                    let sqrt_b = (1.0 - alpha_t).sqrt();
                    let mo: Vec<f32> = x
                        .iter()
                        .zip(x0_true.iter())
                        .map(|(&xi, &x0)| {
                            let eps_est = (f64::from(xi) - sqrt_a * f64::from(x0)) / sqrt_b;
                            match pred {
                                PredictionType::Epsilon => eps_est as f32,
                                PredictionType::VPrediction => {
                                    (sqrt_a * eps_est - sqrt_b * f64::from(x0)) as f32
                                }
                            }
                        })
                        .collect();
                    sched.step_in_place(&mut x, &mo, step_idx, 0.0, None);
                }
                let final_a = sched.final_alpha_cumprod();
                let expected: Vec<f32> = x0_true
                    .iter()
                    .zip(eps_true.iter())
                    .map(|(&x0, &e)| {
                        (final_a.sqrt() * f64::from(x0) + (1.0 - final_a).sqrt() * f64::from(e))
                            as f32
                    })
                    .collect();
                assert_slice_close(
                    &x,
                    &expected,
                    1e-5,
                    &format!("ddim_analytic_{pred:?}_alpha1_{set_alpha_to_one}"),
                );
            }
        }
    }

    #[test]
    fn ddim_step_coeffs_matches_step_in_place_for_epsilon_and_v_prediction() {
        let sample_init = [0.42_f32, -1.15, 0.77, 1.85, -0.33, 0.09];
        let model_out = [-0.55_f32, 0.91, -0.18, 0.64, 1.12, -0.47];
        let var_noise = [0.25_f32, -0.60, 0.85, -0.15, 0.40, -0.95];

        for pred in [PredictionType::Epsilon, PredictionType::VPrediction] {
            let mut sched = DdimScheduler::new(DdimSchedulerConfig {
                prediction_type: pred,
                ..DdimSchedulerConfig::sdxl_ddim()
            });
            sched.set_timesteps(30);
            for eta in [0.0_f64, 1.0_f64] {
                for step_idx in [0usize, 8, 15, 29] {
                    let expected = sched.step(
                        &model_out,
                        step_idx,
                        &sample_init,
                        eta,
                        (eta > 0.0).then_some(var_noise.as_slice()),
                    );
                    let coeffs = sched.step_coeffs(step_idx, eta);
                    let actual: Vec<f32> = sample_init
                        .iter()
                        .zip(model_out.iter())
                        .zip(var_noise.iter())
                        .map(|((&x, &m), &vn)| {
                            let mut y = x * (coeffs.sample_coeff as f32)
                                + m * (coeffs.model_coeff as f32);
                            if coeffs.noise_coeff > 0.0 {
                                y += vn * (coeffs.noise_coeff as f32);
                            }
                            y
                        })
                        .collect();
                    assert_slice_close(
                        &actual,
                        &expected,
                        1e-5,
                        &format!("ddim_coeffs_{pred:?}_eta{eta}_step{step_idx}"),
                    );
                }
            }
        }
    }
}
