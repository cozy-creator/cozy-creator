//! Exact SDXL EulerDiscrete / EDM / Karras scheduler math, CFG blending, and
//! micro-conditioning `time_ids` (`[H, W, 0, 0, H, W]`) sinusoidal embeddings.
//!
//! Matches HuggingFace Diffusers `EulerDiscreteScheduler` (`scaled_linear`,
//! `beta_start = 0.00085`, `beta_end = 0.012`, `num_train_timesteps = 1000`) and
//! `UNet2DConditionModel` `Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)`.

use ember_dit::scheduler::f32_to_bf16_bits;
use serde::{Deserialize, Serialize};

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

/// Complete configuration of the SDXL `EulerDiscreteScheduler`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SdxlSchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub timestep_spacing: TimestepSpacing,
    pub sigma_schedule: SigmaSchedule,
    pub prediction_type: PredictionType,
}

impl Default for SdxlSchedulerConfig {
    fn default() -> Self {
        Self::sdxl_base()
    }
}

impl SdxlSchedulerConfig {
    /// Standard SDXL Base 1.0 `EulerDiscreteScheduler` (`leading` spacing, `epsilon` prediction).
    pub fn sdxl_base() -> Self {
        Self {
            num_train_timesteps: SDXL_NUM_TRAIN_TIMESTEPS,
            beta_start: SDXL_BETA_START,
            beta_end: SDXL_BETA_END,
            timestep_spacing: TimestepSpacing::Leading,
            sigma_schedule: SigmaSchedule::Standard,
            prediction_type: PredictionType::Epsilon,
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
        let n = self.num_train_timesteps.max(2);
        let b0 = self.beta_start.sqrt();
        let b1 = self.beta_end.sqrt();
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

    /// Compute the discrete training sigma table `sigmas[t] = sqrt((1 - alpha_bar[t]) / alpha_bar[t])`.
    pub fn train_sigmas(&self) -> Vec<f64> {
        self.alphas_cumprod()
            .into_iter()
            .map(|ab| ((1.0 - ab) / ab).sqrt())
            .collect()
    }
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
                .map(|i| (i * step_ratio) as f64)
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
    let init_noise_sigma = match cfg.timestep_spacing {
        TimestepSpacing::Linspace | TimestepSpacing::Trailing => (sigma_max * sigma_max + 1.0).sqrt(),
        TimestepSpacing::Leading => sigma_max,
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
    let half = dim / 2;
    let neg_log_max_period = -(10000.0_f64.ln());
    let mut cos_part = Vec::with_capacity(half);
    let mut sin_part = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = neg_log_max_period * (i as f64) / (half as f64);
        let arg = value * exponent.exp();
        cos_part.push(arg.cos() as f32);
        sin_part.push(arg.sin() as f32);
    }
    // `flip_sin_to_cos = True`: `[cos; sin]`.
    cos_part.into_iter().chain(sin_part).collect()
}

/// Same as [`sdxl_sinusoidal_embedding_f32`], encoded directly as little-endian BF16 bytes.
pub fn sdxl_sinusoidal_embedding_bf16(value: f64, dim: usize) -> Vec<u8> {
    let f32s = sdxl_sinusoidal_embedding_f32(value, dim);
    let mut out = Vec::with_capacity(f32s.len() * 2);
    for v in f32s {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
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
