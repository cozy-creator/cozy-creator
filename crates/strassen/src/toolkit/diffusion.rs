//! Model-agnostic diffusion schedules, unified solvers, compile-time-safe named-field CFG,
//! and strict-FP32 `img2img_init` (`strassen::toolkit::diffusion`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero hardcoded model names, and immutable schedules.

#![forbid(unsafe_code)]

mod reference_tokens;
pub mod regione;
mod schedules;
mod solvers;
pub mod spatial_prune;
mod thin_clip;
mod white_margins;

pub use reference_tokens::KeptTokens;
pub use regione::{
    DEFAULT_REGIONE_BG_CORE_MARGIN, DEFAULT_REGIONE_BG_CORE_MULTIPLIER,
    DEFAULT_REGIONE_BG_SUBTLE_MARGIN, DEFAULT_REGIONE_BG_SUBTLE_MULTIPLIER,
    DEFAULT_REGIONE_BUCKET_ALIGN, DEFAULT_REGIONE_CELL_ENERGY_THRESHOLD,
    DEFAULT_REGIONE_HALO_SIDE_FRACTION, DEFAULT_REGIONE_MAX_CHANNEL_MEAN_SHIFT,
    DEFAULT_REGIONE_MAX_GLOBAL_MEAN_SHIFT, DEFAULT_REGIONE_MAX_INACTIVE_MEAN_ENERGY,
    DEFAULT_REGIONE_MAX_INACTIVE_SUBTLE_FRACTION, DEFAULT_REGIONE_MAX_QUADRANT_CHANNEL_CONTRAST,
    DEFAULT_REGIONE_MAX_QUADRANT_CHANNEL_MEAN_SHIFT, DEFAULT_REGIONE_MAX_QUADRANT_CONTRAST,
    DEFAULT_REGIONE_MAX_QUADRANT_MEAN_SHIFT, DEFAULT_REGIONE_MIN_HALO_TOKENS,
    DEFAULT_REGIONE_MIN_STEPS, DEFAULT_REGIONE_PROBE_TARGET_SIGMA,
    DEFAULT_REGIONE_STRONG_SINGLETON_MARGIN, DEFAULT_REGIONE_SUBTLE_CELL_ENERGY_THRESHOLD,
    RegioneBypassReason, RegioneDecision, RegionePartition, RegionePruneConfig,
    RegioneRefreshVerdict, RegioneSchedule, RegioneSelectionStats, RegioneTelemetry,
    analytical_bg_weights, check_regione_refresh_drift, choose_coarse_bucket,
    estimate_x0_from_euler_step_f32, estimate_x0_from_velocity_f32, i32_vec_to_host_tensor,
    interpolate_bg_latent_f32, interpolate_bg_tokens, regione_author_err, regione_env_enabled,
    scatter_active_and_frozen_tokens, select_regione_partition,
};
pub use spatial_prune::{
    CompressedRefCoords, SpatialRefCompressResult, SpatialRefPruneConfig, SpatialRefPruneStats,
    SpatialRgbGuide, compress_spatial_ref_tokens, compress_spatial_ref_tokens_with_rgb_guide,
    validate_compressed_ref_coords,
};
pub use thin_clip::{ClipGrid, thin_clip, thin_clip_range};
pub use white_margins::cut_white_margins;
pub use schedules::{
    DiscreteSchedule, LogitNormalSchedule, SchedulerSpec, SdxlSigmaSpacing, SdxlTimestepSpacing,
    SigmaScheduleSpec, alphas_cumprod_to_sigmas, beta_ppf_f64, build_sdxl_discrete_schedule,
    ddim_add_noise, ddim_timesteps, double_shifted_unipc_schedule, img2img_start_step, ndtri_f64,
    scale_model_input_factor, scaled_linear_alphas_cumprod, sigma_to_alpha_sigma_t,
    sigma_to_lambda_vp, sigma_to_timestep_log, vp_add_noise,
};
pub use solvers::{
    DdimStepCoeffs, DiffusionSolver, EulerAncestral, FlashSampler, SolverKind,
    ddim_step_coeffs_from_alphas, ddim_step_from_alphas_in_place,
};

use serde::{Deserialize, Serialize};

pub use crate::adapter::{f16_bits_to_f32, f32_to_f16_bits};
use crate::exec::WeightEncoding;
use crate::prelude::{AuthorError, AuthorResult, Request};
use crate::{Error, Result};

/// Exact IEEE-754 round-to-nearest-even `f32 -> bf16` bit representation.
#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) >> 16;
    // NaNs stay NaNs, as quiet ones. No early return for them, so that several values are done at once: 1.6 µs for 5,120, not 15.5.
    let quiet = (bits >> 16) | 0x0040;
    (if (bits & 0x7fff_ffff) > 0x7f80_0000 { quiet } else { rounded }) as u16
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

/// Encode an `f32` slice as little-endian BF16 bytes (`vals.len() * 2` B).
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

/// Decode little-endian BF16 bytes into `Vec<f32>` (ignores any trailing odd byte).
pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
        .collect()
}

/// Convert raw little-endian bytes of `F16`, `BF16`, or `F32` tensor data into little-endian BF16 bytes.
pub fn convert_bytes_to_bf16(dtype_name: &str, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype_name {
        "BF16" | "bf16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "BF16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw.to_vec())
        }
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "F16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len());
            for &[lo, hi] in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes([lo, hi]));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Config(format!(
                    "F32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            let values = raw.as_chunks::<4>().0.iter();
            let bf16 = values.map(|&b| f32_to_bf16_bits(f32::from_le_bytes(b)).to_le_bytes());
            Ok(bf16.collect::<Vec<_>>().into_flattened())
        }
        other => Err(Error::Config(format!(
            "unsupported tensor dtype {other:?} for BF16 conversion"
        ))),
    }
}

/// The slot that holds an FP16 VAE's weights in BF16, for [`in_fp16_or_bf16`].
#[inline]
pub fn vae_bf16_fallback_slot(slot: &str) -> String {
    format!("{slot}_bf16")
}

/// What `run` makes on `slot`, a VAE. An FP16 one whose values outgrow the type, or that has a convolution cuDNN doesn't take in it,
/// runs again on its BF16 slot. `run` says beside its result whether it's finite.
pub async fn in_fp16_or_bf16<'r, T>(
    req: &mut Request<'r>,
    slot: &str,
    probe_key: &str,
    what: &str,
    run: impl AsyncFn(&mut Request<'r>, &str) -> AuthorResult<(T, bool)>,
) -> AuthorResult<T> {
    let not_finite = |types: &str| AuthorError::InvalidOp { op: what.to_owned(), detail: format!("it produced values that aren't finite{types}") };
    let failed = match run(req, slot).await {
        Ok((made, true)) => return Ok(made),
        Ok((_, false)) => not_finite(""),
        Err(err) if err.is_declined() => err,
        Err(err) => return Err(err),
    };
    let fallback = vae_bf16_fallback_slot(slot);
    if req.weight_encoding(Some(slot), probe_key) != Some(WeightEncoding::F16)
        || req.weight_encoding(Some(&fallback), probe_key) != Some(WeightEncoding::Bf16)
    {
        return Err(failed);
    }
    tracing::warn!(slot, fallback = %fallback, "{what} in FP16: {failed}; it runs again in BF16");
    match run(req, &fallback).await? {
        (made, true) => Ok(made),
        (_, false) => Err(not_finite(", in FP16 and again in BF16")),
    }
}

/// Convert raw little-endian bytes of `F32`, `BF16`, or `F16` tensor data into `Vec<f32>`.
pub fn convert_bytes_to_f32(dtype_name: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype_name {
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Config(format!(
                    "F32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        "BF16" | "bf16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "BF16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "F16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(Error::Config(format!(
            "unsupported tensor dtype {other:?} for F32 conversion"
        ))),
    }
}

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

/// Exponential flow-matching time shift: `exp(mu) / (exp(mu) + (1 / t - 1))`.
/// Exact endpoints: `t <= 0.0 -> 0.0`, `t >= 1.0 -> 1.0`.
#[inline]
pub fn exponential_time_shift(mu: f64, t: f64) -> f64 {
    ShiftLaw::Exponential { mu }.apply(t)
}

/// Rational rectified-flow time shift: `shift * t / (1 + (shift - 1) * t)`.
/// Exact endpoints: `t <= 0.0 -> 0.0`, `t >= 1.0 -> 1.0`.
#[inline]
pub fn rational_time_shift(shift: f64, t: f64) -> f64 {
    ShiftLaw::Rational { shift }.apply(t)
}

/// Rectified-flow rational-shifted linear schedule (`shift * t / (1 + (shift - 1) * t)` over
/// `linspace(1.0, 0.0, steps + 1)`).
pub fn shifted_linear_schedule(steps: usize, shift: f64) -> Vec<f64> {
    TimestepSchedule::shifted_rational(steps, shift).into_sigmas()
}

/// Stretch a shifted sigma schedule so its final non-zero sigma lands exactly on `shift_terminal`
/// (Diffusers `FlowMatchEulerDiscreteScheduler.stretch_shift_to_terminal`).
pub fn stretch_shift_to_terminal(sigmas: &mut [f64], shift_terminal: f64) {
    let Some(&last) = sigmas.last() else { return };
    let scale = (1.0 - last) / (1.0 - shift_terminal);
    if scale == 0.0 || !scale.is_finite() {
        return;
    }
    for s in sigmas.iter_mut() {
        *s = 1.0 - ((1.0 - *s) / scale);
    }
}

/// Truncate a decreasing rectified-flow timestep/sigma schedule for img2img / upscale start
/// noising: returns `[denoise, *(t for t in timesteps if t < denoise)]` when `0 < denoise < 1`,
/// or the unmodified schedule when `denoise == 1.0`.
pub fn truncate_schedule_for_denoise(timesteps: &[f64], denoise: f64) -> Result<Vec<f64>> {
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(Error::Config(format!(
            "denoise must be finite and in (0, 1], got {denoise}"
        )));
    }
    if timesteps.len() < 2 {
        return Err(Error::Config(format!(
            "timestep schedule must contain at least 2 entries, got {}",
            timesteps.len()
        )));
    }
    if denoise >= 1.0 {
        return Ok(timesteps.to_vec());
    }
    let mut truncated = Vec::with_capacity(timesteps.len());
    truncated.push(denoise);
    truncated.extend(timesteps.iter().copied().filter(|&t| t < denoise));
    if truncated.len() < 2 {
        truncated.push(0.0);
    }
    Ok(truncated)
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

    /// Stretch active non-zero sigmas so the final active sigma lands on `shift_terminal`,
    /// preserving any trailing `0.0`.
    pub fn stretch_to_terminal(&self, shift_terminal: f64) -> Result<Self> {
        let mut sigmas = self.sigmas.clone();
        let active_len = if sigmas.last().copied() == Some(0.0) {
            sigmas.len().saturating_sub(1)
        } else {
            sigmas.len()
        };
        stretch_shift_to_terminal(&mut sigmas[..active_len], shift_terminal);
        Self::from_sigmas(sigmas)
    }

    /// Full sigma array (`len == steps() + 1`).
    #[inline]
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    /// Consume this schedule and return its underlying sigma vector (`len == steps() + 1`).
    #[inline]
    pub fn into_sigmas(self) -> Vec<f64> {
        self.sigmas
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

/// Model prediction parameterization accepted by [`Euler`], [`DpmPlusPlus2M`], [`UniPc`], and [`DiffusionSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionKind {
    /// Flow-matching velocity `v = eps - x_0` (`x_0 = x_t - sigma * v`).
    Velocity,
    /// Noise prediction `eps` (`x_0 = x_t - sigma * eps` in EDM/VE form, `(x - sigma_t * eps) / alpha_t` in VP-SDE).
    Epsilon,
    /// Variance-preserving velocity `v = alpha_t * eps - sigma_t * x_0` (`x_0 = alpha_t * x - sigma_t * v`).
    VPrediction,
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
        PredictionKind::VPrediction => {
            let s2_plus_1 = s * s + 1.0;
            let inv_sqrt = 1.0 / s2_plus_1.sqrt();
            latent
                .iter()
                .zip(model_output.iter())
                .map(|(&x, &v)| v * (-s * inv_sqrt) + x / s2_plus_1)
                .collect()
        }
        PredictionKind::Sample => model_output.to_vec(),
    }
}

/// General discrete Euler solver supporting velocity, epsilon, v-prediction, and sample predictions.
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
            PredictionKind::VPrediction => {
                let s = sigma_now as f32;
                let s2_plus_1 = s * s + 1.0;
                let inv_sqrt = 1.0 / s2_plus_1.sqrt();
                let dt32 = dt as f32;
                for (x, &v) in latent.iter_mut().zip(model_output.iter()) {
                    let pred_x0 = v * (-s * inv_sqrt) + (*x) / s2_plus_1;
                    let deriv = (*x - pred_x0) / s.max(1e-12);
                    *x += deriv * dt32;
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

/// Stateful 2nd-order multistep DPM-Solver++(2M) supporting deterministic ODE and stochastic
/// `sde-dpmsolver++` modes (VP-SDE for `Epsilon`/`VPrediction`/`Sample`; rectified-flow for `Velocity`).
#[derive(Debug, Clone)]
pub struct DpmPlusPlus2M {
    prediction: PredictionKind,
    use_sde: bool,
    karras: bool,
    lower_order_final: bool,
    prev_x0: Option<Vec<f32>>,
    prev_sigma: Option<f64>,
    lower_order_nums: usize,
}

impl Default for DpmPlusPlus2M {
    fn default() -> Self { Self::new(PredictionKind::Velocity) }
}

impl DpmPlusPlus2M {
    pub const fn new(prediction: PredictionKind) -> Self { Self::with_options(prediction, false, false) }

    pub const fn with_options(prediction: PredictionKind, use_sde: bool, karras: bool) -> Self {
        Self { prediction, use_sde, karras, lower_order_final: true, prev_x0: None, prev_sigma: None, lower_order_nums: 0 }
    }

    #[inline] pub const fn use_sde(&self) -> bool { self.use_sde }
    #[inline] pub const fn karras(&self) -> bool { self.karras }
    #[inline] pub const fn lower_order_final(&self) -> bool { self.lower_order_final }
    pub fn set_lower_order_final(&mut self, enabled: bool) { self.lower_order_final = enabled; }
    pub fn reset(&mut self) { self.prev_x0 = None; self.prev_sigma = None; self.lower_order_nums = 0; }

    #[inline]
    fn alpha_sigma_lambda(&self, sigma: f64) -> (f64, f64, f64) {
        if self.prediction == PredictionKind::Velocity {
            let s = sigma.clamp(0.0, 1.0);
            let a = 1.0 - s;
            let lam = if s <= 0.0 { f64::INFINITY } else if s >= 1.0 { f64::NEG_INFINITY } else { a.ln() - s.ln() };
            (a, s, lam)
        } else {
            let (a, s) = sigma_to_alpha_sigma_t(sigma);
            (a, s, sigma_to_lambda_vp(sigma))
        }
    }

    fn data_prediction(&self, latent: &[f32], model_output: &[f32], sigma: f64) -> Vec<f32> {
        let (a, s) = sigma_to_alpha_sigma_t(sigma);
        match self.prediction {
            PredictionKind::Velocity => latent.iter().zip(model_output).map(|(&x, &v)| (f64::from(x) - sigma * f64::from(v)) as f32).collect(),
            PredictionKind::Epsilon => latent.iter().zip(model_output).map(|(&x, &e)| ((f64::from(x) - s * f64::from(e)) / a) as f32).collect(),
            PredictionKind::VPrediction => latent.iter().zip(model_output).map(|(&x, &v)| (a * f64::from(x) - s * f64::from(v)) as f32).collect(),
            PredictionKind::Sample => model_output.to_vec(),
        }
    }

    pub fn step(&mut self, latent: &mut [f32], model_output: &[f32], sigma_now: f64, sigma_next: f64) -> Result<()> {
        self.step_with_noise(latent, model_output, sigma_now, sigma_next, None, false)
    }

    pub fn step_with_noise(
        &mut self, latent: &mut [f32], model_output: &[f32],
        sigma_now: f64, sigma_next: f64, noise: Option<&[f32]>, force_first_order: bool,
    ) -> Result<()> {
        if latent.len() != model_output.len() {
            return Err(Error::Config("DpmPlusPlus2M length mismatch".into()));
        }
        let x0 = self.data_prediction(latent, model_output, sigma_now);
        if sigma_next <= 0.0 {
            latent.copy_from_slice(&x0);
            self.prev_x0 = Some(x0);
            self.prev_sigma = Some(sigma_now);
            self.lower_order_nums = (self.lower_order_nums + 1).min(2);
            return Ok(());
        }
        let (_, sigma_s, lam_s) = self.alpha_sigma_lambda(sigma_now);
        let (alpha_t, sigma_t, lam_t) = self.alpha_sigma_lambda(sigma_next);
        let h = lam_t - lam_s;
        let sde_noise = if self.use_sde {
            let vn = noise.ok_or_else(|| Error::Config("DpmPlusPlus2M(use_sde=true) requires Gaussian noise".into()))?;
            if vn.len() != latent.len() { return Err(Error::Config("DpmPlusPlus2M noise length mismatch".into())); }
            Some(vn)
        } else { None };
        let (sample_coeff, x0_scale, noise_coeff) = if self.use_sde {
            let e2 = if !h.is_finite() { 1.0 } else { -(-2.0 * h).exp_m1() };
            let decay = if !h.is_finite() { 0.0 } else { (-h).exp() };
            ((sigma_t / sigma_s.max(1e-12)) * decay, alpha_t * e2, sigma_t * e2.max(0.0).sqrt())
        } else {
            let exp_term = if !h.is_finite() { -1.0 } else { (-h).exp_m1() };
            (sigma_t / sigma_s.max(1e-12), -alpha_t * exp_term, 0.0)
        };
        let inv_2r = if !force_first_order && self.lower_order_nums >= 1 && let Some(ps) = self.prev_sigma {
            let h0 = lam_s - self.alpha_sigma_lambda(ps).2;
            if h.abs() < 1e-12 || h0.abs() < 1e-12 { None }
            else if !h0.is_finite() || !h.is_finite() { Some(0.0) }
            else { Some(0.5 / (h0 / h)) }
        } else { None };
        let (curr_c, prev_c) = inv_2r.map_or((x0_scale, 0.0), |k| (x0_scale * (1.0 + k), -x0_scale * k));
        let prev_slice = inv_2r.and(self.prev_x0.as_deref());
        for (i, (x, &m0)) in latent.iter_mut().zip(x0.iter()).enumerate() {
            let m1 = prev_slice.map_or(0.0, |p| f64::from(p[i]));
            let extra = sde_noise.map_or(0.0, |vn| noise_coeff * f64::from(vn[i]));
            *x = (sample_coeff * f64::from(*x) + curr_c * f64::from(m0) + prev_c * m1 + extra) as f32;
        }
        self.prev_x0 = Some(x0);
        self.prev_sigma = Some(sigma_now);
        self.lower_order_nums = (self.lower_order_nums + 1).min(2);
        Ok(())
    }
}

/// Stateful rectified-flow UniPC-bh2 predictor-corrector (`order` in `1..=2`), matching
/// `FlowUniPCMultistepScheduler` / HiDream-O1 `UniPCSampler` bit-for-bit.
#[derive(Debug, Clone)]
pub struct UniPc {
    prediction: PredictionKind,
    max_order: usize,
    outputs: Vec<Vec<f32>>,
    sigmas: Vec<f64>,
    last: Option<Vec<f32>>,
    last_order: usize,
}

impl Default for UniPc {
    fn default() -> Self { Self::new(PredictionKind::Velocity) }
}

impl UniPc {
    pub const fn new(prediction: PredictionKind) -> Self { Self::with_order(prediction, 2) }
    pub const fn with_order(prediction: PredictionKind, order: usize) -> Self {
        let max_order = if order < 1 { 1 } else if order > 2 { 2 } else { order };
        Self { prediction, max_order, outputs: Vec::new(), sigmas: Vec::new(), last: None, last_order: 0 }
    }
    #[inline] pub const fn order(&self) -> usize { self.max_order }
    pub fn reset(&mut self) { self.outputs.clear(); self.sigmas.clear(); self.last = None; self.last_order = 0; }

    #[inline]
    fn flow_lambda(sigma: f64) -> f64 {
        if sigma <= 0.0 { f64::INFINITY } else if sigma >= 1.0 { f64::NEG_INFINITY } else { (1.0 - sigma).ln() - sigma.ln() }
    }

    fn coefficients(h: f64, rk: Option<f64>) -> (f64, f64, [f64; 2]) {
        if !h.is_finite() { return (-1.0, -1.0, [0.5, 0.0]); }
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = h_phi_1;
        let h_phi_k1 = h_phi_1 / hh - 1.0;
        let b0 = h_phi_k1 / b_h;
        match rk {
            None => (h_phi_1, b_h, [0.5, 0.0]),
            Some(r) if !r.is_finite() => (h_phi_1, b_h, [0.0, b0]),
            Some(r) => {
                let b1 = ((h_phi_k1 / hh - 0.5) * 2.0) / b_h;
                (h_phi_1, b_h, [(b0 - b1) / (1.0 - r), (b1 - r * b0) / (1.0 - r)])
            }
        }
    }

    fn update(&self, sigma_t: f64, x: &[f32], order: usize, corrected: Option<&[f32]>) -> Vec<f32> {
        let len = self.outputs.len();
        let (m0, sigma_s0) = (&self.outputs[len - 1], self.sigmas[len - 1]);
        if sigma_t <= 0.0 && corrected.is_none() && order <= 1 { return m0.clone(); }
        let alpha_t = 1.0 - sigma_t;
        let lam_s0 = Self::flow_lambda(sigma_s0);
        let h = Self::flow_lambda(sigma_t) - lam_s0;
        let rk_prev = (order >= 2 && len >= 2)
            .then(|| ((Self::flow_lambda(self.sigmas[len - 2]) - lam_s0) / h, self.outputs[len - 2].as_slice()));
        let (h_phi_1, b_h, rhos) = Self::coefficients(h, rk_prev.map(|(rk, _)| rk));
        let (xs, ms, bs) = ((sigma_t / sigma_s0) as f32, (alpha_t * h_phi_1) as f32, (alpha_t * b_h) as f32);
        let (prev_w, corr_w, prev_sl) = match (corrected, rk_prev) {
            (None, Some((rk, prev))) => (if rk.is_finite() { (0.5 / rk) as f32 } else { 0.0 }, 0.0_f32, Some(prev)),
            (None, None) => (0.0, 0.0, None),
            (Some(_), Some((rk, prev))) => (if rk.is_finite() { (rhos[0] / rk) as f32 } else { 0.0 }, rhos[1] as f32, Some(prev)),
            (Some(_), None) => (0.0, rhos[0] as f32, None),
        };
        (0..x.len()).map(|i| {
            let base = xs * x[i] - ms * m0[i];
            let res = prev_sl.map_or(0.0, |p| prev_w * (p[i] - m0[i]))
                + corrected.map_or(0.0, |c| corr_w * (c[i] - m0[i]));
            base - bs * res
        }).collect()
    }

    pub fn step(&mut self, latent: &mut [f32], model_output: &[f32], sigma_now: f64, sigma_next: f64) -> Result<()> {
        if latent.len() != model_output.len() {
            return Err(Error::Config("UniPc length mismatch".into()));
        }
        let x0 = convert_to_x0(latent, model_output, sigma_now, self.prediction);
        let current = if !self.outputs.is_empty() && let Some(ref last) = self.last {
            self.update(sigma_now, last, self.last_order, Some(&x0))
        } else {
            latent.to_vec()
        };
        if self.outputs.len() >= 2 { self.outputs.remove(0); self.sigmas.remove(0); }
        self.outputs.push(x0);
        self.sigmas.push(sigma_now);
        let eff_order = if sigma_next <= 0.0 { 1 } else { self.max_order.min(self.outputs.len()) };
        self.last_order = eff_order;
        self.last = Some(current.clone());
        latent.copy_from_slice(&self.update(sigma_next, &current, eff_order, None));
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

/// Canonical alias for [`cfg_blend_slice_f32`]: strict-FP32 CFG blend
/// `out[i] = uncond[i] + scale * (cond[i] - uncond[i])`.
#[inline]
pub fn cfg_blend_f32(args: CfgArgs<'_, [f32]>, out: &mut [f32]) -> Result<()> {
    cfg_blend_slice_f32(args, out)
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

/// Floating-point precision used for sinusoidal frequency & trigonometric evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrigPrecision {
    /// Compute frequencies, angles, and `cos`/`sin` in `f64`, then cast outputs to `f32`.
    F64,
    /// Compute frequencies in `f64` (cast to `f32`) and evaluate angles and `cos`/`sin` in `f32`.
    F32,
}

/// Configuration for Diffusers-style cos-first (`flip_sin_to_cos = true`,
/// `downscale_freq_shift = 0`) sinusoidal timestep embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SinusoidalTimestepConfig {
    /// Scalar multiplier applied to each input timestep before multiplying by frequencies.
    pub scale: f64,
    /// Maximum period (`10_000.0` for standard diffusion embeddings).
    pub max_period: f64,
    /// When `true`, applies `bf16(bf16(t) * scale)` input rounding before trigonometric evaluation.
    pub quantize_input_bf16: bool,
    /// Precision for frequency and `cos`/`sin` evaluation.
    pub trig_precision: TrigPrecision,
    /// When `true`, odd `dim` is accepted with a trailing `0.0` padding channel.
    /// When `false`, odd `dim` is rejected with `Error::Config`.
    pub allow_odd_dim: bool,
}

impl SinusoidalTimestepConfig {
    /// Scaled `bf16(bf16(t) * 1000.0)` with `max_period = 10_000.0` and `f64` trig.
    pub const fn scaled_1000_bf16_f64() -> Self {
        Self {
            scale: 1000.0,
            max_period: 10_000.0,
            quantize_input_bf16: true,
            trig_precision: TrigPrecision::F64,
            allow_odd_dim: false,
        }
    }

    /// Scaled `t * 1000.0` in `f64` trig without input BF16 quantization.
    pub const fn scaled_1000_f64() -> Self {
        Self {
            scale: 1000.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F64,
            allow_odd_dim: false,
        }
    }

    /// Unscaled (`scale = 1.0`) `f64` trig preset.
    pub const fn unscaled_f64() -> Self {
        Self {
            scale: 1.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F64,
            allow_odd_dim: false,
        }
    }

    /// Unscaled (`scale = 1.0`) pure `f32` trig preset.
    pub const fn unscaled_f32() -> Self {
        Self {
            scale: 1.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F32,
            allow_odd_dim: false,
        }
    }

    /// Scaled `1000.0 * t` in `f32` trig with odd `dim` trailing-zero padding allowed.
    pub const fn scaled_1000_f32_padded() -> Self {
        Self {
            scale: 1000.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F32,
            allow_odd_dim: true,
        }
    }
}

fn validate_sinusoidal_args<T: Copy + Into<f64>>(
    values: &[T],
    dim: usize,
    cfg: SinusoidalTimestepConfig,
) -> Result<()> {
    if dim == 0 || (!cfg.allow_odd_dim && !dim.is_multiple_of(2)) {
        return Err(Error::Config(format!(
            "sinusoidal timestep embedding requires positive {} dim, got {dim}",
            if cfg.allow_odd_dim { "non-zero" } else { "even" }
        )));
    }
    if !cfg.max_period.is_finite() || cfg.max_period <= 0.0 {
        return Err(Error::Config(format!(
            "sinusoidal max_period must be finite and positive, got {}",
            cfg.max_period
        )));
    }
    if !cfg.scale.is_finite() {
        return Err(Error::Config(format!(
            "sinusoidal scale must be finite, got {}",
            cfg.scale
        )));
    }
    for &raw in values {
        let t: f64 = raw.into();
        if !t.is_finite() {
            return Err(Error::Config(format!(
                "sinusoidal timestep must be finite, got {t}"
            )));
        }
    }
    Ok(())
}

/// Compute Diffusers-style cos-first (`[cos; sin]`) sinusoidal timestep embeddings as `Vec<f32>`
/// (`values.len() * dim` elements).
pub fn sinusoidal_timestep_embedding_f32<T: Copy + Into<f64>>(
    values: &[T],
    dim: usize,
    cfg: SinusoidalTimestepConfig,
) -> Result<Vec<f32>> {
    validate_sinusoidal_args(values, dim, cfg)?;
    let half = dim / 2;
    let neg_log_max = -(cfg.max_period.ln());
    let mut out = Vec::with_capacity(values.len() * dim);

    match cfg.trig_precision {
        TrigPrecision::F64 => {
            let freqs: Vec<f64> = (0..half)
                .map(|i| (neg_log_max * (i as f64) / (half as f64)).exp())
                .collect();
            for &raw in values {
                let t: f64 = raw.into();
                let scaled = if cfg.quantize_input_bf16 {
                    let t_bf16 = quantize_bf16(t as f32);
                    f64::from(quantize_bf16(t_bf16 * (cfg.scale as f32)))
                } else if cfg.scale == 1.0 {
                    t
                } else {
                    t * cfg.scale
                };
                for &freq in &freqs {
                    out.push((scaled * freq).cos() as f32);
                }
                for &freq in &freqs {
                    out.push((scaled * freq).sin() as f32);
                }
                if !dim.is_multiple_of(2) {
                    out.push(0.0);
                }
            }
        }
        TrigPrecision::F32 => {
            let freqs: Vec<f32> = (0..half)
                .map(|i| ((neg_log_max * (i as f64) / (half as f64)).exp()) as f32)
                .collect();
            let scale_f32 = cfg.scale as f32;
            for &raw in values {
                let t_f32 = raw.into() as f32;
                let scaled = if cfg.quantize_input_bf16 {
                    let t_bf16 = quantize_bf16(t_f32);
                    quantize_bf16(t_bf16 * scale_f32)
                } else if cfg.scale == 1.0 {
                    t_f32
                } else {
                    scale_f32 * t_f32
                };
                for &freq in &freqs {
                    out.push((scaled * freq).cos());
                }
                for &freq in &freqs {
                    out.push((scaled * freq).sin());
                }
                if !dim.is_multiple_of(2) {
                    out.push(0.0);
                }
            }
        }
    }

    Ok(out)
}

/// Canonical alias for [`sinusoidal_timestep_embedding_f32`]: Diffusers-style cos-first
/// (`[cos; sin]`) sinusoidal timestep embeddings as `Vec<f32>`.
#[inline]
pub fn sinusoidal_timestep_embedding<T: Copy + Into<f64>>(
    values: &[T],
    dim: usize,
    cfg: SinusoidalTimestepConfig,
) -> Result<Vec<f32>> {
    sinusoidal_timestep_embedding_f32(values, dim, cfg)
}

/// Compute Diffusers-style cos-first (`[cos; sin]`) sinusoidal timestep embeddings encoded directly
/// as little-endian BF16 bytes (`values.len() * dim * 2` B).
pub fn sinusoidal_timestep_embedding_bf16<T: Copy + Into<f64>>(
    values: &[T],
    dim: usize,
    cfg: SinusoidalTimestepConfig,
) -> Result<Vec<u8>> {
    let f32s = sinusoidal_timestep_embedding_f32(values, dim, cfg)?;
    let mut out = Vec::with_capacity(f32s.len() * 2);
    for v in f32s {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    Ok(out)
}

/// Base unshifted sigma grid shape for [`FlowMatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlowMatchGrid {
    /// `t_i = 1.0 - i / n` for `i in 0..=n` (already ends at `0.0`).
    Inclusive,
    /// Diffusers `linspace(1.0, 1.0 / n, n)` (`[1.0]` when `n == 1`).
    DiffusersLinspace,
}

/// Time-shift transform applied by [`FlowMatch`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FlowMatchShiftKind {
    /// Identity (`t` unchanged).
    None,
    /// Rational rectified-flow shift: `shift * t / (1 + (shift - 1) * t)`.
    Rational(f64),
    /// Exponential shift: `exp(mu) / (exp(mu) + (1 / t - 1))`.
    Exponential(f64),
    /// Linear sequence-length shift `mu = m * seq_len + b` mapped through exponential or rational shift.
    SeqLinear {
        base_len: usize,
        max_len: usize,
        base: f64,
        max: f64,
        exponential: bool,
    },
}

/// Floating-point precision for [`FlowMatch`] shift evaluation and rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlowMatchPrecision {
    /// Evaluate shift in `f64` and keep `f64` outputs.
    F64,
    /// Evaluate rational shift in `f32` (casting grid point and shift to `f32`, widening to `f64`).
    F32,
    /// Evaluate shift and optional terminal stretch in `f64`, then round outputs to `f32` widened to `f64`.
    F64RoundedToF32,
}

/// Declarative flow-matching sigma schedule recipe unifying Diffusers
/// `FlowMatchEulerDiscreteScheduler.set_timesteps` and img2img truncation across model crates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlowMatch {
    pub grid: FlowMatchGrid,
    pub shift: FlowMatchShiftKind,
    pub terminal: Option<f64>,
    pub append_zero: bool,
    pub precision: FlowMatchPrecision,
}

impl FlowMatch {
    /// Generate the shifted sigma schedule for `steps` and `seq_len` (used only by `SeqLinear`).
    pub fn sigmas(&self, steps: usize, seq_len: usize) -> Vec<f64> {
        let n = steps.max(1);
        let mut sigmas: Vec<f64> = match self.grid {
            FlowMatchGrid::Inclusive => (0..=n)
                .map(|i| {
                    if i == n {
                        0.0
                    } else {
                        1.0 - (i as f64) / (n as f64)
                    }
                })
                .collect(),
            FlowMatchGrid::DiffusersLinspace => {
                if n == 1 {
                    vec![1.0]
                } else {
                    let end = 1.0 / (n as f64);
                    (0..n)
                        .map(|i| 1.0 + (end - 1.0) * (i as f64) / ((n - 1) as f64))
                        .collect()
                }
            }
        };

        let resolved = match self.shift {
            FlowMatchShiftKind::None => FlowMatchShiftKind::None,
            FlowMatchShiftKind::Rational(s) => FlowMatchShiftKind::Rational(s),
            FlowMatchShiftKind::Exponential(mu) => FlowMatchShiftKind::Exponential(mu),
            FlowMatchShiftKind::SeqLinear {
                base_len,
                max_len,
                base,
                max,
                exponential,
            } => {
                let mu = linear_seq_shift(seq_len, base_len, max_len, base, max);
                if exponential {
                    FlowMatchShiftKind::Exponential(mu)
                } else {
                    FlowMatchShiftKind::Rational(mu)
                }
            }
        };

        match resolved {
            FlowMatchShiftKind::None => {}
            FlowMatchShiftKind::Rational(shift) => match self.precision {
                FlowMatchPrecision::F32 => {
                    let sh = shift as f32;
                    for s in &mut sigmas {
                        let s_f32 = *s as f32;
                        *s = f64::from((sh * s_f32) / (1.0 + (sh - 1.0) * s_f32));
                    }
                }
                FlowMatchPrecision::F64 | FlowMatchPrecision::F64RoundedToF32 => {
                    if (shift - 1.0).abs() > f64::EPSILON {
                        for s in &mut sigmas {
                            *s = rational_time_shift(shift, *s);
                        }
                    }
                }
            },
            FlowMatchShiftKind::Exponential(mu) => {
                for s in &mut sigmas {
                    *s = exponential_time_shift(mu, *s);
                }
            }
            FlowMatchShiftKind::SeqLinear { .. } => unreachable!(),
        }

        if let Some(terminal) = self.terminal {
            stretch_shift_to_terminal(&mut sigmas, terminal);
        }

        if self.precision == FlowMatchPrecision::F64RoundedToF32 {
            for s in &mut sigmas {
                *s = f64::from(*s as f32);
            }
        }

        if self.append_zero {
            sigmas.push(0.0);
        }
        sigmas
    }

    /// Generate the schedule and truncate it for img2img / upscale `strength` (`0 < strength <= 1`).
    pub fn truncate(&self, steps: usize, seq_len: usize, strength: f64) -> Result<Vec<f64>> {
        let full = self.sigmas(steps, seq_len);
        truncate_schedule_for_denoise(&full, strength)
    }
}

/// One strict-FP32 masked rectified-flow Euler / ancestral Euler step.
///
/// - When `eta == 0.0`: deterministic rectified-flow Euler step on editable tokens (`mask > 0`),
///   preserving `clean` bit-identically where `mask <= 0`.
/// - When `eta > 0.0` and `next_sigma > 0.0`: steps down to
///   `sigma_down = next_sigma * (1 + (next_sigma / sigma - 1) * eta)` and variance-preserving
///   renoises to `next_sigma` using caller-supplied `noise` (`N(0, 1)` FP32 slice of length
///   `sample.len()`).
/// - Held conditioning tokens (`mask[i] <= 0.0`) remain bit-identical to `clean[i]`.
#[allow(clippy::too_many_arguments)]
pub fn ancestral_euler_step(
    sample: &mut [f32],
    velocity: &[f32],
    clean: &[f32],
    mask: &[f32],
    sigma: f64,
    next_sigma: f64,
    eta: f64,
    noise: Option<&[f32]>,
) -> Result<()> {
    let n = sample.len();
    if velocity.len() != n || clean.len() != n || mask.len() != n {
        return Err(Error::Config(format!(
            "ancestral_euler_step length mismatch: sample={n}, velocity={}, clean={}, mask={}",
            velocity.len(),
            clean.len(),
            mask.len()
        )));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(Error::Config(format!(
            "ancestral_euler_step sigma ({sigma}) must be finite and > 0"
        )));
    }
    if !next_sigma.is_finite() || next_sigma < 0.0 || next_sigma > sigma {
        return Err(Error::Config(format!(
            "ancestral_euler_step next_sigma ({next_sigma}) must be finite and in [0, {sigma}]"
        )));
    }
    if !eta.is_finite() || eta < 0.0 {
        return Err(Error::Config(format!(
            "ancestral_euler_step eta ({eta}) must be finite and >= 0"
        )));
    }
    if !mask.iter().any(|&m| m > 0.0) {
        return Ok(());
    }

    let s_f32 = sigma as f32;
    if next_sigma == 0.0 {
        for i in 0..n {
            let m = mask[i];
            sample[i] = if m <= 0.0 {
                clean[i]
            } else {
                let x0 = sample[i] - velocity[i] * s_f32;
                clean[i] + m * (x0 - clean[i])
            };
        }
        return Ok(());
    }

    let down = next_sigma * (1.0 + (next_sigma / sigma - 1.0) * eta);
    let ratio = (down / sigma) as f32;
    let one_minus_ratio = (1.0 - down / sigma) as f32;

    if eta <= 0.0 {
        for i in 0..n {
            let m = mask[i];
            if m <= 0.0 {
                sample[i] = clean[i];
                continue;
            }
            let x0 = sample[i] - velocity[i] * s_f32;
            let denoised = clean[i] + m * (x0 - clean[i]);
            sample[i] = ratio * sample[i] + one_minus_ratio * denoised;
        }
        return Ok(());
    }

    let noise = noise.ok_or_else(|| {
        Error::Config("ancestral_euler_step requires Gaussian noise slice when eta > 0".into())
    })?;
    if noise.len() != n {
        return Err(Error::Config(format!(
            "ancestral_euler_step noise length {} != sample length {n}",
            noise.len()
        )));
    }

    let kept = 1.0 - next_sigma;
    let lowered = 1.0 - down;
    let (scale_kept, renoise) = if lowered.abs() <= 1e-12 {
        (1.0_f32, 0.0_f32)
    } else {
        let ratio_kl = kept / lowered;
        let var = (next_sigma * next_sigma - down * down * ratio_kl * ratio_kl).max(0.0);
        (ratio_kl as f32, var.sqrt() as f32)
    };
    for i in 0..n {
        let m = mask[i];
        if m <= 0.0 {
            sample[i] = clean[i];
            continue;
        }
        let x0 = sample[i] - velocity[i] * s_f32;
        let denoised = clean[i] + m * (x0 - clean[i]);
        let stepped = ratio * sample[i] + one_minus_ratio * denoised;
        let updated = scale_kept * stepped + noise[i] * renoise;
        sample[i] = clean[i] + m * (updated - clean[i]);
    }
    Ok(())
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
    fn named_cfg_args_blend_preserves_direction() {
        let args = CfgArgs { cond: &[1.0_f32, -0.5][..], uncond: &[0.25_f32, 0.5][..], scale: 4.0 };
        let mut out = [0.0_f32; 2];
        cfg_blend_slice_f32(args, &mut out).unwrap();
        assert_eq!(out, [3.25, -3.5]);
    }

    #[test]
    fn img2img_init_preserves_full_f32_precision_without_bf16_truncation() {
        // Values whose F32 blend lands well away from BF16 grid points (confirming ZERO silent
        // F32->BF16 truncation).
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
        let s32 = (1.0 - t0) as f32;
        let n32 = t0 as f32;
        let mut legacy = [0.0_f32; 4];
        for i in 0..4 {
            legacy[i] = quantize_bf16(s32 * start[i] + n32 * noise[i]);
        }

        let mut max_legacy_err = 0.0_f32;
        for i in 0..4 {
            let exact = ((1.0 - t0) * f64::from(start[i]) + t0 * f64::from(noise[i])) as f32;
            assert_eq!(out[i].to_bits(), exact.to_bits());
            // Confirm BF16-truncating init loses precision on every element.
            assert_ne!(
                out[i].to_bits(),
                legacy[i].to_bits(),
                "new F32 img2img_init must preserve precision lost by BF16 init at index {i}"
            );
            max_legacy_err = max_legacy_err.max((exact - legacy[i]).abs());
        }
        assert!(
            max_legacy_err > 1e-3,
            "BF16 init must exhibit >1e-3 max truncation loss, got {max_legacy_err}"
        );
    }

    #[test]
    fn empirical_shift_mu_and_bf16_round_to_nearest_even() {
        let mu_1mp_50 = empirical_shift_mu(4096, 50);
        let m10 = 8.738_095_24e-5 * 4096.0 + 1.898_333_33;
        let m200 = 0.000_169_27 * 4096.0 + 0.456_666_66;
        let expected = m10 + (m200 - m10) * (50.0 - 10.0) / 190.0;
        assert!((mu_1mp_50 - expected).abs() < 1e-12);

        let mu_high = empirical_shift_mu(8192, 50);
        assert!((mu_high - (0.000_169_27 * 8192.0 + 0.456_666_66)).abs() < 1e-12);

        // 1.0 + 0.5 ULP of bf16 (bit 15 = 1, bit 16 = 0 -> rounds down to even 1.0).
        let tie_even = f32::from_bits(0x3f80_8000);
        assert_eq!(f32_to_bf16_bits(tie_even), 0x3f80);
        // 1.0 + 1.5 ULP of bf16 (bit 15 = 1, bit 16 = 1 -> rounds up to even 0x3f82).
        let tie_odd = f32::from_bits(0x3f81_8000);
        assert_eq!(f32_to_bf16_bits(tie_odd), 0x3f82);
    }

    #[test]
    fn sinusoidal_zero_matches_cos_ones_sin_zeros_across_presets() {
        for cfg in [
            SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
            SinusoidalTimestepConfig::scaled_1000_f64(),
            SinusoidalTimestepConfig::unscaled_f64(),
            SinusoidalTimestepConfig::unscaled_f32(),
            SinusoidalTimestepConfig::scaled_1000_f32_padded(),
        ] {
            let emb = sinusoidal_timestep_embedding_f32(&[0.0_f32], 16, cfg).unwrap();
            assert_eq!(emb.len(), 16);
            assert!(emb[..8].iter().all(|&v| v == 1.0));
            assert!(emb[8..].iter().all(|&v| v == 0.0));
        }

        assert!(
            sinusoidal_timestep_embedding_bf16(
                &[0.5_f32],
                15,
                SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
            )
            .is_err()
        );
        let odd_emb = sinusoidal_timestep_embedding_f32(
            &[0.0_f32],
            5,
            SinusoidalTimestepConfig::scaled_1000_f32_padded(),
        )
        .unwrap();
        assert_eq!(odd_emb, vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(
            sinusoidal_timestep_embedding_f32(
                &[f32::NAN],
                16,
                SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
            )
            .is_err()
        );
    }

    #[test]
    fn shift_stretch_ancestral_euler_and_truncate_match_reference() {
        let mu = linear_seq_shift(256, 256, 4096, 0.5, 1.15);
        assert!((mu - 0.5).abs() < 1e-12);
        let mu_hi = linear_seq_shift(4096, 256, 4096, 0.5, 1.15);
        assert!((mu_hi - 1.15).abs() < 1e-12);

        let mut sigmas = vec![1.0, 0.75, 0.5, 0.25];
        stretch_shift_to_terminal(&mut sigmas, 0.02);
        assert!((sigmas[0] - 1.0).abs() < 1e-12);
        assert!((sigmas[3] - 0.02).abs() < 1e-12);

        let clean = [10.0_f32, 20.0, 30.0, 40.0];
        let mask = [0.0_f32, 1.0, 1.0, 0.0];
        let velocity = [99.0_f32, 1.0, -2.0, -99.0];
        let mut sample = [10.0_f32, 2.0, 3.0, 40.0];
        ancestral_euler_step(&mut sample, &velocity, &clean, &mask, 1.0, 0.5, 0.0, None).unwrap();
        assert_eq!(sample[0], clean[0]);
        assert_eq!(sample[3], clean[3]);
        assert!((sample[1] - 1.5).abs() < 1e-6);
        assert!((sample[2] - 4.0).abs() < 1e-6);
        assert!(
            ancestral_euler_step(&mut sample, &velocity, &clean, &mask, 0.5, 0.25, 1.0, None)
                .is_err()
        );
        let noise = [0.1_f32, 0.5, -0.5, 0.2];
        ancestral_euler_step(
            &mut sample,
            &velocity,
            &clean,
            &mask,
            0.5,
            0.25,
            1.0,
            Some(&noise),
        )
        .unwrap();
        assert_eq!(sample[0], clean[0]);
        assert_eq!(sample[3], clean[3]);
        assert!(sample[1].is_finite() && sample[2].is_finite());

        let sched = [1.0, 0.8, 0.5, 0.25, 0.0];
        assert_eq!(truncate_schedule_for_denoise(&sched, 1.0).unwrap(), sched);
        assert_eq!(
            truncate_schedule_for_denoise(&sched, 0.6).unwrap(),
            vec![0.6, 0.5, 0.25, 0.0]
        );
        assert!(truncate_schedule_for_denoise(&sched, 0.0).is_err());
        assert!(truncate_schedule_for_denoise(&sched, -0.2).is_err());
        assert!(truncate_schedule_for_denoise(&sched, 1.1).is_err());
        assert!(truncate_schedule_for_denoise(&[1.0], 0.5).is_err());
    }

    #[test]
    fn f16_and_bf16_byte_converters_round_trip() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());

        let vals = [0.0_f32, 1.0, -2.5, 0.125];
        let f32_raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bf16 = convert_bytes_to_bf16("F32", &f32_raw).unwrap();
        assert_eq!(bf16, f32_to_bf16_bytes(&vals));
        let back = convert_bytes_to_f32("BF16", &bf16).unwrap();
        assert_eq!(back, bf16_bytes_to_f32(&bf16));
        assert_eq!(back, vals);

        let f16_raw: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        assert_eq!(convert_bytes_to_f32("f16", &f16_raw).unwrap(), vals);
        assert_eq!(convert_bytes_to_bf16("f16", &f16_raw).unwrap(), bf16);
        assert!(convert_bytes_to_bf16("i8", &[]).is_err());
        assert!(convert_bytes_to_f32("f32", &[0, 1, 2]).is_err());
    }
}
