//! Flow-matching / diffusion timestep schedules, Diffusers-style sinusoidal timestep embeddings,
//! sequence-length shift utilities, and strict-FP32 masked ancestral Euler stepping.

use serde::{Deserialize, Serialize};
pub use strassen::scheduler::*;

use crate::{Error, Result};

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
    /// Maximum period (`10_000.0` across all Cozy flagship DiTs & SDXL).
    pub max_period: f64,
    /// When `true`, matches BFL FLUX.2 / FLUX.3 Klein's `bf16(bf16(t) * scale)` input rounding
    /// before trigonometric evaluation.
    pub quantize_input_bf16: bool,
    /// Precision for frequency and `cos`/`sin` evaluation.
    pub trig_precision: TrigPrecision,
    /// When `true`, odd `dim` is accepted with a trailing `0.0` padding channel (Qwen-Image-2).
    /// When `false`, odd `dim` is rejected with `Error::Config`.
    pub allow_odd_dim: bool,
}

impl SinusoidalTimestepConfig {
    /// BFL FLUX.2 / FLUX.3 Klein preset: `bf16(bf16(t) * 1000.0)`, `max_period = 10_000.0`, `f64` trig.
    pub const fn flux_bf16() -> Self {
        Self {
            scale: 1000.0,
            max_period: 10_000.0,
            quantize_input_bf16: true,
            trig_precision: TrigPrecision::F64,
            allow_odd_dim: false,
        }
    }

    /// Scaled `t * 1000.0` in `f64` trig without input BF16 quantization (Krea 2).
    pub const fn scaled_1000_f64() -> Self {
        Self {
            scale: 1000.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F64,
            allow_odd_dim: false,
        }
    }

    /// Unscaled (`scale = 1.0`) `f64` trig preset (LTX-2.5, MOSS-Image, SDXL).
    pub const fn unscaled_f64() -> Self {
        Self {
            scale: 1.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F64,
            allow_odd_dim: false,
        }
    }

    /// Unscaled (`scale = 1.0`) pure `f32` trig preset (MiniMax-H3).
    pub const fn unscaled_f32() -> Self {
        Self {
            scale: 1.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F32,
            allow_odd_dim: false,
        }
    }

    /// Qwen-Image-2 preset: `scale = 1000.0`, `max_period = 10_000.0`, `f32` trig, odd `dim` padded.
    pub const fn qwen_f32() -> Self {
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

/// Linear resolution-dependent shift (`mu = m * seq_len + b` mapping
/// `[base_seq_len, max_seq_len] -> [base_shift, max_shift]`), shared by Qwen-Image-2 and Krea 2.
#[inline]
pub fn linear_seq_shift(
    image_seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
) -> f64 {
    krea2_calculate_shift(image_seq_len, base_seq_len, max_seq_len, base_shift, max_shift)
}

/// Stretch a shifted sigma schedule so its final non-zero sigma lands exactly on `shift_terminal`
/// (Diffusers `FlowMatchEulerDiscreteScheduler.stretch_shift_to_terminal`, Qwen-Image-2).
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
pub enum FlowMatchShift {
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
    pub shift: FlowMatchShift,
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
                .map(|i| if i == n { 0.0 } else { 1.0 - (i as f64) / (n as f64) })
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
            FlowMatchShift::None => FlowMatchShift::None,
            FlowMatchShift::Rational(s) => FlowMatchShift::Rational(s),
            FlowMatchShift::Exponential(mu) => FlowMatchShift::Exponential(mu),
            FlowMatchShift::SeqLinear {
                base_len,
                max_len,
                base,
                max,
                exponential,
            } => {
                let mu = linear_seq_shift(seq_len, base_len, max_len, base, max);
                if exponential {
                    FlowMatchShift::Exponential(mu)
                } else {
                    FlowMatchShift::Rational(mu)
                }
            }
        };

        match resolved {
            FlowMatchShift::None => {}
            FlowMatchShift::Rational(shift) => match self.precision {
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
            FlowMatchShift::Exponential(mu) => {
                for s in &mut sigmas {
                    *s = exponential_time_shift(mu, *s);
                }
            }
            FlowMatchShift::SeqLinear { .. } => unreachable!(),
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

/// Truncate a decreasing rectified-flow timestep/sigma schedule for img2img / `upscale` start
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoidal_zero_matches_cos_ones_sin_zeros_across_presets() {
        for cfg in [
            SinusoidalTimestepConfig::flux_bf16(),
            SinusoidalTimestepConfig::scaled_1000_f64(),
            SinusoidalTimestepConfig::unscaled_f64(),
            SinusoidalTimestepConfig::unscaled_f32(),
            SinusoidalTimestepConfig::qwen_f32(),
        ] {
            let emb = sinusoidal_timestep_embedding_f32(&[0.0_f32], 16, cfg).unwrap();
            assert_eq!(emb.len(), 16);
            assert!(emb[..8].iter().all(|&v| v == 1.0));
            assert!(emb[8..].iter().all(|&v| v == 0.0));
        }

        // Odd dim rejected unless allow_odd_dim is true.
        assert!(
            sinusoidal_timestep_embedding_bf16(&[0.5_f32], 15, SinusoidalTimestepConfig::flux_bf16())
                .is_err()
        );
        let qwen_odd =
            sinusoidal_timestep_embedding_f32(&[0.0_f32], 5, SinusoidalTimestepConfig::qwen_f32())
                .unwrap();
        assert_eq!(qwen_odd, vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(
            sinusoidal_timestep_embedding_f32(&[f32::NAN], 16, SinusoidalTimestepConfig::flux_bf16())
                .is_err()
        );
    }

    #[test]
    fn shift_and_stretch_match_reference() {
        let mu = linear_seq_shift(256, 256, 4096, 0.5, 1.15);
        assert!((mu - 0.5).abs() < 1e-12);
        let mu_hi = linear_seq_shift(4096, 256, 4096, 0.5, 1.15);
        assert!((mu_hi - 1.15).abs() < 1e-12);

        let mut sigmas = vec![1.0, 0.75, 0.5, 0.25];
        stretch_shift_to_terminal(&mut sigmas, 0.02);
        assert!((sigmas[0] - 1.0).abs() < 1e-12);
        assert!((sigmas[3] - 0.02).abs() < 1e-12);
    }

    #[test]
    fn ancestral_euler_step_locks_masked_tokens_and_integrates_editable_tokens() {
        let clean = [10.0_f32, 20.0, 30.0, 40.0];
        let mask = [0.0_f32, 1.0, 1.0, 0.0];
        let velocity = [99.0_f32, 1.0, -2.0, -99.0];
        let mut sample = [10.0_f32, 2.0, 3.0, 40.0];

        // Deterministic (eta = 0.0): x_next = x + (next_sigma - sigma) * v on mask == 1.
        ancestral_euler_step(&mut sample, &velocity, &clean, &mask, 1.0, 0.5, 0.0, None).unwrap();
        assert_eq!(sample[0], clean[0]);
        assert_eq!(sample[3], clean[3]);
        assert!((sample[1] - 1.5).abs() < 1e-6);
        assert!((sample[2] - 4.0).abs() < 1e-6);

        // Stochastic (eta = 1.0) requires noise slice.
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
    }

    #[test]
    fn truncate_schedule_for_denoise_preserves_monotonic_tail_and_validates_bounds() {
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
}
