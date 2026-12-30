//! Schedules, solvers, start noise, guidance and clip lengths.
//!
//! The two models sample differently:
//! - **Flagship** (`SandAI-org/MAGI-2`, `inference/pipeline/pipeline.py`): Euler, 16 steps, no
//!   guidance, the time given to the model is sigma itself, one noise stream each for picture and
//!   sound.
//! - **Preview and its refiner** (`SandAI-org/MAGI-2-preview`, `inference/pipeline/sampler.py`):
//!   second-order UniPC, guidance, sigmas from 0.999, the time given to the model cut to whole
//!   thousandths.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use strassen::author::sampler::{
    Grid, PredictionKind, Sampler, SamplerKind, SigmaSpace, StepInfo, UniPcState, step_unipc_f32,
};
use strassen::toolkit::noise::Noise;

use crate::config::{Magi2Config, Magi2Error, Magi2Variant, Result};

/// Sample rate of EAR_VAE stereo audio (44.1 kHz).
pub const EAR_VAE_SAMPLE_RATE: usize = 44_100;

/// Temporal hop of EAR_VAE (`2 * 4 * 4 * 4 * 8 = 1024` samples per audio latent row).
pub const EAR_VAE_HOP_SAMPLES: usize = 1024;

/// Verbatim shifted sigma transformation from `pipeline.py::_shift`:
/// `shift * t / (1 + (shift - 1) * t)`.
#[inline]
pub fn shift_sigma(t: f32, shift: f32) -> f32 {
    (shift * t) / (1.0 + (shift - 1.0) * t)
}

/// Build the `steps + 1` shifted flow-matching sigma schedule verbatim from `pipeline.py::denoise`:
/// `linspace(1.0, 0.0, steps + 1)` passed through [`shift_sigma`], starting at `1.0` and ending at
/// `0.0`.
pub fn shifted_schedule(steps: usize, shift: f32) -> Result<Vec<f32>> {
    if steps == 0 {
        return Err(Magi2Error::Sampler("steps must be >= 1".into()));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(Magi2Error::Sampler(format!(
            "shift must be positive and finite, got {shift}"
        )));
    }
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let linear_t = if i == steps {
            0.0_f32
        } else {
            1.0_f32 - (i as f32) / (steps as f32)
        };
        sigmas.push(shift_sigma(linear_t, shift));
    }
    Ok(sigmas)
}

/// `FlowUniPCMultistepScheduler.set_timesteps` of the Preview: `linspace(0.999, 0, steps + 1)`
/// without its last value, shifted, then 0. Returns the sigmas (`steps + 1`) and the times given to
/// the model (`steps`), whole thousandths as the original's `int64` timesteps are.
pub fn preview_schedule(steps: usize, shift: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    if steps == 0 || !shift.is_finite() || shift <= 0.0 {
        return Err(Magi2Error::Sampler(format!("invalid schedule: steps={steps} shift={shift}")));
    }
    let (top, shift) = (f64::from(1.0_f32 - 0.001_f32), f64::from(shift));
    let mut sigmas = Vec::with_capacity(steps + 1);
    let mut times = Vec::with_capacity(steps);
    for i in 0..steps {
        let s = top + (i as f64) * (-top / steps as f64);
        let s = shift * s / (1.0 + (shift - 1.0) * s);
        times.push((s * 1000.0).trunc() as f32 / 1000.0);
        sigmas.push(s as f32);
    }
    sigmas.push(0.0);
    Ok((sigmas, times))
}

/// Moves one stream (picture or sound) through its schedule.
pub enum StreamSolver {
    Euler(Vec<f32>),
    UniPc { steps: Vec<StepInfo>, state: UniPcState },
}

impl StreamSolver {
    fn unipc(sigmas: &[f32]) -> Result<Self> {
        let sampler = Sampler::new(
            SamplerKind::UniPc { order: 2, bh2: true },
            Grid::sigmas(sigmas.to_vec(), SigmaSpace::Flow)?,
            PredictionKind::Velocity,
        )?;
        Ok(Self::UniPc { steps: sampler.steps().collect(), state: UniPcState::new(2)? })
    }

    /// Advance `x` by step `i` with the (guided) velocity. Steps go in order from 0.
    pub fn step(&mut self, i: usize, x: &mut [f32], velocity: &[f32]) -> Result<()> {
        match self {
            Self::Euler(sigmas) => euler_step_f32(x, velocity, sigmas[i], sigmas[i + 1]),
            Self::UniPc { steps, state } => {
                Ok(step_unipc_f32(x, velocity, steps[i].clone(), state)?)
            }
        }
    }
}

/// The Flagship's start noise for one stream (`"base_video"`, `"base_audio"`), the same numbers as
/// `pipeline.py::sample_noise`.
pub fn flagship_noise(seed: u64, stream: &str, len: usize) -> Vec<f32> {
    Noise::torch_cpu(stream_seed(seed, stream)).randn_f32(len)
}

/// The Preview's start noise, picture then sound from one generator. The original draws them on
/// the GPU, so its numbers differ; pass its noise in a file to repeat one of its films.
pub fn preview_noise(seed: u64, video_len: usize, audio_len: usize) -> (Vec<f32>, Vec<f32>) {
    let mut n = Noise::torch_cpu(seed);
    (n.randn_f32(video_len), n.randn_f32(audio_len))
}

/// Copies of the last decoded video frame appended when saving a clip verbatim from
/// `pipeline.py::tail_frames`: `1` at `25.0` fps, `0` at `12.5` fps.
#[inline]
pub fn tail_frames(fps: f64) -> usize {
    if (fps - 25.0).abs() < 1e-9 { 1 } else { 0 }
}

/// Compute `(video_latents, audio_latents)` for a clip of `seconds` at `fps` and video VAE
/// temporal stride `stride`, verbatim from `pipeline.py::latent_lengths`.
///
/// - 5s @ 12.5 fps, stride 4: `17` video latents (`1 + 4*16 = 65` decoded frames), `224` audio latents.
/// - 10s @ 12.5 fps, stride 4: `32` video latents (`1 + 4*31 = 125` decoded frames), `431` audio latents.
/// - 10s @ 25.0 fps, stride 4: `63` video latents (`1 + 4*62 = 249` decoded + `1` tail = `250`), `431` audio latents.
pub fn latent_lengths(seconds: f64, fps: f64, stride: usize) -> Result<(usize, usize)> {
    if !seconds.is_finite() || seconds <= 0.0 || !fps.is_finite() || fps <= 0.0 || stride == 0 {
        return Err(Magi2Error::Sampler(format!(
            "invalid clip duration/fps/stride: seconds={seconds}, fps={fps}, stride={stride}"
        )));
    }
    let raw_frames = seconds * fps;
    let rounded = raw_frames.round();
    let snapped = if (raw_frames - rounded).abs() <= 1e-6 {
        rounded
    } else {
        raw_frames
    };
    let tail = tail_frames(fps) as f64;
    let video = ((((snapped - 1.0 - tail) / (stride as f64)).ceil() as isize) + 1).max(1) as usize;
    let clip_seconds = (1 + stride * (video - 1) + tail_frames(fps)) as f64 / fps;
    let audio =
        ((clip_seconds * (EAR_VAE_SAMPLE_RATE as f64) / (EAR_VAE_HOP_SAMPLES as f64)).ceil()
            as usize)
            .max(1);
    Ok((video, audio))
}

/// The only length the Preview was trained for and supports.
pub const PREVIEW_SECONDS: f64 = 10.0;

/// Compute `(video_latents, audio_latents)` for `Preview114B` verbatim from
/// `SandAI-org/MAGI-2-preview/inference/pipeline/inference_engine.py::_resolve_lengths`:
/// - `video_frame_length = round(seconds * fps * 2)` (at `fps = 12.5`: `seconds * 25.0`)
/// - `video_latent_length = (video_frame_length - 1) / temporal_stride + 1` (`vae_stride[0] = 8`)
/// - `audio_latent_length = round(seconds * audio_latent_fps)` (`25.0` latents/s for Stable Audio Open)
pub fn preview_latent_lengths(
    seconds: f64,
    fps: f64,
    temporal_stride: usize,
    audio_latent_fps: f64,
) -> Result<(usize, usize)> {
    if !seconds.is_finite()
        || seconds <= 0.0
        || !fps.is_finite()
        || fps <= 0.0
        || temporal_stride == 0
        || !audio_latent_fps.is_finite()
        || audio_latent_fps <= 0.0
    {
        return Err(Magi2Error::Sampler(format!(
            "invalid preview clip geometry: seconds={seconds}, fps={fps}, stride={temporal_stride}, audio_latent_fps={audio_latent_fps}"
        )));
    }
    if seconds != PREVIEW_SECONDS {
        return Err(Magi2Error::Sampler(format!(
            "MAGI-2 Preview makes clips of {PREVIEW_SECONDS} seconds only, not {seconds}"
        )));
    }
    let video_frame_length = (seconds * fps * 2.0).round().max(1.0) as usize;
    let video_latents = (video_frame_length.saturating_sub(1)) / temporal_stride + 1;
    let audio_latents = (seconds * audio_latent_fps).round().max(1.0) as usize;
    Ok((video_latents, audio_latents))
}

/// Compute the Zero-SNR DDPM sigma at `noise_value` (`0..1000`, default `220`) verbatim from
/// `SandAI-org/MAGI-2-preview/inference/pipeline/inference_engine.py::ZeroSNRDDPMDiscretization`:
/// `linear_start = 0.00085`, `linear_end = 0.0120`, `num_timesteps = 1000`, `flip = true`.
pub fn zero_snr_ddpm_sigma(noise_value: usize) -> Result<f32> {
    const NUM_TIMESTEPS: usize = 1000;
    const LINEAR_START: f64 = 0.00085;
    const LINEAR_END: f64 = 0.0120;
    if noise_value >= NUM_TIMESTEPS {
        return Err(Magi2Error::Sampler(format!(
            "zero_snr_ddpm_sigma noise_value ({noise_value}) must be < {NUM_TIMESTEPS}"
        )));
    }
    let s0 = LINEAR_START.sqrt();
    let s1 = LINEAR_END.sqrt();
    let mut alphas_cumprod = Vec::with_capacity(NUM_TIMESTEPS);
    let mut prod = 1.0_f64;
    for i in 0..NUM_TIMESTEPS {
        let frac = (i as f64) / ((NUM_TIMESTEPS - 1) as f64);
        let beta = (s0 + (s1 - s0) * frac).powi(2);
        prod *= 1.0 - beta;
        alphas_cumprod.push(prod);
    }
    let mut sqrt_ac: Vec<f32> = alphas_cumprod.into_iter().map(|v| (v as f32).sqrt()).collect();
    let sqrt_0 = sqrt_ac[0];
    let sqrt_t = sqrt_ac[NUM_TIMESTEPS - 1];
    let rescale = sqrt_0 / (sqrt_0 - sqrt_t);
    for v in &mut sqrt_ac {
        *v = (*v - sqrt_t) * rescale;
    }
    // `get_sigmas` flips `alphas_cumprod_sqrt`, and `__call__(..., flip=True)` flips it back,
    // leaving index `noise_value` directly indexing the descending `sqrt_ac` table.
    Ok(sqrt_ac[noise_value])
}

/// Apply Refiner stage-2 noise injection verbatim from
/// `inference_engine.py::evaluate_magi2_refiner_with_latent`:
/// `latent = latent * sigma + noise * sqrt(1 - sigma^2)`.
pub fn apply_refiner_noise_f32(latent: &mut [f32], noise: &[f32], sigma: f32) -> Result<()> {
    if latent.len() != noise.len() {
        return Err(Magi2Error::Shape(format!(
            "apply_refiner_noise_f32 latent len {} != noise len {}",
            latent.len(),
            noise.len()
        )));
    }
    if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
        return Err(Magi2Error::Sampler(format!(
            "apply_refiner_noise_f32 sigma ({sigma}) must be in [0, 1]"
        )));
    }
    let noise_scale = (1.0_f32 - sigma * sigma).max(0.0).sqrt();
    for (z, &eps) in latent.iter_mut().zip(noise.iter()) {
        *z = *z * sigma + eps * noise_scale;
    }
    Ok(())
}

/// Deterministic 63-bit stream seed matching `pipeline.py::sample_noise` and `comfy/sampler.py::_noise`:
/// `int.from_bytes(sha256(f"{seed}:{stream}")[:8], "little") & ((1 << 63) - 1)`.
pub fn stream_seed(seed: u64, stream: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(format!("{seed}:{stream}").as_bytes());
    let digest = hasher.finalize();
    let raw = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    raw & ((1u64 << 63) - 1)
}

/// Sampling schedule of picture and sound: Flagship (Euler, 16 steps, no guidance), Preview
/// (UniPC, 100 steps, guidance) and its refiner (UniPC, 5 steps, guidance).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualStreamSchedule {
    pub variant: Magi2Variant,
    pub steps: usize,
    pub video_shift: f32,
    pub audio_shift: f32,
    pub video_sigmas: Vec<f32>,
    pub audio_sigmas: Vec<f32>,
    /// Time given to the model at each step, `0..1`.
    pub video_times: Vec<f32>,
    pub audio_times: Vec<f32>,
    pub use_cfg: bool,
    pub video_cfg: f32,
    pub audio_cfg: f32,
    pub cfg_rescale: f32,
    /// Multi-seed batch seeds amortized in a single weight pass (`B = 1..=4` for disk-bound
    /// Flagship 482B runs; `[seed]` for single-clip runs).
    pub batch_seeds: Vec<u64>,
}

impl DualStreamSchedule {
    /// Build a schedule from [`Magi2Config`] and one or more clip seeds (`B = 1..=4` for Flagship).
    pub fn from_config(cfg: &Magi2Config, batch_seeds: Vec<u64>) -> Result<Self> {
        if batch_seeds.is_empty() {
            return Err(Magi2Error::Sampler(
                "batch_seeds must contain at least one seed".into(),
            ));
        }
        if cfg.variant == Magi2Variant::Flagship482B && batch_seeds.len() > 4 {
            return Err(Magi2Error::Sampler(format!(
                "Flagship482B multi-seed batching supports B = 1..=4, got {}",
                batch_seeds.len()
            )));
        }
        let steps = cfg.eval.num_inference_steps;
        let stream = |shift| -> Result<(Vec<f32>, Vec<f32>)> {
            if cfg.variant == Magi2Variant::Flagship482B {
                let sigmas = shifted_schedule(steps, shift)?;
                let times = sigmas[..steps].to_vec();
                Ok((sigmas, times))
            } else {
                preview_schedule(steps, shift)
            }
        };
        let (video_sigmas, video_times) = stream(cfg.eval.shift)?;
        let (audio_sigmas, audio_times) = stream(cfg.eval.audio_shift)?;
        Ok(Self {
            variant: cfg.variant,
            steps,
            video_shift: cfg.eval.shift,
            audio_shift: cfg.eval.audio_shift,
            video_sigmas,
            audio_sigmas,
            video_times,
            audio_times,
            use_cfg: cfg.eval.use_cfg,
            video_cfg: cfg.eval.video_txt_guidance_scale,
            audio_cfg: cfg.eval.audio_txt_guidance_scale,
            cfg_rescale: 0.0,
            batch_seeds,
        })
    }

    /// Canonical Flagship 482B schedule: 16 steps, `shift = 7.0` video, `audio_shift = 3.0`,
    /// no CFG (`1 NFE/step`), with optional `B = 1..=4` multi-seed batching.
    pub fn flagship_482b(batch_seeds: Vec<u64>) -> Result<Self> {
        Self::from_config(&Magi2Config::flagship_482b(), batch_seeds)
    }

    /// Canonical Preview 114B schedule: 100 steps, `shift = 7.0`, CFG-merged single weight pass
    /// (`v_cfg = 5.0`, `a_cfg = 7.0`).
    pub fn preview_114b(seed: u64) -> Result<Self> {
        Self::from_config(&Magi2Config::preview_114b(), vec![seed])
    }

    /// Canonical Refiner 7B schedule: 5 steps, `shift = 5.0`, `noise_value = 220`,
    /// CFG (`v_cfg = 2.0`, `a_cfg = 5.0`).
    pub fn refiner_7b(seed: u64) -> Result<Self> {
        Self::from_config(&Magi2Config::refiner_7b(), vec![seed])
    }

    /// Effective number of network branches evaluated per single weight sweep:
    /// - Flagship (no CFG): `batch_seeds.len()` (`1..=4` independent clips in one weight pass!).
    /// - Preview / Refiner (CFG): `2 * batch_seeds.len()` (cond + uncond merged in one weight pass!).
    #[inline]
    pub fn merged_batch_branches(&self) -> usize {
        let base = self.batch_seeds.len();
        if self.use_cfg { base * 2 } else { base }
    }

    /// Number of sequential full weight sweeps required without step caching (`steps`, since CFG
    /// branches merge into a single weight pass!).
    #[inline]
    pub fn weight_sweeps(&self) -> usize {
        self.steps
    }

    /// Fresh solvers for picture and sound.
    pub fn solvers(&self) -> Result<(StreamSolver, StreamSolver)> {
        let make = |sigmas: &[f32]| {
            if self.variant == Magi2Variant::Flagship482B {
                Ok(StreamSolver::Euler(sigmas.to_vec()))
            } else {
                StreamSolver::unipc(sigmas)
            }
        };
        Ok((make(&self.video_sigmas)?, make(&self.audio_sigmas)?))
    }
}

/// Apply one flow-matching Euler step verbatim from `pipeline.py::denoise`:
/// `x_next = x - velocity * (t - t_next)`.
pub fn euler_step_f32(x: &mut [f32], velocity: &[f32], t: f32, t_next: f32) -> Result<()> {
    if x.len() != velocity.len() {
        return Err(Magi2Error::Shape(format!(
            "euler_step_f32 x len {} != velocity len {}",
            x.len(),
            velocity.len()
        )));
    }
    let dt = t - t_next;
    for (xi, &vi) in x.iter_mut().zip(velocity.iter()) {
        *xi -= vi * dt;
    }
    Ok(())
}

/// Clamp the opening video frame `[C, 1, H, W]` of a `[C, T, H, W]` latent tensor to clean
/// `first_frame` for I2V conditioning (`pipeline.py::denoise::hold`).
pub fn hold_first_frame_i2v(
    video: &mut [f32],
    first_frame: &[f32],
    channels: usize,
    frames: usize,
    hw: usize,
) -> Result<()> {
    if video.len() != channels * frames * hw {
        return Err(Magi2Error::Shape(format!(
            "video len {} != {channels}*{frames}*{hw}",
            video.len()
        )));
    }
    if first_frame.len() != channels * hw {
        return Err(Magi2Error::Shape(format!(
            "first_frame len {} != {channels}*{hw}",
            first_frame.len()
        )));
    }
    if frames == 0 {
        return Ok(());
    }
    for c in 0..channels {
        let v_off = c * frames * hw;
        let f_off = c * hw;
        video[v_off..v_off + hw].copy_from_slice(&first_frame[f_off..f_off + hw]);
    }
    Ok(())
}

/// Merge conditional and unconditional velocities from a single CFG-batched weight pass verbatim
/// from `magi2_preview/sampler.py::cfg_velocity`:
/// `cfg = uncond + guidance_scale * (cond - uncond)`, followed by optional variance rescale
/// (`cfg_rescale > 0.0`).
pub fn cfg_merge_velocity_f32(
    cond: &[f32],
    uncond: &[f32],
    guidance_scale: f32,
    cfg_rescale: f32,
) -> Result<Vec<f32>> {
    if cond.len() != uncond.len() {
        return Err(Magi2Error::Shape(format!(
            "cfg_merge_velocity_f32 cond len {} != uncond len {}",
            cond.len(),
            uncond.len()
        )));
    }
    let mut cfg: Vec<f32> = cond
        .iter()
        .zip(uncond.iter())
        .map(|(&c, &u)| u + guidance_scale * (c - u))
        .collect();

    if cfg_rescale > 0.0 && !cfg.is_empty() {
        let std_of = |slice: &[f32]| -> f32 {
            let n = slice.len() as f64;
            let mean = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let var = slice
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            var.sqrt() as f32
        };
        let pos_std = std_of(cond);
        let cfg_std = std_of(&cfg).max(1e-6);
        let factor = cfg_rescale * (pos_std / cfg_std) + (1.0 - cfg_rescale);
        for v in &mut cfg {
            *v *= factor;
        }
    }
    Ok(cfg)
}

/// Configuration for the Layer-1 residual-delta `MagCache` step-caching controller.
///
/// **Disabled by default (`enabled = false`)** until blind real-GPU audio+video lip-sync A/B
/// qualifies thresholds per Cozy Rule #13!
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MagCacheConfig {
    /// Master enable gate (default: `false`).
    pub enabled: bool,
    /// Leading steps forced to evaluate all MoE layers (never skipped).
    pub warmup_steps: usize,
    /// Trailing steps forced to evaluate all MoE layers (never skipped).
    pub cooldown_steps: usize,
    /// Accumulated relative Layer-1 residual delta budget before forcing a full MoE sweep.
    pub accum_threshold: f32,
    /// Hard cap on consecutive skipped MoE sweeps.
    pub max_consecutive_skips: usize,
}

impl Default for MagCacheConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl MagCacheConfig {
    /// Safe default: completely disabled (100% exact full steps).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            warmup_steps: 2,
            cooldown_steps: 2,
            accum_threshold: 0.0,
            max_consecutive_skips: 0,
        }
    }

    /// Conservative candidate profile for 16-step Flagship (requires blind GPU A/B signoff).
    pub const fn conservative_flagship() -> Self {
        Self {
            enabled: true,
            warmup_steps: 3,
            cooldown_steps: 2,
            accum_threshold: 0.12,
            max_consecutive_skips: 2,
        }
    }

    /// Conservative candidate profile for 100-step Preview (requires blind GPU A/B signoff).
    pub const fn conservative_preview() -> Self {
        Self {
            enabled: true,
            warmup_steps: 6,
            cooldown_steps: 6,
            accum_threshold: 0.15,
            max_consecutive_skips: 3,
        }
    }
}

/// Decision returned by [`MagCacheController::decide_after_layer1`] after running dense layers 0-1
/// (`<0.5%` of total weights) before touching MoE layers `2..37` (`96.2%` of total disk I/O).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MagCacheDecision {
    /// Run full MoE layers `2..37` and refresh the cached residual velocity delta.
    RunFull { rel_l1_delta: f32 },
    /// Skip MoE layers `2..37` and reuse the cached residual velocity delta.
    SkipMoe {
        rel_l1_delta: f32,
        accum_error: f32,
        consecutive_skips: usize,
    },
}

/// Stateful Layer-1 residual-delta step-caching controller.
#[derive(Debug, Clone)]
pub struct MagCacheController {
    cfg: MagCacheConfig,
    total_steps: usize,
    prev_layer1_residual: Option<Vec<f32>>,
    cached_moe_delta: Option<Vec<f32>>,
    accum_error: f32,
    consecutive_skips: usize,
    total_skips: usize,
}

impl MagCacheController {
    pub fn new(cfg: MagCacheConfig, total_steps: usize) -> Self {
        Self {
            cfg,
            total_steps,
            prev_layer1_residual: None,
            cached_moe_delta: None,
            accum_error: 0.0,
            consecutive_skips: 0,
            total_skips: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    #[inline]
    pub fn total_skips(&self) -> usize {
        self.total_skips
    }

    #[inline]
    pub fn consecutive_skips(&self) -> usize {
        self.consecutive_skips
    }

    #[inline]
    pub fn cached_delta(&self) -> Option<&[f32]> {
        self.cached_moe_delta.as_deref()
    }

    /// Evaluate the relative L1 change in Layer-1's output residual vs the previous step and decide
    /// whether MoE layers `2..37` can be skipped.
    pub fn decide_after_layer1(
        &mut self,
        step_idx: usize,
        layer1_residual: &[f32],
    ) -> Result<MagCacheDecision> {
        let rel_delta = match &self.prev_layer1_residual {
            Some(prev) => {
                if prev.len() != layer1_residual.len() {
                    return Err(Magi2Error::Shape(format!(
                        "MagCache layer1 residual len {} != prev {}",
                        layer1_residual.len(),
                        prev.len()
                    )));
                }
                let diff_l1: f64 = prev
                    .iter()
                    .zip(layer1_residual.iter())
                    .map(|(&a, &b)| f64::from((a - b).abs()))
                    .sum();
                let norm_l1: f64 = prev.iter().map(|&a| f64::from(a.abs())).sum();
                if norm_l1 <= 1e-12 {
                    f32::INFINITY
                } else {
                    (diff_l1 / norm_l1) as f32
                }
            }
            None => f32::INFINITY,
        };
        self.prev_layer1_residual = Some(layer1_residual.to_vec());

        let in_protected_window = step_idx < self.cfg.warmup_steps
            || step_idx + self.cfg.cooldown_steps >= self.total_steps;

        if !self.cfg.enabled
            || in_protected_window
            || self.cached_moe_delta.is_none()
            || !rel_delta.is_finite()
            || self.consecutive_skips >= self.cfg.max_consecutive_skips
        {
            self.accum_error = 0.0;
            self.consecutive_skips = 0;
            return Ok(MagCacheDecision::RunFull {
                rel_l1_delta: rel_delta,
            });
        }

        let next_accum = self.accum_error + rel_delta;
        if next_accum < self.cfg.accum_threshold {
            self.accum_error = next_accum;
            self.consecutive_skips += 1;
            self.total_skips += 1;
            Ok(MagCacheDecision::SkipMoe {
                rel_l1_delta: rel_delta,
                accum_error: self.accum_error,
                consecutive_skips: self.consecutive_skips,
            })
        } else {
            self.accum_error = 0.0;
            self.consecutive_skips = 0;
            Ok(MagCacheDecision::RunFull {
                rel_l1_delta: rel_delta,
            })
        }
    }

    /// Record the residual delta produced by a full MoE sweep (`h_after_moe - h_after_layer1`).
    pub fn update_cached_delta(&mut self, moe_residual_delta: Vec<f32>) {
        self.cached_moe_delta = Some(moe_residual_delta);
        self.accum_error = 0.0;
        self.consecutive_skips = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_sigma_schedules_match_upstream_formula() {
        let sched = DualStreamSchedule::flagship_482b(vec![42, 43, 44, 45]).unwrap();
        assert_eq!(sched.steps, 16);
        assert!(!sched.use_cfg);
        assert_eq!(sched.merged_batch_branches(), 4);
        assert_eq!(sched.weight_sweeps(), 16);
        assert_eq!(sched.video_sigmas.len(), 17);
        assert_eq!(sched.audio_sigmas.len(), 17);
        assert_eq!(sched.video_sigmas[0], 1.0);
        assert_eq!(sched.video_sigmas[16], 0.0);
        assert_eq!(sched.audio_sigmas[0], 1.0);
        assert_eq!(sched.audio_sigmas[16], 0.0);

        // Midpoint i=8 -> linear t=0.5:
        // video shift=7.0 -> 3.5 / 4.0 = 0.875
        // audio shift=3.0 -> 1.5 / 2.0 = 0.75
        assert!((sched.video_sigmas[8] - 0.875).abs() < 1e-6);
        assert!((sched.audio_sigmas[8] - 0.75).abs() < 1e-6);
        for w in sched.video_sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }
        for w in sched.audio_sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }

        let preview = DualStreamSchedule::preview_114b(42).unwrap();
        assert_eq!(preview.steps, 100);
        assert!(preview.use_cfg);
        assert_eq!(preview.video_cfg, 5.0);
        assert_eq!(preview.audio_cfg, 7.0);
        assert_eq!(preview.merged_batch_branches(), 2);

        let refiner = DualStreamSchedule::refiner_7b(42).unwrap();
        assert_eq!(refiner.steps, 5);
        assert!(refiner.use_cfg);
        assert_eq!(refiner.video_cfg, 2.0);
        assert_eq!(refiner.audio_cfg, 5.0);
        assert_eq!(refiner.video_sigmas[5], 0.0);
    }

    /// Numbers from the original's `FlowUniPCMultistepScheduler` on the same made-up velocity.
    #[test]
    fn the_preview_solver_goes_where_the_originals_does() {
        for (schedule, sigmas, times, end) in [
            (
                DualStreamSchedule::preview_114b(0).unwrap(),
                [0.999857, 0.9984151, 0.8747811, 0.0659754],
                [0.999, 0.998, 0.874, 0.065],
                [-0.062_101_87, -0.757_102_7, 3.544_757_4],
            ),
            (
                DualStreamSchedule::refiner_7b(0).unwrap(),
                [0.9997998, 0.952154, 0.8820933, 0.5552468],
                [0.999, 0.952, 0.882, 0.555],
                [-0.281_249_6, -0.857_623_2, 3.789_597],
            ),
        ] {
            let n = schedule.steps;
            for (i, at) in [0, 1, n / 2, n - 1].into_iter().enumerate() {
                assert!((schedule.video_sigmas[at] - sigmas[i]).abs() < 1e-6);
                assert!((schedule.video_times[at] - times[i]).abs() < 1e-6);
            }
            let (mut solver, _) = schedule.solvers().unwrap();
            let mut x = vec![0.5_f32, -1.25, 2.0];
            for i in 0..n {
                let k = schedule.video_times[i];
                let v = [(3.0 * x[0]).sin() + k, x[1] * (1.0 - k), x[2].cos() - 2.0 * k * k];
                solver.step(i, &mut x, &v).unwrap();
            }
            for (got, want) in x.iter().zip(end) {
                assert!((got - want).abs() < 2e-4, "{n} steps: {x:?} against {end:?}");
            }
        }
    }

    #[test]
    fn euler_step_i2v_hold_cfg_merge_and_clip_lengths() {
        // Exact Euler update + I2V first-frame clamp.
        let mut v = vec![1.0_f32, 2.0, 3.0, 4.0]; // C=1, T=2, HW=2
        let vel = vec![0.5_f32, -1.0, 2.0, 4.0];
        let clean_first = vec![9.0_f32, 8.0];
        euler_step_f32(&mut v, &vel, 0.875, 0.625).unwrap();
        assert_eq!(v, vec![0.875, 2.25, 2.5, 3.0]);
        hold_first_frame_i2v(&mut v, &clean_first, 1, 2, 2).unwrap();
        assert_eq!(v, vec![9.0, 8.0, 2.5, 3.0]);

        // CFG merge algebra
        let cond = vec![2.0_f32, -1.0, 4.0, 0.5];
        let uncond = vec![1.0_f32, 1.0, 2.0, 0.5];
        assert_eq!(cfg_merge_velocity_f32(&cond, &uncond, 1.0, 0.0).unwrap(), cond);
        assert_eq!(cfg_merge_velocity_f32(&cond, &uncond, 0.0, 0.0).unwrap(), uncond);
        assert_eq!(
            cfg_merge_velocity_f32(&cond, &uncond, 5.0, 0.0).unwrap(),
            vec![6.0, -9.0, 12.0, 0.5]
        );
        // Rescale=1.0 matches conditional std exactly.
        let rescaled = cfg_merge_velocity_f32(&cond, &uncond, 5.0, 1.0).unwrap();
        let std_of = |s: &[f32]| -> f32 {
            let m = s.iter().sum::<f32>() / s.len() as f32;
            (s.iter().map(|x| (x - m).powi(2)).sum::<f32>() / s.len() as f32).sqrt()
        };
        assert!((std_of(&rescaled) - std_of(&cond)).abs() < 1e-5);

        // Upstream clip latent lengths:
        // 5s @ 12.5 fps -> 17 latents (65 frames), 224 audio latents
        assert_eq!(latent_lengths(5.0, 12.5, 4).unwrap(), (17, 224));
        // 10s @ 12.5 fps -> 32 latents (125 frames), 431 audio latents
        assert_eq!(latent_lengths(10.0, 12.5, 4).unwrap(), (32, 431));
        // 10s @ 25.0 fps -> 63 latents (249 + 1 tail = 250 frames), 431 audio latents
        assert_eq!(latent_lengths(10.0, 25.0, 4).unwrap(), (63, 431));

        // Deterministic 63-bit stream seed
        let s_v = stream_seed(42, "base_video");
        let s_a = stream_seed(42, "base_audio");
        assert_ne!(s_v, s_a);
        assert_eq!(s_v >> 63, 0);
        assert_eq!(s_a >> 63, 0);

        // Preview 114B clip lengths verbatim from inference_engine.py::_resolve_lengths:
        // 10s @ 12.5 fps, stride 8, audio_latent_fps 25.0 -> 32 video latents, 250 audio latents.
        assert_eq!(preview_latent_lengths(10.0, 12.5, 8, 25.0).unwrap(), (32, 250));
        assert!(preview_latent_lengths(5.0, 12.5, 8, 25.0).is_err());

        // ZeroSNR DDPM Refiner noise sigma at index 220 is strictly inside (0, 1) and monotone.
        let s0 = zero_snr_ddpm_sigma(0).unwrap();
        let s220 = zero_snr_ddpm_sigma(220).unwrap();
        let s999 = zero_snr_ddpm_sigma(999).unwrap();
        assert!(s0 > s220 && s220 > s999);
        assert!((s999 - 0.0).abs() < 1e-6);
        let mut lat = vec![1.0_f32, -2.0];
        apply_refiner_noise_f32(&mut lat, &[0.5, 0.5], 0.6).unwrap();
        assert!((lat[0] - (0.6 + 0.4)).abs() < 1e-6);
        assert!((lat[1] - (-1.2 + 0.4)).abs() < 1e-6);
    }

    #[test]
    fn magcache_is_disabled_by_default_and_enforces_skip_invariants() {
        // Default disabled controller never skips even on identical residuals.
        let mut off = MagCacheController::new(MagCacheConfig::default(), 16);
        assert!(!off.is_enabled());
        off.update_cached_delta(vec![0.1; 4]);
        for step in 0..16 {
            assert!(matches!(
                off.decide_after_layer1(step, &[1.0; 4]).unwrap(),
                MagCacheDecision::RunFull { .. }
            ));
        }
        assert_eq!(off.total_skips(), 0);

        // Enabled controller protects warmup (0..3) and cooldown (14..16), caps consecutive skips at 2,
        // and resets accumulated error whenever a full step runs.
        let mut on = MagCacheController::new(MagCacheConfig::conservative_flagship(), 16);
        for step in 0..3 {
            assert!(matches!(
                on.decide_after_layer1(step, &[1.0; 4]).unwrap(),
                MagCacheDecision::RunFull { .. }
            ));
            on.update_cached_delta(vec![0.25; 4]);
        }
        // Step 3: small 4% delta -> SkipMoe (accum=0.04, consec=1)
        assert!(matches!(
            on.decide_after_layer1(3, &[1.04; 4]).unwrap(),
            MagCacheDecision::SkipMoe { consecutive_skips: 1, .. }
        ));
        // Step 4: small ~3.8% delta -> SkipMoe (accum~0.078 < 0.12, consec=2)
        assert!(matches!(
            on.decide_after_layer1(4, &[1.08; 4]).unwrap(),
            MagCacheDecision::SkipMoe { consecutive_skips: 2, .. }
        ));
        // Step 5: even with 0% delta, max_consecutive_skips=2 forces RunFull!
        assert!(matches!(
            on.decide_after_layer1(5, &[1.08; 4]).unwrap(),
            MagCacheDecision::RunFull { .. }
        ));
        on.update_cached_delta(vec![0.2; 4]);
        // Cooldown steps 14 and 15 must NEVER skip.
        assert!(matches!(
            on.decide_after_layer1(14, &[1.08; 4]).unwrap(),
            MagCacheDecision::RunFull { .. }
        ));
        assert!(matches!(
            on.decide_after_layer1(15, &[1.08; 4]).unwrap(),
            MagCacheDecision::RunFull { .. }
        ));
        assert_eq!(on.total_skips(), 2);
    }
}
