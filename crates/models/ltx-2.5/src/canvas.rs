//! LTX-2.5 `canvas()` ancestral Euler scheduler (`eta = 1.0` Stage 1 / `eta = 0.0` Stage 2),
//! [`TemporalRegionMask`] (I2V / keyframe / pickup / retake), 2-stage orchestration
//! (`Ltx25TextConnectors` -> Stage 1 low-res AV -> `LTX2LatentUpsamplerModel` 2× -> Stage 2
//! high-res refine -> `AutoencoderKLLTX2Video` + `AutoencoderKLLTX2Audio` + `LTX2VocoderWithBWE`),
//! and unequal-Q/KV Ulysses sequence-parallel cross-attention (`xs-238`).
//!
//! Strictly `#![forbid(unsafe_code)]`, built cleanly on `strassen::v1::*` / public `strassen`
//! APIs with exact FP32 scheduler state updates and deterministic counter-based seeded Gaussian
//! sampling matching `packages/ltx-2.5/ltx_2_5/model.py` and `parallel.py`.

use std::f64::consts::TAU;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::dist::{
    UlyssesPlan, all_to_all_heads_to_seq, all_to_all_seq_to_heads, gather_sequence, shard_sequence,
};
use strassen::engine::ProcessGroup;
use strassen::model::RunCallbacks;
use strassen::nn::{AttnSpec, Attention, UlyssesMode};
use strassen::v1::tensor::{DType, Tensor};

use crate::audio_vae::AutoencoderKLLTX2Audio;
use crate::connectors::Ltx25TextConnectors;
use crate::edits::{EditPiece, LTX25_CANVAS_MAX_FRAMES};
use crate::runner::Ltx25Pipeline;
use crate::upsampler::LTX2LatentUpsamplerModel;
use crate::video_vae::AutoencoderKLLTX2Video;
use crate::vocoder::LTX2VocoderWithBWE;
use crate::{
    LTX25_ANCESTRAL_SEED_OFFSET, LTX25_REFINE_SIGMAS, LTX25_VAE_SPATIAL_STRIDE,
    LTX25_VAE_TEMPORAL_STRIDE, Ltx25Config, Ltx25Error, Ltx25LatentGrid, Ltx25ScheduleKind,
    PerFrameModulationPlan, Result, build_ltx25_schedule, retake_audio_mask,
    retake_video_frame_mask,
};

/// Two-stage spatial alignment grid (`2 * 32 = 64` px so Stage 1 half-res is 32px-aligned).
pub const LTX25_TWO_STAGE_SPATIAL_ALIGN: u32 = LTX25_VAE_SPATIAL_STRIDE * 2;
/// Minimum clip duration in seconds for standard LTX-2.5 generation.
pub const LTX25_MIN_DURATION_SECS: f64 = 1.0;
/// Maximum clip duration in seconds for one LTX-2.5 canvas (`481` frames at 24 fps).
pub const LTX25_MAX_DURATION_SECS: f64 = 20.0;
/// Stream index for video noise draws in [`Ltx25NoiseDraw`].
pub const LTX25_VIDEO_NOISE_STREAM: u64 = 0;
/// Stream index for audio noise draws in [`Ltx25NoiseDraw`].
pub const LTX25_AUDIO_NOISE_STREAM: u64 = 1;

// ============================================================================
// Deterministic Seeded Counter Gaussian RNG & Ancestral Euler Scheduler
// ============================================================================

/// Counter-based draw coordinate `(seed, step, stream)` matching `packages/ltx-2.5/ltx_2_5/model.py`
/// (`rng.counter_noise(shape, seed + ANCESTRAL_SEED, step, stream=0|1)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Ltx25NoiseDraw {
    pub seed: u64,
    pub step: u64,
    pub stream: u64,
}

impl Ltx25NoiseDraw {
    #[inline]
    pub const fn new(seed: u64, step: u64, stream: u64) -> Self {
        Self { seed, step, stream }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_counter(draw: Ltx25NoiseDraw, idx: u64) -> u64 {
    let h0 = splitmix64(draw.seed ^ 0xA076_1D64_78BD_642F);
    let h1 = splitmix64(h0 ^ draw.step.wrapping_mul(0xE703_7ED1_A0B4_28DB));
    let h2 = splitmix64(h1 ^ draw.stream.wrapping_mul(0x8EBC_6AF0_9C88_C6E3));
    splitmix64(h2 ^ idx.wrapping_mul(0x5899_65CC_7537_4CC3))
}

#[inline]
fn u64_to_open_unit_f64(bits: u64) -> f64 {
    // 53-bit uniform mantissa in (0, 1): ((bits >> 11) + 0.5) / 2^53.
    const INV_2_53: f64 = 1.0 / ((1_u64 << 53) as f64);
    (((bits >> 11) as f64) + 0.5) * INV_2_53
}

/// Draw `len` deterministic standard-normal (`N(0, 1)`) FP32 values keyed by [`Ltx25NoiseDraw`].
///
/// Uses stateless SplitMix64 + Box-Muller transform so:
/// - Identical `(seed, step, stream)` produces bit-identical output across runs and platforms.
/// - Distinct steps or streams (`0` video vs `1` audio) produce uncorrelated Gaussian draws.
/// - Zero `NaN` or `±Inf` outputs (uniform radius input strictly bounded away from `0.0`).
pub fn counter_gaussian_f32(len: usize, draw: Ltx25NoiseDraw) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let pairs = len.div_ceil(2);
    for pair in 0..pairs {
        let base = (pair as u64) * 2;
        let u1 = u64_to_open_unit_f64(hash_counter(draw, base));
        let u2 = u64_to_open_unit_f64(hash_counter(draw, base + 1));
        let r = (-2.0_f64 * u1.ln()).sqrt();
        let theta = TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Apply Gaussian noise at level `scale ∈ [0, 1]` to `clean` wherever `mask > 0`, leaving locked
/// tokens (`mask == 0`) bit-identical to `clean` (exact port of `model.py::_noised`).
pub fn noised_masked_f32(
    clean: &[f32],
    mask: &[f32],
    scale: f64,
    draw: Ltx25NoiseDraw,
) -> Result<Vec<f32>> {
    if clean.len() != mask.len() {
        return Err(Ltx25Error::Grid(format!(
            "noised_masked_f32 length mismatch: clean={} vs mask={}",
            clean.len(),
            mask.len()
        )));
    }
    if !scale.is_finite() || !(0.0..=1.0).contains(&scale) {
        return Err(Ltx25Error::Config(format!(
            "noised_masked_f32 scale ({scale}) must be finite and in [0.0, 1.0]"
        )));
    }
    if !mask.iter().any(|&m| m > 0.0) {
        return Ok(clean.to_vec());
    }
    let noise = counter_gaussian_f32(clean.len(), draw);
    let s = scale as f32;
    let mut out = Vec::with_capacity(clean.len());
    for i in 0..clean.len() {
        let m = mask[i];
        if m <= 0.0 {
            out.push(clean[i]);
        } else {
            let noised = clean[i] + s * (noise[i] - clean[i]);
            out.push(clean[i] + m * (noised - clean[i]));
        }
    }
    Ok(out)
}

/// One strict-FP32 masked rectified-flow Euler / ancestral Euler step (exact Rust port of
/// `packages/ltx-2.5/ltx_2_5/model.py::_step` / `ltx_core` `EulerAncestralDiffusionStep`).
///
/// - When `eta == 0.0` (Stage 2 refine): exact deterministic rectified-flow Euler step
///   (`x_{t+1} = x_t + (next_sigma - sigma) * v` on editable tokens, hard-locked `clean` where
///   `mask == 0`).
/// - When `eta > 0.0` (Stage 1 canvas `eta = 1.0`): steps down to
///   `sigma_down = next_sigma * (1 + (next_sigma / sigma - 1) * eta)`, then variance-preserving
///   renoises to `next_sigma` using deterministic counter Gaussian [`counter_gaussian_f32`].
/// - Held conditioning tokens (`mask[i] == 0.0`) remain bit-identical to `clean[i]`.
#[allow(clippy::too_many_arguments)]
pub fn ancestral_euler_step(
    sample: &mut [f32],
    velocity: &[f32],
    clean: &[f32],
    mask: &[f32],
    sigma: f64,
    next_sigma: f64,
    eta: f64,
    draw: Ltx25NoiseDraw,
) -> Result<()> {
    let n = sample.len();
    if velocity.len() != n || clean.len() != n || mask.len() != n {
        return Err(Ltx25Error::Grid(format!(
            "ancestral_euler_step length mismatch: sample={n}, velocity={}, clean={}, mask={}",
            velocity.len(),
            clean.len(),
            mask.len()
        )));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(Ltx25Error::Config(format!(
            "ancestral_euler_step sigma ({sigma}) must be finite and > 0"
        )));
    }
    if !next_sigma.is_finite() || next_sigma < 0.0 || next_sigma > sigma {
        return Err(Ltx25Error::Config(format!(
            "ancestral_euler_step next_sigma ({next_sigma}) must be finite and in [0, {sigma}]"
        )));
    }
    if !eta.is_finite() || eta < 0.0 {
        return Err(Ltx25Error::Config(format!(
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

    let kept = 1.0 - next_sigma;
    let lowered = 1.0 - down;
    let (scale_kept, renoise) = if lowered.abs() <= 1e-12 {
        (1.0_f32, 0.0_f32)
    } else {
        let ratio_kl = kept / lowered;
        let var = (next_sigma * next_sigma - down * down * ratio_kl * ratio_kl).max(0.0);
        (ratio_kl as f32, var.sqrt() as f32)
    };
    let noise = counter_gaussian_f32(n, draw);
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

/// Two-stage LTX-2.5 `canvas()` scheduler (`eta = 1.0` ancestral Stage 1 over the 8 distilled
/// sigmas, followed by `eta = 0.0` deterministic Euler Stage 2 refine over the last 3 sigmas).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25CanvasScheduler {
    pub stage1_sigmas: Vec<f64>,
    pub stage2_sigmas: Vec<f64>,
    pub stage1_eta: f64,
    pub stage2_eta: f64,
    pub seed: u64,
    pub ancestral_seed_offset: u64,
}

impl Ltx25CanvasScheduler {
    /// Canonical LTX-2.5 `canvas()` scheduler: Stage 1 (`eta = 1.0`, 8 distilled sigmas) +
    /// Stage 2 (`eta = 0.0`, 3 refine sigmas), with `ANCESTRAL_SEED = 10_000`.
    pub fn distilled_canvas(seed: u64) -> Self {
        Self {
            stage1_sigmas: build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1),
            stage2_sigmas: build_ltx25_schedule(&Ltx25ScheduleKind::DistilledRefine),
            stage1_eta: 1.0,
            stage2_eta: 0.0,
            seed,
            ancestral_seed_offset: LTX25_ANCESTRAL_SEED_OFFSET,
        }
    }

    /// Standard 2-stage T2V/I2V distilled scheduler (`eta = 0.0` for both stages).
    pub fn distilled_deterministic(seed: u64) -> Self {
        Self {
            stage1_eta: 0.0,
            stage2_eta: 0.0,
            ..Self::distilled_canvas(seed)
        }
    }

    pub fn with_etas(mut self, stage1_eta: f64, stage2_eta: f64) -> Result<Self> {
        if !stage1_eta.is_finite() || stage1_eta < 0.0 {
            return Err(Ltx25Error::Config(format!(
                "stage1_eta ({stage1_eta}) must be finite and >= 0"
            )));
        }
        if !stage2_eta.is_finite() || stage2_eta < 0.0 {
            return Err(Ltx25Error::Config(format!(
                "stage2_eta ({stage2_eta}) must be finite and >= 0"
            )));
        }
        self.stage1_eta = stage1_eta;
        self.stage2_eta = stage2_eta;
        Ok(self)
    }

    pub fn stage1_steps(&self) -> usize {
        self.stage1_sigmas.len().saturating_sub(1)
    }

    pub fn stage2_steps(&self) -> usize {
        self.stage2_sigmas.len().saturating_sub(1)
    }

    pub fn total_steps(&self) -> usize {
        self.stage1_steps() + self.stage2_steps()
    }

    pub fn stage2_noise_scale(&self) -> f64 {
        self.stage2_sigmas
            .first()
            .copied()
            .unwrap_or(LTX25_REFINE_SIGMAS[0])
    }

    pub fn stage1_pairs(&self) -> Vec<(f64, f64)> {
        self.stage1_sigmas
            .windows(2)
            .map(|w| (w[0], w[1]))
            .collect()
    }

    pub fn stage2_pairs(&self) -> Vec<(f64, f64)> {
        self.stage2_sigmas
            .windows(2)
            .map(|w| (w[0], w[1]))
            .collect()
    }

    /// Draw coordinate for initial Stage 1 noise (apart from ancestral step draws).
    #[inline]
    pub const fn initial_noise_draw(&self, stream: u64) -> Ltx25NoiseDraw {
        Ltx25NoiseDraw::new(self.seed, 0, stream)
    }

    /// Draw coordinate for Stage 2 re-noising (`step = 1` under base seed).
    #[inline]
    pub const fn stage2_renoise_draw(&self, stream: u64) -> Ltx25NoiseDraw {
        Ltx25NoiseDraw::new(self.seed, 1, stream)
    }

    /// Draw coordinate for Stage 1 step `step_idx` (`seed + ancestral_seed_offset`, matching
    /// `packages/ltx-2.5/ltx_2_5/model.py:348`).
    #[inline]
    pub const fn stage1_step_draw(&self, step_idx: usize, stream: u64) -> Ltx25NoiseDraw {
        Ltx25NoiseDraw::new(
            self.seed.wrapping_add(self.ancestral_seed_offset),
            step_idx as u64,
            stream,
        )
    }

    /// Draw coordinate for Stage 2 step `step_idx`.
    #[inline]
    pub fn stage2_step_draw(&self, step_idx: usize, stream: u64) -> Ltx25NoiseDraw {
        Ltx25NoiseDraw::new(
            self.seed.wrapping_add(self.ancestral_seed_offset),
            (self.stage1_steps() + step_idx) as u64,
            stream,
        )
    }

    /// Execute one Stage 1 step (`eta = self.stage1_eta`, default `1.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_stage1(
        &self,
        step_idx: usize,
        stream: u64,
        sample: &mut [f32],
        velocity: &[f32],
        clean: &[f32],
        mask: &[f32],
    ) -> Result<()> {
        let Some(win) = self.stage1_sigmas.get(step_idx..=step_idx + 1) else {
            return Err(Ltx25Error::Config(format!(
                "stage1 step_idx {step_idx} out of range (steps={})",
                self.stage1_steps()
            )));
        };
        ancestral_euler_step(
            sample,
            velocity,
            clean,
            mask,
            win[0],
            win[1],
            self.stage1_eta,
            self.stage1_step_draw(step_idx, stream),
        )
    }

    /// Re-noise Stage 1 output onto Stage 2's starting sigma (`REFINE_SIGMAS[0] = 0.909375`),
    /// leaving held conditioning tokens clean.
    pub fn renoise_for_stage2(
        &self,
        stream: u64,
        stage1_output: &[f32],
        mask: &[f32],
    ) -> Result<Vec<f32>> {
        noised_masked_f32(
            stage1_output,
            mask,
            self.stage2_noise_scale(),
            self.stage2_renoise_draw(stream),
        )
    }

    /// Execute one Stage 2 refine step (`eta = self.stage2_eta`, default `0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_stage2(
        &self,
        step_idx: usize,
        stream: u64,
        sample: &mut [f32],
        velocity: &[f32],
        clean: &[f32],
        mask: &[f32],
    ) -> Result<()> {
        let Some(win) = self.stage2_sigmas.get(step_idx..=step_idx + 1) else {
            return Err(Ltx25Error::Config(format!(
                "stage2 step_idx {step_idx} out of range (steps={})",
                self.stage2_steps()
            )));
        };
        ancestral_euler_step(
            sample,
            velocity,
            clean,
            mask,
            win[0],
            win[1],
            self.stage2_eta,
            self.stage2_step_draw(step_idx, stream),
        )
    }
}

// ============================================================================
// `TemporalRegionMask` (I2V / Keyframe / Pickup / Retake Window Locking)
// ============================================================================

/// Synchronized video & audio latent temporal mask for LTX-2.5 conditioning (`0.0` = hard-locked
/// clean conditioning token, `1.0` = editable token regenerated by the denoiser).
///
/// Mirrors `ltx_core` `TemporalRegionMask` and `packages/ltx-2.5/ltx_2_5/model.py::_inside`:
/// - Video mask has one value per latent frame (`latent_frames`), broadcast across every spatial
///   token in that frame (`tokens_per_frame = latent_height * latent_width`).
/// - Audio mask has one value per audio latent frame (`audio_latent_frames`), synchronized to
///   the exact same `[start_s, end_s)` interval via causal fractional RoPE bounds.
/// - Setting a modality's span to `None` freezes that entire modality (`max_mask == 0.0`),
///   which sets its prompt AdaLN & cross-modal gate sigma to `0.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalRegionMask {
    pub grid: Ltx25LatentGrid,
    pub video_frame_mask: Vec<f32>,
    pub audio_token_mask: Vec<f32>,
    pub mark_first_frame_keyframe: bool,
    pub video_span: Option<(f64, f64)>,
    pub audio_span: Option<(f64, f64)>,
}

impl TemporalRegionMask {
    /// Text-to-Video mask: every video frame and audio token is editable (`1.0`).
    pub fn t2v(grid: Ltx25LatentGrid) -> Self {
        Self {
            video_frame_mask: vec![1.0_f32; grid.latent_frames],
            audio_token_mask: vec![1.0_f32; grid.audio_latent_frames],
            grid,
            mark_first_frame_keyframe: false,
            video_span: Some((0.0, f64::INFINITY)),
            audio_span: Some((0.0, f64::INFINITY)),
        }
    }

    /// Image-to-Video / first-frame keyframe mask: latent frame `0` is hard-locked (`0.0`),
    /// frames `1..` and all audio tokens are editable (`1.0`), and frame `0` receives the
    /// keyframe absolute positional embedding (`mark_first_frame_keyframe = true`).
    pub fn i2v(grid: Ltx25LatentGrid) -> Self {
        let mut video_frame_mask = vec![1.0_f32; grid.latent_frames];
        if let Some(first) = video_frame_mask.first_mut() {
            *first = 0.0;
        }
        Self {
            video_frame_mask,
            audio_token_mask: vec![1.0_f32; grid.audio_latent_frames],
            grid,
            mark_first_frame_keyframe: true,
            video_span: None,
            audio_span: Some((0.0, f64::INFINITY)),
        }
    }

    /// Retake window mask over `[start_s, end_s)` for video and/or audio using LTX-2.5's exact
    /// causal fractional RoPE bounds (`t1 > start + 1e-4 && t0 < end - 1e-4`).
    ///
    /// Pass `None` for either modality to freeze that modality completely as clean conditioning
    /// (e.g. `redo = "video"` passes `audio_span = None`; `redo = "sound"` passes `video_span = None`).
    pub fn retake(
        cfg: &Ltx25Config,
        grid: Ltx25LatentGrid,
        video_span: Option<(f64, f64)>,
        audio_span: Option<(f64, f64)>,
    ) -> Self {
        let video_frame_mask = retake_video_frame_mask(cfg, &grid, video_span);
        let audio_token_mask = retake_audio_mask(cfg, grid.audio_latent_frames, audio_span);
        Self {
            grid,
            video_frame_mask,
            audio_token_mask,
            mark_first_frame_keyframe: true,
            video_span,
            audio_span,
        }
    }

    /// Pickup (continuation) mask from an [`EditPiece`]: holds carried prefix frames & their
    /// synchronized sound clean (`0.0`), regenerates every token from `piece.span_seconds()`
    /// onward (`1.0`), and marks frame `0` for keyframe embedding.
    pub fn pickup(cfg: &Ltx25Config, grid: Ltx25LatentGrid, piece: &EditPiece) -> Self {
        let span = piece.span_seconds(grid.fps);
        Self::retake(cfg, grid, Some(span), Some(span))
    }

    /// Construct from explicit validated per-frame video and per-token audio masks in `[0.0, 1.0]`.
    pub fn custom(
        grid: Ltx25LatentGrid,
        video_frame_mask: Vec<f32>,
        audio_token_mask: Vec<f32>,
        mark_first_frame_keyframe: bool,
    ) -> Result<Self> {
        if video_frame_mask.len() != grid.latent_frames {
            return Err(Ltx25Error::Grid(format!(
                "video_frame_mask len {} != grid.latent_frames {}",
                video_frame_mask.len(),
                grid.latent_frames
            )));
        }
        if audio_token_mask.len() != grid.audio_latent_frames {
            return Err(Ltx25Error::Grid(format!(
                "audio_token_mask len {} != grid.audio_latent_frames {}",
                audio_token_mask.len(),
                grid.audio_latent_frames
            )));
        }
        if video_frame_mask
            .iter()
            .chain(audio_token_mask.iter())
            .any(|m| !m.is_finite() || !(0.0..=1.0).contains(m))
        {
            return Err(Ltx25Error::Config(
                "TemporalRegionMask entries must be finite and in [0.0, 1.0]".into(),
            ));
        }
        Ok(Self {
            grid,
            video_frame_mask,
            audio_token_mask,
            mark_first_frame_keyframe,
            video_span: None,
            audio_span: None,
        })
    }

    /// Expand the per-frame video mask to `[video_tokens]` (`latent_frames * latent_height * latent_width`).
    pub fn video_token_mask(&self) -> Vec<f32> {
        let tpf = self.grid.tokens_per_frame();
        let mut out = Vec::with_capacity(self.grid.video_tokens());
        for &m in &self.video_frame_mask {
            out.extend(std::iter::repeat_n(m, tpf));
        }
        out
    }

    /// Expand the video mask to packed `[video_tokens * channels]`.
    pub fn video_channel_mask(&self, channels: usize) -> Vec<f32> {
        let per_frame = self.grid.tokens_per_frame() * channels;
        let mut out = Vec::with_capacity(self.grid.video_tokens() * channels);
        for &m in &self.video_frame_mask {
            out.extend(std::iter::repeat_n(m, per_frame));
        }
        out
    }

    /// Expand the audio mask to packed `[audio_tokens * channels]`.
    pub fn audio_channel_mask(&self, channels: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.grid.audio_tokens() * channels);
        for &m in &self.audio_token_mask {
            out.extend(std::iter::repeat_n(m, channels));
        }
        out
    }

    /// First-frame keyframe marker `[video_tokens]`: `1.0` on frame `0`'s `h * w` tokens when
    /// `mark_first_frame_keyframe` is enabled, `0.0` elsewhere (matches `_first_frame_keyframes_mask`).
    pub fn first_frame_keyframe_mask(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.grid.video_tokens()];
        if self.mark_first_frame_keyframe {
            let n = self.grid.tokens_per_frame().min(out.len());
            out[..n].fill(1.0);
        }
        out
    }

    #[inline]
    pub fn video_max_mask(&self) -> f32 {
        self.video_frame_mask
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
    }

    #[inline]
    pub fn audio_max_mask(&self) -> f32 {
        self.audio_token_mask
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
    }

    #[inline]
    pub fn has_editable_video(&self) -> bool {
        self.video_max_mask() > 0.0
    }

    #[inline]
    pub fn has_editable_audio(&self) -> bool {
        self.audio_max_mask() > 0.0
    }

    #[inline]
    pub fn locked_video_frames(&self) -> usize {
        self.video_frame_mask.iter().filter(|&&m| m <= 0.0).count()
    }

    #[inline]
    pub fn editable_video_frames(&self) -> usize {
        self.video_frame_mask.iter().filter(|&&m| m > 0.0).count()
    }

    #[inline]
    pub fn locked_audio_tokens(&self) -> usize {
        self.audio_token_mask.iter().filter(|&&m| m <= 0.0).count()
    }

    #[inline]
    pub fn editable_audio_tokens(&self) -> usize {
        self.audio_token_mask.iter().filter(|&&m| m > 0.0).count()
    }

    /// Build the per-frame AdaLN modulation plan for noise level `sigma`, setting `video_sigma`
    /// and `audio_sigma` to `0.0` whenever that modality is held completely clean.
    pub fn modulation_plan(&self, cfg: &Ltx25Config, sigma: f64) -> PerFrameModulationPlan {
        let t = (sigma * cfg.timestep_scale_multiplier) as f32;
        let uniform_video = self
            .video_frame_mask
            .first()
            .is_some_and(|&f0| self.video_frame_mask.iter().all(|&m| (m - f0).abs() <= 1e-6));
        if uniform_video && !self.mark_first_frame_keyframe {
            let v_sig = t * self.video_max_mask();
            return PerFrameModulationPlan {
                mod_rows: 1,
                rows_per_frame: 0,
                frame_timesteps: vec![v_sig],
                video_sigma: v_sig,
                audio_sigma: t * self.audio_max_mask(),
                mark_first_frame_keyframe: false,
            };
        }
        PerFrameModulationPlan {
            mod_rows: self.grid.latent_frames,
            rows_per_frame: self.grid.tokens_per_frame(),
            frame_timesteps: self.video_frame_mask.iter().map(|&m| t * m).collect(),
            video_sigma: t * self.video_max_mask(),
            audio_sigma: t * self.audio_max_mask(),
            mark_first_frame_keyframe: self.mark_first_frame_keyframe,
        }
    }

    /// Per-token audio timesteps `sigma * timestep_scale_multiplier * audio_token_mask[i]`.
    pub fn audio_token_timesteps(&self, cfg: &Ltx25Config, sigma: f64) -> Vec<f32> {
        let t = (sigma * cfg.timestep_scale_multiplier) as f32;
        self.audio_token_mask.iter().map(|&m| t * m).collect()
    }

    /// Enforce hard-locked conditioning tokens in place: wherever `mask[i] == 0.0`, restore
    /// `state[i] = clean[i]` bit-for-bit.
    pub fn apply_hard_lock_f32(state: &mut [f32], clean: &[f32], mask: &[f32]) -> Result<()> {
        if state.len() != clean.len() || state.len() != mask.len() {
            return Err(Ltx25Error::Grid(format!(
                "apply_hard_lock_f32 length mismatch: state={}, clean={}, mask={}",
                state.len(),
                clean.len(),
                mask.len()
            )));
        }
        for i in 0..state.len() {
            if mask[i] <= 0.0 {
                state[i] = clean[i];
            }
        }
        Ok(())
    }

    /// Compute masked linear interpolation `clean + mask * (target - clean)` in strict FP32.
    pub fn masked_lerp_f32(clean: &[f32], target: &[f32], mask: &[f32]) -> Result<Vec<f32>> {
        if clean.len() != target.len() || clean.len() != mask.len() {
            return Err(Ltx25Error::Grid(format!(
                "masked_lerp_f32 length mismatch: clean={}, target={}, mask={}",
                clean.len(),
                target.len(),
                mask.len()
            )));
        }
        Ok((0..clean.len())
            .map(|i| {
                let m = mask[i];
                if m <= 0.0 {
                    clean[i]
                } else if m >= 1.0 {
                    target[i]
                } else {
                    clean[i] + m * (target[i] - clean[i])
                }
            })
            .collect())
    }
}

// ============================================================================
// 2-Stage Resolution Grid & Orchestration (`Ltx25TwoStagePlan`)
// ============================================================================

/// Standard LTX-2.5 target resolution presets matching `packages/ltx-2.5/ltx_2_5/__init__.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ltx25Resolution {
    P720,
    P1080,
}

impl Ltx25Resolution {
    /// Native 16:9 canvas `(width, height)` on LTX-2.5's 64-pixel two-stage grid.
    #[inline]
    pub const fn native_wh(self) -> (u32, u32) {
        match self {
            Self::P720 => (1280, 704),
            Self::P1080 => (1920, 1088),
        }
    }
}

/// Resolve `(width, height)` on LTX-2.5's 64-pixel two-stage grid (exact port of
/// `packages/ltx-2.5/ltx_2_5/__init__.py::canvas`).
pub fn resolve_canvas_dimensions(
    resolution: Ltx25Resolution,
    aspect_ratio: Option<(f64, f64)>,
    first_frame_wh: Option<(u32, u32)>,
) -> (u32, u32) {
    let native = resolution.native_wh();
    if aspect_ratio.is_none() && first_frame_wh.is_none() {
        return native;
    }
    let ratio = if let Some((rw, rh)) = aspect_ratio
        && rw.is_finite()
        && rh.is_finite()
        && rw > 0.0
        && rh > 0.0
    {
        rw / rh
    } else if let Some((fw, fh)) = first_frame_wh
        && fw > 0
        && fh > 0
    {
        f64::from(fw) / f64::from(fh)
    } else {
        f64::from(native.0) / f64::from(native.1)
    };
    let r = ratio.clamp(0.5, 2.0);
    let area = f64::from(native.0) * f64::from(native.1);
    let snap64 = |v: f64| -> u32 { (((v / 64.0).round() as u32).saturating_mul(64)).max(64) };
    (snap64((area * r).sqrt()), snap64((area / r).sqrt()))
}

/// Snap a take's `(width, height)` onto the VAE's 32-pixel grid capped at 1080p area
/// (exact port of `packages/ltx-2.5/ltx_2_5/__init__.py::grid`).
pub fn snap_retake_grid(width: u32, height: u32) -> (u32, u32) {
    let w = f64::from(width.max(1));
    let h = f64::from(height.max(1));
    let max_area = 1920.0_f64 * 1088.0_f64;
    let scale = (max_area / (w * h)).sqrt().min(1.0);
    let snap32 = |v: f64| -> u32 { (((v / 32.0).round() as u32).saturating_mul(32)).max(64) };
    (snap32(w * scale), snap32(h * scale))
}

/// Clamp `duration_s` to `[1.0, 20.0]` and snap onto LTX-2.5's `8k + 1` causal frame grid
/// (capped at `481` frames).
pub fn snap_duration_frames(duration_s: f64, fps: f64) -> u32 {
    let clamped = if duration_s.is_finite() {
        duration_s.clamp(LTX25_MIN_DURATION_SECS, LTX25_MAX_DURATION_SECS)
    } else {
        LTX25_MIN_DURATION_SECS
    };
    let eff_fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        crate::LTX25_FPS
    };
    let stride = f64::from(LTX25_VAE_TEMPORAL_STRIDE);
    let k = ((clamped * eff_fps) / stride).ceil().clamp(1.0, f64::from(u32::MAX)) as u32;
    k.saturating_mul(LTX25_VAE_TEMPORAL_STRIDE)
        .saturating_add(1)
        .min(LTX25_CANVAS_MAX_FRAMES as u32)
}

/// Complete geometry and schedule plan for LTX-2.5's 2-stage generation pipeline:
/// Stage 1 low-res AV (`H/2 × W/2`) -> `LTX2LatentUpsamplerModel` `2×` spatial latent upscale ->
/// Stage 2 high-res refine (`H × W`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25TwoStagePlan {
    pub stage1_grid: Ltx25LatentGrid,
    pub stage2_grid: Ltx25LatentGrid,
    pub stage1_sigmas: Vec<f64>,
    pub stage2_sigmas: Vec<f64>,
    pub stage1_eta: f64,
    pub stage2_eta: f64,
    pub stage2_noise_scale: f64,
    pub upscale_factor: u32,
}

impl Ltx25TwoStagePlan {
    /// Build a 2-stage plan for full-resolution output `(pixel_frames, full_height, full_width, fps)`.
    ///
    /// Both `full_height` and `full_width` must be positive multiples of `64` so Stage 1 half-res
    /// `(full_height / 2, full_width / 2)` is aligned to LTX-2.5's 32-pixel spatial VAE grid and
    /// `LTX2LatentUpsamplerModel` (`2×`) maps Stage 1 latents exactly onto Stage 2 latents.
    pub fn from_pixels(
        pixel_frames: u32,
        full_height: u32,
        full_width: u32,
        fps: f64,
    ) -> Result<Self> {
        if full_height == 0
            || full_width == 0
            || !full_height.is_multiple_of(LTX25_TWO_STAGE_SPATIAL_ALIGN)
            || !full_width.is_multiple_of(LTX25_TWO_STAGE_SPATIAL_ALIGN)
        {
            return Err(Ltx25Error::Grid(format!(
                "Ltx25TwoStagePlan full dims ({full_height}x{full_width}) must be non-zero multiples of {LTX25_TWO_STAGE_SPATIAL_ALIGN}"
            )));
        }
        let stage1_grid =
            Ltx25LatentGrid::from_pixels(pixel_frames, full_height / 2, full_width / 2, fps)?;
        let stage2_grid =
            Ltx25LatentGrid::from_pixels(pixel_frames, full_height, full_width, fps)?;
        let plan = Self {
            stage1_grid,
            stage2_grid,
            stage1_sigmas: build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1),
            stage2_sigmas: build_ltx25_schedule(&Ltx25ScheduleKind::DistilledRefine),
            stage1_eta: 0.0,
            stage2_eta: 0.0,
            stage2_noise_scale: LTX25_REFINE_SIGMAS[0],
            upscale_factor: 2,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Build a 2-stage plan with ancestral Euler (`stage1_eta = 1.0`) in Stage 1 and
    /// deterministic Euler (`stage2_eta = 0.0`) in Stage 2 refine.
    pub fn for_canvas_two_stage(
        pixel_frames: u32,
        full_height: u32,
        full_width: u32,
        fps: f64,
    ) -> Result<Self> {
        let mut plan = Self::from_pixels(pixel_frames, full_height, full_width, fps)?;
        plan.stage1_eta = 1.0;
        plan.stage2_eta = 0.0;
        Ok(plan)
    }

    pub fn with_schedules(
        mut self,
        stage1_sigmas: Vec<f64>,
        stage2_sigmas: Vec<f64>,
    ) -> Result<Self> {
        if stage1_sigmas.len() < 2 || stage2_sigmas.len() < 2 {
            return Err(Ltx25Error::Config(
                "stage1_sigmas and stage2_sigmas must each contain at least 2 points".into(),
            ));
        }
        self.stage2_noise_scale = stage2_sigmas[0];
        self.stage1_sigmas = stage1_sigmas;
        self.stage2_sigmas = stage2_sigmas;
        self.validate()?;
        Ok(self)
    }

    pub fn with_stage1_eta(mut self, eta: f64) -> Result<Self> {
        if !eta.is_finite() || eta < 0.0 {
            return Err(Ltx25Error::Config(format!(
                "stage1_eta ({eta}) must be finite and >= 0"
            )));
        }
        self.stage1_eta = eta;
        Ok(self)
    }

    /// Validate exact 2× spatial latent geometry & schedule monotonicity invariants.
    pub fn validate(&self) -> Result<()> {
        if self.upscale_factor != 2 {
            return Err(Ltx25Error::Config(format!(
                "LTX2LatentUpsamplerModel supports 2x spatial upscale, got {}x",
                self.upscale_factor
            )));
        }
        if self.stage1_grid.latent_frames != self.stage2_grid.latent_frames {
            return Err(Ltx25Error::Grid(format!(
                "stage1/stage2 latent_frames mismatch: {} vs {}",
                self.stage1_grid.latent_frames, self.stage2_grid.latent_frames
            )));
        }
        if self.stage1_grid.audio_latent_frames != self.stage2_grid.audio_latent_frames {
            return Err(Ltx25Error::Grid(format!(
                "stage1/stage2 audio_latent_frames mismatch: {} vs {}",
                self.stage1_grid.audio_latent_frames, self.stage2_grid.audio_latent_frames
            )));
        }
        if self.stage2_grid.latent_height != self.stage1_grid.latent_height * 2
            || self.stage2_grid.latent_width != self.stage1_grid.latent_width * 2
        {
            return Err(Ltx25Error::Grid(format!(
                "stage2 latent grid ({}x{}) must equal 2x stage1 ({}x{})",
                self.stage2_grid.latent_height,
                self.stage2_grid.latent_width,
                self.stage1_grid.latent_height,
                self.stage1_grid.latent_width
            )));
        }
        for (label, sigmas) in [
            ("stage1_sigmas", &self.stage1_sigmas),
            ("stage2_sigmas", &self.stage2_sigmas),
        ] {
            if sigmas.len() < 2 {
                return Err(Ltx25Error::Config(format!(
                    "{label} must have at least 2 sigma values"
                )));
            }
            for w in sigmas.windows(2) {
                if !w[0].is_finite() || !w[1].is_finite() || w[0] <= w[1] || w[1] < 0.0 {
                    return Err(Ltx25Error::Config(format!(
                        "{label} must be strictly decreasing and non-negative (got {} -> {})",
                        w[0], w[1]
                    )));
                }
            }
        }
        if !self.stage2_noise_scale.is_finite() || !(0.0..=1.0).contains(&self.stage2_noise_scale) {
            return Err(Ltx25Error::Config(format!(
                "stage2_noise_scale ({}) must be in [0.0, 1.0]",
                self.stage2_noise_scale
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn stage1_steps(&self) -> usize {
        self.stage1_sigmas.len().saturating_sub(1)
    }

    #[inline]
    pub fn stage2_steps(&self) -> usize {
        self.stage2_sigmas.len().saturating_sub(1)
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.stage1_steps() + self.stage2_steps()
    }
}

// ============================================================================
// Video 5D <-> 2D & Audio 4D <-> 2D Latent Packing Helpers
// ============================================================================

/// Pack 5D video latents `[1, C, F, H, W]` into DiT token layout `[F * H * W, C]` (`patch = 1`).
pub fn pack_video_latents_5d_to_2d_f32(
    latents_5d: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let tokens = frames * height * width;
    let expected = channels * tokens;
    if latents_5d.len() != expected {
        return Err(Ltx25Error::Grid(format!(
            "pack_video_latents_5d_to_2d_f32 len {} != [1, {channels}, {frames}, {height}, {width}] ({expected})",
            latents_5d.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for c in 0..channels {
        let c_base = c * tokens;
        for t in 0..tokens {
            out[t * channels + c] = latents_5d[c_base + t];
        }
    }
    Ok(out)
}

/// Unpack DiT video tokens `[F * H * W, C]` into 5D VAE layout `[1, C, F, H, W]` (`patch = 1`).
pub fn unpack_video_latents_2d_to_5d_f32(
    packed: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let tokens = frames * height * width;
    let expected = channels * tokens;
    if packed.len() != expected {
        return Err(Ltx25Error::Grid(format!(
            "unpack_video_latents_2d_to_5d_f32 len {} != [{tokens}, {channels}] ({expected})",
            packed.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for t in 0..tokens {
        let t_base = t * channels;
        for c in 0..channels {
            out[c * tokens + t] = packed[t_base + c];
        }
    }
    Ok(out)
}

/// Pack 4D audio latents `[1, C, T, M]` into DiT token layout `[T, C * M]`.
pub fn pack_audio_latents_4d_to_2d_f32(
    latents_4d: &[f32],
    channels: usize,
    frames: usize,
    mel_bins: usize,
) -> Result<Vec<f32>> {
    let expected = channels * frames * mel_bins;
    if latents_4d.len() != expected {
        return Err(Ltx25Error::Grid(format!(
            "pack_audio_latents_4d_to_2d_f32 len {} != [1, {channels}, {frames}, {mel_bins}] ({expected})",
            latents_4d.len()
        )));
    }
    let row_dim = channels * mel_bins;
    let mut out = vec![0.0_f32; expected];
    for c in 0..channels {
        for t in 0..frames {
            for m in 0..mel_bins {
                let src = (c * frames + t) * mel_bins + m;
                let dst = t * row_dim + c * mel_bins + m;
                out[dst] = latents_4d[src];
            }
        }
    }
    Ok(out)
}

/// Unpack DiT audio tokens `[T, C * M]` into 4D Audio VAE layout `[1, C, T, M]`.
pub fn unpack_audio_latents_2d_to_4d_f32(
    packed: &[f32],
    channels: usize,
    frames: usize,
    mel_bins: usize,
) -> Result<Vec<f32>> {
    let expected = channels * frames * mel_bins;
    if packed.len() != expected {
        return Err(Ltx25Error::Grid(format!(
            "unpack_audio_latents_2d_to_4d_f32 len {} != [{frames}, {}] ({expected})",
            packed.len(),
            channels * mel_bins
        )));
    }
    let row_dim = channels * mel_bins;
    let mut out = vec![0.0_f32; expected];
    for t in 0..frames {
        for c in 0..channels {
            for m in 0..mel_bins {
                let src = t * row_dim + c * mel_bins + m;
                let dst = (c * frames + t) * mel_bins + m;
                out[dst] = packed[src];
            }
        }
    }
    Ok(out)
}

// ============================================================================
// End-to-End 2-Stage & `canvas()` Orchestration Wiring All LTX-2.5 Components
// ============================================================================

/// Request parameters for [`run_two_stage_av`].
#[derive(Debug, Clone)]
pub struct Ltx25TwoStageRequest {
    pub plan: Ltx25TwoStagePlan,
    pub seed: u64,
    pub i2v: bool,
    pub decode_audio: bool,
    pub quant_policy: QuantPolicy,
    pub attn_policy: AttentionPolicy,
    pub scratch_bytes: usize,
}

impl Ltx25TwoStageRequest {
    pub fn new(plan: Ltx25TwoStagePlan, seed: u64) -> Self {
        Self {
            plan,
            seed,
            i2v: false,
            decode_audio: true,
            quant_policy: QuantPolicy::default(),
            attn_policy: AttentionPolicy::default(),
            scratch_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Full output of [`run_two_stage_av`] covering Stage 1, 2× latent upscale, Stage 2 refine,
/// decoded video RGB pixels (`[-1, 1]` FP32), and optional decoded stereo waveform (`48 kHz` BWE).
#[derive(Debug, Clone)]
pub struct Ltx25TwoStageOutput {
    pub stage1_video_latents_5d: Vec<f32>,
    pub upscaled_video_latents_5d: Vec<f32>,
    pub final_video_latents_5d: Vec<f32>,
    pub final_audio_latents_4d: Vec<f32>,
    pub decoded_video_shape: [usize; 5],
    pub decoded_video_f32: Vec<f32>,
    pub decoded_audio_shape: Option<[usize; 3]>,
    pub decoded_audio_waveform_f32: Option<Vec<f32>>,
    pub audio_output_sample_rate: u32,
    pub stage1_step_ms: Vec<f64>,
    pub stage2_step_ms: Vec<f64>,
}

/// Output of [`run_canvas_av`] (`packages/ltx-2.5/ltx_2_5/model.py::Ltx25.canvas` parity):
/// denormalized 5D video latents `[1, C, F, H, W]` and denormalized 4D audio latents `[1, C_a, L, M]`.
#[derive(Debug, Clone)]
pub struct Ltx25CanvasOutput {
    pub video_latents_5d: Vec<f32>,
    pub audio_latents_4d: Vec<f32>,
    pub stage1_step_ms: Vec<f64>,
    pub stage2_step_ms: Vec<f64>,
}

/// Execute the full LTX-2.5 2-stage Audio+Video generation pipeline on Strassen v1:
/// 1. [`Ltx25TextConnectors::forward`]: Gemma 4 packed hidden states (`[1, L, 188160]` or matching
///    config dim) -> `video_embeds` + `audio_embeds`.
/// 2. Stage 1 low-res AV denoising via [`Ltx25Pipeline::denoise_masked`] (`stage1_grid`,
///    `stage1_sigmas`, `stage1_eta`).
/// 3. [`LTX2LatentUpsamplerModel::upsample_latents`]: denormalize Stage 1 video latents via
///    `AutoencoderKLLTX2Video` -> `2×` spatial latent upscale -> optional full-res first-frame I2V
///    re-conditioning (`first_frame_pixels_full_res`) -> renormalize.
/// 4. Stage 2 high-res refine denoising (`stage2_grid`, re-noised to `stage2_noise_scale`,
///    `stage2_sigmas`, `stage2_eta = 0.0`).
/// 5. Decode: [`AutoencoderKLLTX2Video::decode_denormalized`] +
///    [`AutoencoderKLLTX2Audio::decode`] + [`LTX2VocoderWithBWE::forward`].
#[allow(clippy::too_many_arguments)]
pub fn run_two_stage_av(
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    text_encoder_hidden_states: &Tensor,
    text_attention_mask: &[bool],
    first_frame_pixels_low_res: Option<&Tensor>,
    first_frame_pixels_full_res: Option<&Tensor>,
    req: &Ltx25TwoStageRequest,
    cb: &mut dyn RunCallbacks,
) -> Result<Ltx25TwoStageOutput> {
    req.plan.validate()?;
    let engine = Arc::clone(pipeline.engine());
    let mut ctx = StepCtx::with_engine(engine, req.scratch_bytes)?
        .with_quant_policy(req.quant_policy.clone())
        .with_attn_policy(req.attn_policy.clone())
        .with_cancel(cb.cancel_token());

    // 1. Project Gemma 4 hidden states through LTX2TextConnectors -> (video_embeds, audio_embeds).
    //    Scoped so `ctx.scratch().cursor()` returns to 0 between stages.
    let (text_tokens, text_v_f32, text_a_f32) = ctx.scope_mut(|s| {
        let conn_out = connectors
            .forward(s, text_encoder_hidden_states, text_attention_mask)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let tokens = conn_out.video_embeds.dim(1)?;
        let tv = s.to_host_f32(&conn_out.video_embeds)?;
        let ta = s.to_host_f32(&conn_out.audio_embeds)?;
        Ok((tokens, tv, ta))
    })?;
    debug_assert_eq!(ctx.scratch().cursor(), 0);

    let cfg = pipeline.config().clone();
    let v_c = cfg.in_channels as usize;
    let a_c_packed = cfg.audio_in_channels as usize;
    let a_c = audio_vae.config().latent_channels;
    let a_m = audio_vae.config().mel_bins / crate::audio_vae::LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR;
    if a_c * a_m != a_c_packed {
        return Err(Ltx25Error::Config(format!(
            "audio VAE packed channels ({a_c} * {a_m}) != transformer audio_in_channels ({a_c_packed})"
        )));
    }

    let s1_grid = req.plan.stage1_grid;
    let s2_grid = req.plan.stage2_grid;
    let s1_mask = if req.i2v {
        TemporalRegionMask::i2v(s1_grid)
    } else {
        TemporalRegionMask::t2v(s1_grid)
    };
    let s2_mask = if req.i2v {
        TemporalRegionMask::i2v(s2_grid)
    } else {
        TemporalRegionMask::t2v(s2_grid)
    };

    // Prepare Stage 1 clean latents (zeros for T2V, encoded first frame at index 0 for I2V).
    let mut s1_clean_v = vec![0.0_f32; s1_grid.video_tokens() * v_c];
    if req.i2v
        && let Some(ff_low) = first_frame_pixels_low_res
    {
        let expected_s1_shape = [1, v_c, 1, s1_grid.latent_height, s1_grid.latent_width];
        let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let encoded = match video_vae.encode(s, ff_low, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            if encoded.shape() != expected_s1_shape {
                return Ok(Err(Ltx25Error::Config(format!(
                    "first_frame_pixels_low_res encoded shape {:?} does not match expected Stage 1 frame-0 latent shape {expected_s1_shape:?}",
                    encoded.shape()
                ))));
            }
            Ok(Ok(s.to_host_f32(&encoded)?))
        })??;
        debug_assert_eq!(ctx.scratch().cursor(), 0);
        let packed_f0 = pack_video_latents_5d_to_2d_f32(
            &enc_f32,
            v_c,
            1,
            s1_grid.latent_height,
            s1_grid.latent_width,
        )?;
        let tpf_elems = s1_grid.tokens_per_frame() * v_c;
        s1_clean_v[..tpf_elems].copy_from_slice(&packed_f0);
    }
    let s1_clean_a = vec![0.0_f32; s1_grid.audio_tokens() * a_c_packed];

    let s1_v_ch_mask = s1_mask.video_channel_mask(v_c);
    let s1_a_ch_mask = s1_mask.audio_channel_mask(a_c_packed);
    let s1_init_v = noised_masked_f32(
        &s1_clean_v,
        &s1_v_ch_mask,
        1.0,
        Ltx25NoiseDraw::new(req.seed, 0, LTX25_VIDEO_NOISE_STREAM),
    )?;
    let s1_init_a = noised_masked_f32(
        &s1_clean_a,
        &s1_a_ch_mask,
        1.0,
        Ltx25NoiseDraw::new(req.seed, 0, LTX25_AUDIO_NOISE_STREAM),
    )?;

    // 2. Stage 1 low-res Audio+Video denoising.
    let (s1_out_v_packed, s1_out_a_packed, stage1_step_ms, _) = pipeline.denoise_masked(
        &s1_mask,
        &s1_clean_v,
        &s1_clean_a,
        &s1_init_v,
        &s1_init_a,
        &text_v_f32,
        &text_a_f32,
        text_tokens,
        &req.plan.stage1_sigmas,
        req.plan.stage1_eta,
        req.seed,
        0,
        req.quant_policy.clone(),
        req.attn_policy.clone(),
        cb,
    )?;

    // 3. Denormalize Stage 1 video latents -> 2x LTX2LatentUpsamplerModel -> optional full-res
    //    first-frame I2V replacement -> renormalize for Stage 2.
    let s1_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &s1_out_v_packed,
        v_c,
        s1_grid.latent_frames,
        s1_grid.latent_height,
        s1_grid.latent_width,
    )?;
    type UpscaleStageTriple = (Vec<f32>, Vec<f32>, Vec<f32>);
    let (stage1_video_latents_5d, upscaled_video_latents_5d, s2_clean_v_packed) = ctx.scope(
        |s| -> strassen::Result<Result<UpscaleStageTriple>> {
            let s1_norm_t = s.from_host_f32_as_bf16(
                &s1_v_5d_norm,
                [1, v_c, s1_grid.latent_frames, s1_grid.latent_height, s1_grid.latent_width],
            )?;
            let s1_denorm_t = match video_vae.denormalize_latents(s, &s1_norm_t) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            let s1_denorm_host = s.to_host_f32(&s1_denorm_t)?;

            let up_denorm_t = match upsampler.upsample_latents(s, &s1_denorm_t, false, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            let mut up_denorm_host = s.to_host_f32(&up_denorm_t)?;

            // Stage 2 I2V replaces frame 0 with the full-res encoded picture (matches model.py:226-234).
            if req.i2v
                && let Some(ff_full) = first_frame_pixels_full_res
            {
                let expected_s2_f0_shape = [1, v_c, 1, s2_grid.latent_height, s2_grid.latent_width];
                let first_full = match video_vae.encode_unnormalized(s, ff_full, None) {
                    Ok(t) => t,
                    Err(e) => return Ok(Err(e)),
                };
                if first_full.shape() != expected_s2_f0_shape {
                    return Ok(Err(Ltx25Error::Config(format!(
                        "first_frame_pixels_full_res encoded shape {:?} does not match expected Stage 2 frame-0 latent shape {expected_s2_f0_shape:?}",
                        first_full.shape()
                    ))));
                }
                let first_host = s.to_host_f32(&first_full)?;
                let spatial = s2_grid.latent_height * s2_grid.latent_width;
                let frame_stride = s2_grid.latent_frames * spatial;
                for c in 0..v_c {
                    let dst = c * frame_stride;
                    let src = c * spatial;
                    up_denorm_host[dst..dst + spatial]
                        .copy_from_slice(&first_host[src..src + spatial]);
                }
            }

            let up_for_norm = s.from_host_f32_as_bf16(
                &up_denorm_host,
                [1, v_c, s2_grid.latent_frames, s2_grid.latent_height, s2_grid.latent_width],
            )?;
            let up_norm_t = match video_vae.normalize_latents(s, &up_for_norm) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            let up_norm_host = s.to_host_f32(&up_norm_t)?;
            let packed = match pack_video_latents_5d_to_2d_f32(
                &up_norm_host,
                v_c,
                s2_grid.latent_frames,
                s2_grid.latent_height,
                s2_grid.latent_width,
            ) {
                Ok(p) => p,
                Err(e) => return Ok(Err(e)),
            };
            Ok(Ok((s1_denorm_host, up_denorm_host, packed)))
        },
    )??;
    debug_assert_eq!(ctx.scratch().cursor(), 0);

    // 4. Re-noise Stage 2 video & audio latents to stage2_noise_scale and run Stage 2 refine.
    let s2_v_ch_mask = s2_mask.video_channel_mask(v_c);
    let s2_a_ch_mask = s2_mask.audio_channel_mask(a_c_packed);
    let s2_init_v = noised_masked_f32(
        &s2_clean_v_packed,
        &s2_v_ch_mask,
        req.plan.stage2_noise_scale,
        Ltx25NoiseDraw::new(req.seed, 1, LTX25_VIDEO_NOISE_STREAM),
    )?;
    let s2_init_a = noised_masked_f32(
        &s1_out_a_packed,
        &s2_a_ch_mask,
        req.plan.stage2_noise_scale,
        Ltx25NoiseDraw::new(req.seed, 1, LTX25_AUDIO_NOISE_STREAM),
    )?;

    let (s2_out_v_packed, s2_out_a_packed, stage2_step_ms, _) = pipeline.denoise_masked(
        &s2_mask,
        &s2_clean_v_packed,
        &s1_out_a_packed,
        &s2_init_v,
        &s2_init_a,
        &text_v_f32,
        &text_a_f32,
        text_tokens,
        &req.plan.stage2_sigmas,
        req.plan.stage2_eta,
        req.seed,
        req.plan.stage1_steps(),
        req.quant_policy.clone(),
        req.attn_policy.clone(),
        cb,
    )?;

    // 5. Denormalize & decode final video (+ optional audio VAE -> BWE vocoder).
    let final_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &s2_out_v_packed,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    )?;

    let (
        final_video_latents_5d,
        decoded_video_shape,
        decoded_video_f32,
        final_audio_latents_4d,
        decoded_audio_shape,
        decoded_audio_waveform_f32,
    ) = ctx.scope(|s| {
        let v_norm_t = s.from_host_f32_as_bf16(
            &final_v_5d_norm,
            [1, v_c, s2_grid.latent_frames, s2_grid.latent_height, s2_grid.latent_width],
        )?;
        let v_denorm_t = video_vae
            .denormalize_latents(s, &v_norm_t)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let v_denorm_host = s.to_host_f32(&v_denorm_t)?;
        let pixels_t = video_vae
            .decode_denormalized(s, &v_denorm_t, None)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let px_shape = [
            pixels_t.dim(0)?,
            pixels_t.dim(1)?,
            pixels_t.dim(2)?,
            pixels_t.dim(3)?,
            pixels_t.dim(4)?,
        ];
        let px_host = s.to_host_f32(&pixels_t)?;

        let a_packed_t = s.from_host_f32(&s2_out_a_packed, [1, s2_grid.audio_tokens(), a_c_packed])?;
        let a_denorm_packed = audio_vae
            .denormalize_packed(s, &a_packed_t)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let a_denorm_packed_host = s.to_host_f32(&a_denorm_packed)?;
        let a_denorm_4d_host = unpack_audio_latents_2d_to_4d_f32(
            &a_denorm_packed_host,
            a_c,
            s2_grid.audio_tokens(),
            a_m,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let (audio_shape, audio_wav) = if req.decode_audio {
            let a_4d_t = s.from_host_f32(&a_denorm_4d_host, [1, a_c, s2_grid.audio_tokens(), a_m])?;
            let mel_t = audio_vae
                .decode(s, &a_4d_t)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let wav_t = vocoder
                .forward(s, &mel_t)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let w_shape = [wav_t.dim(0)?, wav_t.dim(1)?, wav_t.dim(2)?];
            let w_host = s.to_host_f32(&wav_t)?;
            (Some(w_shape), Some(w_host))
        } else {
            (None, None)
        };

        Ok((
            v_denorm_host,
            px_shape,
            px_host,
            a_denorm_4d_host,
            audio_shape,
            audio_wav,
        ))
    })?;

    Ok(Ltx25TwoStageOutput {
        stage1_video_latents_5d,
        upscaled_video_latents_5d,
        final_video_latents_5d,
        final_audio_latents_4d,
        decoded_video_shape,
        decoded_video_f32,
        decoded_audio_shape,
        decoded_audio_waveform_f32,
        audio_output_sample_rate: vocoder.config().output_sampling_rate,
        stage1_step_ms,
        stage2_step_ms,
    })
}

/// Execute LTX-2.5's same-size 2-stage `canvas()` (retake / pickup) matching
/// `packages/ltx-2.5/ltx_2_5/model.py::Ltx25.canvas`:
/// 1. Connectors project Gemma 4 hidden states -> `(video_embeds, audio_embeds)`.
/// 2. Normalize clean held video `[1, C, F, H, W]` and optional audio `[1, C_a, L, M]` latents.
/// 3. Stage 1: ancestral Euler (`eta = 1.0`, 8 distilled sigmas) with `TemporalRegionMask`.
/// 4. Re-noise generated tokens to `REFINE_SIGMAS[0]` (`0.909375`), keeping held tokens clean.
/// 5. Stage 2: deterministic Euler (`eta = 0.0`, 3 refine sigmas) with `TemporalRegionMask`.
/// 6. Denormalize and unpack back to 5D video + 4D audio latents.
#[allow(clippy::too_many_arguments)]
pub fn run_canvas_av(
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    text_encoder_hidden_states: &Tensor,
    text_attention_mask: &[bool],
    clean_video_unnorm_5d: &[f32],
    clean_audio_unnorm_4d: Option<&[f32]>,
    mask: &TemporalRegionMask,
    scheduler: &Ltx25CanvasScheduler,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicy,
    scratch_bytes: usize,
    cb: &mut dyn RunCallbacks,
) -> Result<Ltx25CanvasOutput> {
    let engine = Arc::clone(pipeline.engine());
    let mut ctx = StepCtx::with_engine(engine, scratch_bytes)?
        .with_quant_policy(quant_policy.clone())
        .with_attn_policy(attn_policy.clone())
        .with_cancel(cb.cancel_token());

    let (text_tokens, text_v_f32, text_a_f32) = ctx.scope_mut(|s| {
        let conn_out = connectors
            .forward(s, text_encoder_hidden_states, text_attention_mask)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let tokens = conn_out.video_embeds.dim(1)?;
        let tv = s.to_host_f32(&conn_out.video_embeds)?;
        let ta = s.to_host_f32(&conn_out.audio_embeds)?;
        Ok((tokens, tv, ta))
    })?;
    debug_assert_eq!(ctx.scratch().cursor(), 0);

    let cfg = pipeline.config().clone();
    let grid = mask.grid;
    let v_c = cfg.in_channels as usize;
    let a_c_packed = cfg.audio_in_channels as usize;
    let a_c = audio_vae.config().latent_channels;
    let a_m = audio_vae.config().mel_bins / crate::audio_vae::LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR;
    if a_c * a_m != a_c_packed {
        return Err(Ltx25Error::Config(format!(
            "audio VAE packed channels ({a_c} * {a_m}) != transformer audio_in_channels ({a_c_packed})"
        )));
    }

    // Normalize clean video & audio latents via VAEs.
    let (clean_v_packed, clean_a_packed) = ctx.scope(|s| {
        let v_t = s.from_host_f32(
            clean_video_unnorm_5d,
            [1, v_c, grid.latent_frames, grid.latent_height, grid.latent_width],
        )?;
        let v_norm = video_vae
            .normalize_latents(s, &v_t)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let v_norm_host = s.to_host_f32(&v_norm)?;
        let v_packed = pack_video_latents_5d_to_2d_f32(
            &v_norm_host,
            v_c,
            grid.latent_frames,
            grid.latent_height,
            grid.latent_width,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let a_packed = if let Some(audio_4d) = clean_audio_unnorm_4d {
            let a_p = pack_audio_latents_4d_to_2d_f32(audio_4d, a_c, grid.audio_tokens(), a_m)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let a_t = s.from_host_f32(&a_p, [1, grid.audio_tokens(), a_c_packed])?;
            let a_norm = audio_vae
                .normalize_packed(s, &a_t)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            s.to_host_f32(&a_norm)?
        } else {
            vec![0.0_f32; grid.audio_tokens() * a_c_packed]
        };
        Ok((v_packed, a_packed))
    })?;

    let v_ch_mask = mask.video_channel_mask(v_c);
    let a_ch_mask = mask.audio_channel_mask(a_c_packed);

    // Stage 1: ancestral Euler (eta = 1.0 by default).
    let s1_init_v = noised_masked_f32(
        &clean_v_packed,
        &v_ch_mask,
        1.0,
        scheduler.initial_noise_draw(LTX25_VIDEO_NOISE_STREAM),
    )?;
    let s1_init_a = noised_masked_f32(
        &clean_a_packed,
        &a_ch_mask,
        1.0,
        scheduler.initial_noise_draw(LTX25_AUDIO_NOISE_STREAM),
    )?;
    let (made_v, made_a, stage1_step_ms, _) = pipeline.denoise_masked(
        mask,
        &clean_v_packed,
        &clean_a_packed,
        &s1_init_v,
        &s1_init_a,
        &text_v_f32,
        &text_a_f32,
        text_tokens,
        &scheduler.stage1_sigmas,
        scheduler.stage1_eta,
        scheduler.seed,
        0,
        quant_policy.clone(),
        attn_policy.clone(),
        cb,
    )?;

    // Stage 2: re-noise Stage 1 made tokens to REFINE_SIGMAS[0], deterministic Euler (eta = 0.0).
    let s2_init_v = scheduler.renoise_for_stage2(LTX25_VIDEO_NOISE_STREAM, &made_v, &v_ch_mask)?;
    let s2_init_a = scheduler.renoise_for_stage2(LTX25_AUDIO_NOISE_STREAM, &made_a, &a_ch_mask)?;
    let (final_v_packed, final_a_packed, stage2_step_ms, _) = pipeline.denoise_masked(
        mask,
        &made_v,
        &made_a,
        &s2_init_v,
        &s2_init_a,
        &text_v_f32,
        &text_a_f32,
        text_tokens,
        &scheduler.stage2_sigmas,
        scheduler.stage2_eta,
        scheduler.seed,
        scheduler.stage1_steps(),
        quant_policy,
        attn_policy,
        cb,
    )?;

    // Denormalize and unpack back to 5D video + 4D audio latents.
    let v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &final_v_packed,
        v_c,
        grid.latent_frames,
        grid.latent_height,
        grid.latent_width,
    )?;
    let (video_latents_5d, audio_latents_4d) = ctx.scope(|s| {
        let v_t = s.from_host_f32(
            &v_5d_norm,
            [1, v_c, grid.latent_frames, grid.latent_height, grid.latent_width],
        )?;
        let v_denorm = video_vae
            .denormalize_latents(s, &v_t)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let v_out = s.to_host_f32(&v_denorm)?;

        let a_t = s.from_host_f32(&final_a_packed, [1, grid.audio_tokens(), a_c_packed])?;
        let a_denorm = audio_vae
            .denormalize_packed(s, &a_t)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let a_denorm_host = s.to_host_f32(&a_denorm)?;
        let a_out = unpack_audio_latents_2d_to_4d_f32(&a_denorm_host, a_c, grid.audio_tokens(), a_m)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        Ok((v_out, a_out))
    })?;

    Ok(Ltx25CanvasOutput {
        video_latents_5d,
        audio_latents_4d,
        stage1_step_ms,
        stage2_step_ms,
    })
}

// ============================================================================
// Unequal-Q/KV Ulysses Sequence-Parallel Cross-Attention Helper
// ============================================================================

/// Cross-attention dispatch strategy under LTX-2.5 sequence parallelism (matches
/// `packages/ltx-2.5/ltx_2_5/parallel.py::CrossAttention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25CrossAttnMode {
    /// Local sharded `Q` attends directly to replicated prompt `K, V` (`attn2`, `audio_attn2`):
    /// zero cross-rank communication.
    PromptReplicatedKv,
    /// Unequal-length cross-modal Ulysses (`audio_to_video_attn`, `video_to_audio_attn`):
    /// `Q` (`S_q`) and `K, V` (`S_kv`) are independently sequence-sharded across ranks with
    /// `S_q != S_kv`, exchanged via dual sequence-to-head All-to-All (`q_plan`, `kv_plan`),
    /// evaluated via local rectangular SDPA on `H_r` heads, and gathered via `q_plan` inverse
    /// head-to-sequence All-to-All.
    CrossModalUlysses,
}

/// Validated sequence-parallel configuration for an LTX-2.5 attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Ltx25SequenceParallelConfig {
    pub world_size: usize,
    pub rank: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    /// When `true` (default), enforces strict `num_heads % world_size == 0` head divisibility
    /// matching LTX-2.5's canonical SP degrees `(1, 2, 4, 8)` for `32` heads. Set `false` via
    /// [`Self::allow_uneven_heads`] to enable balanced uneven-head partitioning (`e.g. 7×`).
    pub require_divisible_heads: bool,
}

impl Ltx25SequenceParallelConfig {
    pub fn new(world_size: usize, rank: usize, num_heads: usize, head_dim: usize) -> Result<Self> {
        let cfg = Self {
            world_size,
            rank,
            num_heads,
            head_dim,
            require_divisible_heads: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct from a live or simulated [`ProcessGroup`].
    pub fn from_process_group(
        pg: &ProcessGroup,
        num_heads: usize,
        head_dim: usize,
        require_divisible_heads: bool,
    ) -> Result<Self> {
        let cfg = Self {
            world_size: pg.world_size(),
            rank: pg.rank(),
            num_heads,
            head_dim,
            require_divisible_heads,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn allow_uneven_heads(
        world_size: usize,
        rank: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let cfg = Self {
            world_size,
            rank,
            num_heads,
            head_dim,
            require_divisible_heads: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// LTX-2.5 22B video self-attention SP config (`32` heads × `128`).
    pub fn ltx25_video(world_size: usize, rank: usize) -> Result<Self> {
        Self::new(world_size, rank, 32, 128)
    }

    /// LTX-2.5 22B audio / cross-modal (`a2v`, `v2a`) SP config (`32` heads × `64`).
    pub fn ltx25_cross_modal(world_size: usize, rank: usize) -> Result<Self> {
        Self::new(world_size, rank, 32, 64)
    }

    pub fn validate(&self) -> Result<()> {
        if self.world_size == 0 {
            return Err(Ltx25Error::Config(
                "Ltx25SequenceParallelConfig requires world_size >= 1".into(),
            ));
        }
        if self.rank >= self.world_size {
            return Err(Ltx25Error::Config(format!(
                "Ltx25SequenceParallelConfig rank ({}) must be < world_size ({})",
                self.rank, self.world_size
            )));
        }
        if self.num_heads == 0 || self.head_dim == 0 {
            return Err(Ltx25Error::Config(format!(
                "Ltx25SequenceParallelConfig requires num_heads ({}) >= 1 and head_dim ({}) >= 1",
                self.num_heads, self.head_dim
            )));
        }
        if self.require_divisible_heads && !self.num_heads.is_multiple_of(self.world_size) {
            return Err(Ltx25Error::Config(format!(
                "Ltx25SequenceParallelConfig strict head divisibility violated: num_heads ({}) is not divisible by world_size ({})",
                self.num_heads, self.world_size
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn is_single_rank(&self) -> bool {
        self.world_size == 1
    }
}

/// Unequal-Q/KV Ulysses sequence-parallel plan pairing independent query (`S_q`) and key/value
/// (`S_kv`) [`UlyssesPlan`]s over the exact same head partition across `world_size` ranks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnequalUlyssesPlan {
    pub q_plan: UlyssesPlan,
    pub kv_plan: UlyssesPlan,
    pub require_divisible_heads: bool,
}

impl UnequalUlyssesPlan {
    /// Build a validated unequal-Q/KV Ulysses plan for `S_q` query tokens and `S_kv` key/value
    /// tokens across `world_size` ranks.
    pub fn new(
        world_size: usize,
        seq_q: usize,
        seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
        require_divisible_heads: bool,
    ) -> Result<Self> {
        let sp_cfg = Ltx25SequenceParallelConfig {
            world_size,
            rank: 0,
            num_heads,
            head_dim,
            require_divisible_heads,
        };
        sp_cfg.validate()?;
        if seq_q == 0 || seq_kv == 0 {
            return Err(Ltx25Error::Config(format!(
                "UnequalUlyssesPlan requires seq_q ({seq_q}) >= 1 and seq_kv ({seq_kv}) >= 1"
            )));
        }
        let q_plan = UlyssesPlan::new(world_size, seq_q, num_heads, head_dim)?;
        let kv_plan = UlyssesPlan::new(world_size, seq_kv, num_heads, head_dim)?;
        debug_assert_eq!(q_plan.head_counts(), kv_plan.head_counts());
        Ok(Self {
            q_plan,
            kv_plan,
            require_divisible_heads,
        })
    }

    /// Construct from a [`ProcessGroup`] (uses `pg.world_size()`).
    pub fn from_process_group(
        pg: &ProcessGroup,
        seq_q: usize,
        seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
        require_divisible_heads: bool,
    ) -> Result<Self> {
        Self::new(
            pg.world_size(),
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            require_divisible_heads,
        )
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.q_plan.world_size()
    }

    #[inline]
    pub fn seq_q(&self) -> usize {
        self.q_plan.seq_len()
    }

    #[inline]
    pub fn seq_kv(&self) -> usize {
        self.kv_plan.seq_len()
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        self.q_plan.num_heads()
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.q_plan.head_dim()
    }

    /// True when `world_size == 1` (single-rank no-op fast path: zero All-to-All overhead).
    #[inline]
    pub fn is_single_rank_noop(&self) -> bool {
        self.world_size() == 1
    }

    /// Number of local attention heads owned by `rank` (identical for Q and KV).
    #[inline]
    pub fn local_head_count(&self, rank: usize) -> usize {
        self.q_plan.head_count(rank)
    }

    /// Global `[start, end)` query token range owned by `rank`.
    #[inline]
    pub fn q_seq_range(&self, rank: usize) -> (usize, usize) {
        let off = self.q_plan.seq_offset(rank);
        (off, off + self.q_plan.seq_count(rank))
    }

    /// Global `[start, end)` key/value token range owned by `rank`.
    #[inline]
    pub fn kv_seq_range(&self, rank: usize) -> (usize, usize) {
        let off = self.kv_plan.seq_offset(rank);
        (off, off + self.kv_plan.seq_count(rank))
    }

    /// Off-rank bytes sent by `rank` across forward Q/K/V and inverse O All-to-Alls.
    pub fn all_to_all_tx_bytes(&self, rank: usize, elem_bytes: usize) -> usize {
        if self.is_single_rank_noop() {
            return 0;
        }
        let mut q_elems = 0_usize;
        let mut kv_elems = 0_usize;
        for peer in 0..self.world_size() {
            if peer == rank {
                continue;
            }
            // Forward Q + inverse O = 2 * q_transfer; Forward K + V = 2 * kv_transfer.
            q_elems += 2 * self.q_plan.transfer_elems(rank, peer);
            kv_elems += 2 * self.kv_plan.transfer_elems(rank, peer);
        }
        (q_elems + kv_elems) * elem_bytes
    }
}

/// Complete sequence-parallel sharding plan for one LTX-2.5 dual-stream Audio+Video block
/// (mirrors `packages/ltx-2.5/ltx_2_5/parallel.py::plan` & `install`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25ShardedBlockPlan {
    pub world_size: usize,
    pub video_self: UlyssesPlan,
    pub audio_self: UlyssesPlan,
    pub a2v_cross: UnequalUlyssesPlan,
    pub v2a_cross: UnequalUlyssesPlan,
    pub prompt_text_tokens: usize,
}

impl Ltx25ShardedBlockPlan {
    pub fn new(
        cfg: &Ltx25Config,
        grid: &Ltx25LatentGrid,
        prompt_text_tokens: usize,
        world_size: usize,
        require_divisible_heads: bool,
    ) -> Result<Self> {
        let vh = cfg.num_attention_heads as usize;
        let vhd = cfg.attention_head_dim as usize;
        let ah = cfg.audio_num_attention_heads as usize;
        let ahd = cfg.audio_attention_head_dim as usize;
        Ltx25SequenceParallelConfig {
            world_size,
            rank: 0,
            num_heads: vh,
            head_dim: vhd,
            require_divisible_heads,
        }
        .validate()?;
        Ltx25SequenceParallelConfig {
            world_size,
            rank: 0,
            num_heads: ah,
            head_dim: ahd,
            require_divisible_heads,
        }
        .validate()?;

        let sv = grid.video_tokens();
        let sa = grid.audio_tokens();
        let video_self = UlyssesPlan::new(world_size, sv, vh, vhd)?;
        let audio_self = UlyssesPlan::new(world_size, sa, ah, ahd)?;
        let a2v_cross = UnequalUlyssesPlan::new(world_size, sv, sa, ah, ahd, require_divisible_heads)?;
        let v2a_cross = UnequalUlyssesPlan::new(world_size, sa, sv, ah, ahd, require_divisible_heads)?;
        Ok(Self {
            world_size,
            video_self,
            audio_self,
            a2v_cross,
            v2a_cross,
            prompt_text_tokens,
        })
    }

    #[inline]
    pub fn is_single_rank_noop(&self) -> bool {
        self.world_size == 1
    }
}

/// Exact FP32 rectangular scaled dot-product attention over `Q: [S_q, H, D]`, `K: [S_kv, H, D]`,
/// `V: [S_kv, H, D]` -> `O: [S_q, H, D]`.
#[allow(clippy::too_many_arguments)]
pub fn reference_cross_sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let expected_q = seq_q * num_heads * head_dim;
    let expected_kv = seq_kv * num_heads * head_dim;
    if q.len() != expected_q || k.len() != expected_kv || v.len() != expected_kv {
        return Err(Ltx25Error::Grid(format!(
            "reference_cross_sdpa_f32 shape mismatch: q={} (exp {expected_q}), k={} / v={} (exp {expected_kv})",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    let mut out = vec![0.0_f32; expected_q];
    if num_heads == 0 || seq_q == 0 || seq_kv == 0 {
        return Ok(out);
    }
    let eff_scale = if scale > 0.0 {
        scale
    } else {
        1.0 / (head_dim as f32).sqrt()
    };
    let row_stride = num_heads * head_dim;
    let mut scores = vec![0.0_f32; seq_kv];

    for h in 0..num_heads {
        let h_off = h * head_dim;
        for sq in 0..seq_q {
            let q_row = &q[sq * row_stride + h_off..sq * row_stride + h_off + head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for (sk, slot) in scores.iter_mut().enumerate() {
                let k_row = &k[sk * row_stride + h_off..sk * row_stride + h_off + head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let s = dot * eff_scale;
                *slot = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut denom = 0.0_f32;
            for s in &mut scores {
                let w = (*s - max_score).exp();
                *s = w;
                denom += w;
            }
            let inv_denom = 1.0 / denom;
            let o_row = &mut out[sq * row_stride + h_off..sq * row_stride + h_off + head_dim];
            for (sk, &w) in scores.iter().enumerate() {
                let p = w * inv_denom;
                let v_row = &v[sk * row_stride + h_off..sk * row_stride + h_off + head_dim];
                for d in 0..head_dim {
                    o_row[d] += p * v_row[d];
                }
            }
        }
    }
    Ok(out)
}

/// Multi-rank unequal-Q/KV Ulysses cross-attention (`f32`) with single-rank no-op fast path:
/// - `world_size == 1`: executes local rectangular SDPA directly with zero All-to-All overhead.
/// - `world_size > 1`:
///   1. `all_to_all_seq_to_heads(&plan.q_plan, q_seq_shards)` (`[S_q_r, H, D] -> [S_q, H_r, D]`)
///   2. `all_to_all_seq_to_heads(&plan.kv_plan, k_seq_shards / v_seq_shards)` (`[S_kv_r, H, D] -> [S_kv, H_r, D]`)
///   3. Local rectangular SDPA per rank over `H_r` heads
///   4. `all_to_all_heads_to_seq(&plan.q_plan, &o_heads)` (`[S_q, H_r, D] -> [S_q_r, H, D]`)
pub fn unequal_ulysses_cross_attention_f32(
    plan: &UnequalUlyssesPlan,
    q_seq_shards: &[Vec<f32>],
    k_seq_shards: &[Vec<f32>],
    v_seq_shards: &[Vec<f32>],
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    let p = plan.world_size();
    if q_seq_shards.len() != p || k_seq_shards.len() != p || v_seq_shards.len() != p {
        return Err(Ltx25Error::Grid(format!(
            "unequal_ulysses_cross_attention_f32 rank shard mismatch: world_size={p}, q={}, k={}, v={}",
            q_seq_shards.len(),
            k_seq_shards.len(),
            v_seq_shards.len()
        )));
    }
    // Single-rank no-op fast path (zero all-to-all copies).
    if plan.is_single_rank_noop() {
        return Ok(vec![reference_cross_sdpa_f32(
            &q_seq_shards[0],
            &k_seq_shards[0],
            &v_seq_shards[0],
            plan.seq_q(),
            plan.seq_kv(),
            plan.num_heads(),
            plan.head_dim(),
            scale,
        )?]);
    }

    let q_heads = all_to_all_seq_to_heads(&plan.q_plan, q_seq_shards)?;
    let k_heads = all_to_all_seq_to_heads(&plan.kv_plan, k_seq_shards)?;
    let v_heads = all_to_all_seq_to_heads(&plan.kv_plan, v_seq_shards)?;

    let mut o_heads = Vec::with_capacity(p);
    for r in 0..p {
        let h_r = plan.local_head_count(r);
        if h_r == 0 {
            o_heads.push(Vec::new());
        } else {
            o_heads.push(reference_cross_sdpa_f32(
                &q_heads[r],
                &k_heads[r],
                &v_heads[r],
                plan.seq_q(),
                plan.seq_kv(),
                h_r,
                plan.head_dim(),
                scale,
            )?);
        }
    }

    Ok(all_to_all_heads_to_seq(&plan.q_plan, &o_heads)?)
}

/// Unequal-Q/KV Ulysses cross-attention over Strassen v1 [`Tensor`]s (`[1, S_q_r, H, D]` ×
/// `[1, S_kv_r, H, D]` -> `[1, S_q_r, H, D]`) dispatching through [`strassen::nn::Attention`].
///
/// - Single-rank (`world_size == 1`) executes [`Attention::forward`] directly with
///   [`UlyssesMode::Disabled`] and zero host round-trip / All-to-All overhead.
/// - Multi-rank (`world_size > 1`) executes dual All-to-All across `q_plan` and `kv_plan`,
///   dispatches local head-sharded rectangular SDPA via `Attention::new(h_r, head_dim)`, and
///   executes the inverse `q_plan` All-to-All.
pub fn unequal_ulysses_cross_attention_tensor(
    ctx: &StepCtx,
    plan: &UnequalUlyssesPlan,
    q_seq_shards: &[Tensor],
    k_seq_shards: &[Tensor],
    v_seq_shards: &[Tensor],
    scale: Option<f32>,
) -> Result<Vec<Tensor>> {
    let p = plan.world_size();
    if q_seq_shards.len() != p || k_seq_shards.len() != p || v_seq_shards.len() != p {
        return Err(Ltx25Error::Grid(format!(
            "unequal_ulysses_cross_attention_tensor rank count mismatch: world_size={p}, q={}, k={}, v={}",
            q_seq_shards.len(),
            k_seq_shards.len(),
            v_seq_shards.len()
        )));
    }
    let build_spec = || {
        let mut s = AttnSpec::new().with_ulysses(UlyssesMode::Disabled);
        if let Some(sc) = scale {
            s = s.with_scale(sc);
        }
        s
    };

    // Single-rank zero-copy fast path directly on `strassen::v1::nn::Attention`.
    if plan.is_single_rank_noop() {
        let attn = Attention::new(plan.num_heads(), plan.head_dim());
        let out = attn.forward(
            ctx,
            &q_seq_shards[0],
            &k_seq_shards[0],
            &v_seq_shards[0],
            build_spec(),
        )?;
        return Ok(vec![out]);
    }

    let out_dtype = q_seq_shards[0].dtype();
    let q_host: Vec<Vec<f32>> = q_seq_shards
        .iter()
        .map(|t| ctx.to_host_f32(t))
        .collect::<strassen::Result<Vec<_>>>()?;
    let k_host: Vec<Vec<f32>> = k_seq_shards
        .iter()
        .map(|t| ctx.to_host_f32(t))
        .collect::<strassen::Result<Vec<_>>>()?;
    let v_host: Vec<Vec<f32>> = v_seq_shards
        .iter()
        .map(|t| ctx.to_host_f32(t))
        .collect::<strassen::Result<Vec<_>>>()?;

    let q_heads = all_to_all_seq_to_heads(&plan.q_plan, &q_host)?;
    let k_heads = all_to_all_seq_to_heads(&plan.kv_plan, &k_host)?;
    let v_heads = all_to_all_seq_to_heads(&plan.kv_plan, &v_host)?;

    let mut o_heads: Vec<Vec<f32>> = Vec::with_capacity(p);
    for r in 0..p {
        let h_r = plan.local_head_count(r);
        if h_r == 0 {
            o_heads.push(Vec::new());
            continue;
        }
        let local_o = ctx.scope(|s| {
            let upload = |data: &[f32], shape: [usize; 4]| match out_dtype {
                DType::Bf16 => s.from_host_f32_as_bf16(data, shape),
                _ => s.from_host_f32(data, shape),
            };
            let qt = upload(&q_heads[r], [1, plan.seq_q(), h_r, plan.head_dim()])?;
            let kt = upload(&k_heads[r], [1, plan.seq_kv(), h_r, plan.head_dim()])?;
            let vt = upload(&v_heads[r], [1, plan.seq_kv(), h_r, plan.head_dim()])?;
            let attn = Attention::new(h_r, plan.head_dim());
            let ot = attn.forward(s, &qt, &kt, &vt, build_spec())?;
            s.to_host_f32(&ot)
        })?;
        o_heads.push(local_o);
    }

    let o_seq = all_to_all_heads_to_seq(&plan.q_plan, &o_heads)?;
    let mut out_tensors = Vec::with_capacity(p);
    for (r, shard) in o_seq.into_iter().enumerate() {
        let shape = [1, plan.q_plan.seq_count(r), plan.num_heads(), plan.head_dim()];
        let t = match out_dtype {
            DType::Bf16 => ctx.from_host_f32_as_bf16(&shard, shape)?,
            _ => ctx.from_host_f32(&shard, shape)?,
        };
        out_tensors.push(t);
    }
    Ok(out_tensors)
}

/// Prompt cross-attention (`attn2`, `audio_attn2`) with Q sequence-sharded across ranks and
/// replicated prompt K/V (`[1, S_text, H, D]`): executes strictly local SDPA with zero cross-rank
/// communication via [`UlyssesMode::Disabled`].
pub fn replicated_kv_cross_attention_tensor(
    ctx: &StepCtx,
    q_shard: &Tensor,
    k_replicated: &Tensor,
    v_replicated: &Tensor,
    num_heads: usize,
    head_dim: usize,
    scale: Option<f32>,
) -> Result<Tensor> {
    let mut spec = AttnSpec::new().with_ulysses(UlyssesMode::Disabled);
    if let Some(sc) = scale {
        spec = spec.with_scale(sc);
    }
    let attn = Attention::new(num_heads, head_dim);
    Ok(attn.forward(ctx, q_shard, k_replicated, v_replicated, spec)?)
}

/// Convenience helper: shard a full `[S, H, D]` slice into per-rank shards under `plan`.
pub fn shard_cross_modal_sequence<T: Copy>(plan: &UlyssesPlan, full: &[T]) -> Result<Vec<Vec<T>>> {
    Ok(shard_sequence(plan, full)?)
}

/// Convenience helper: gather per-rank `[S_r, H, D]` shards back into `[S, H, D]` under `plan`.
pub fn gather_cross_modal_sequence<T: Copy>(plan: &UlyssesPlan, shards: &[Vec<T>]) -> Result<Vec<T>> {
    Ok(gather_sequence(plan, shards)?)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::model::NoopCallbacks;
    use strassen::v1::weights::WeightLoader;

    use super::*;
    use crate::{LTX25_DISTILLED_SIGMAS, LTX25_FPS};
    use crate::audio_vae::Ltx25AudioVaeConfig;
    use crate::connectors::Ltx25ConnectorsConfig;
    use crate::edits::plan_pickup;
    use crate::upsampler::Ltx25LatentUpsamplerConfig;
    use crate::video_vae::{
        Ltx25VideoScaleMode, Ltx25VideoTileConfig, Ltx25VideoVaeConfig, SpatialPaddingMode,
    };
    use crate::vocoder::Ltx25VocoderWithBweConfig;

    #[test]
    fn ancestral_euler_step_deterministic_vs_stochastic_and_seed_determinism() {
        let n = 256;
        let clean: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin()).collect();
        let velocity: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos() * 0.5).collect();
        let mut mask = vec![1.0_f32; n];
        for m in mask.iter_mut().take(32) {
            *m = 0.0; // first 32 elements hard-locked
        }
        let init: Vec<f32> = (0..n)
            .map(|i| if i < 32 { clean[i] } else { clean[i] + 0.75 * velocity[i] })
            .collect();

        // 1. eta = 0.0 matches exact deterministic rectified-flow Euler: x_next = x + (next_s - s) * v.
        let (sigma, next_sigma) = (0.909375_f64, 0.725_f64);
        let mut euler_out = init.clone();
        ancestral_euler_step(
            &mut euler_out,
            &velocity,
            &clean,
            &mask,
            sigma,
            next_sigma,
            0.0,
            Ltx25NoiseDraw::new(42, 0, 0),
        )
        .unwrap();
        let dt = (next_sigma - sigma) as f32;
        for i in 0..n {
            if i < 32 {
                assert_eq!(euler_out[i], clean[i], "locked token {i} drifted");
            } else {
                let expected = init[i] + dt * velocity[i];
                assert!(
                    (euler_out[i] - expected).abs() < 1e-5,
                    "eta=0 mismatch at {i}: got {}, expected {expected}",
                    euler_out[i]
                );
            }
        }

        // 2. eta = 1.0 introduces deterministic seeded stochasticity:
        //    - identical seed/step/stream -> bit-identical output
        //    - different seed -> different output
        //    - differs from deterministic eta = 0.0 with measurable variance
        //    - locked tokens remain bit-identical to clean
        let mut anc_a = init.clone();
        let mut anc_b = init.clone();
        let mut anc_diff_seed = init.clone();
        ancestral_euler_step(
            &mut anc_a,
            &velocity,
            &clean,
            &mask,
            sigma,
            next_sigma,
            1.0,
            Ltx25NoiseDraw::new(10_042, 0, 0),
        )
        .unwrap();
        ancestral_euler_step(
            &mut anc_b,
            &velocity,
            &clean,
            &mask,
            sigma,
            next_sigma,
            1.0,
            Ltx25NoiseDraw::new(10_042, 0, 0),
        )
        .unwrap();
        ancestral_euler_step(
            &mut anc_diff_seed,
            &velocity,
            &clean,
            &mask,
            sigma,
            next_sigma,
            1.0,
            Ltx25NoiseDraw::new(10_043, 0, 0),
        )
        .unwrap();
        assert_eq!(anc_a, anc_b, "identical seed/step/stream must be bit-identical");
        assert_ne!(anc_a[32..], anc_diff_seed[32..]);
        assert_eq!(&anc_a[..32], &clean[..32]);

        let diff_sq: f64 = anc_a[32..]
            .iter()
            .zip(euler_out[32..].iter())
            .map(|(&a, &e)| f64::from(a - e).powi(2))
            .sum::<f64>()
            / ((n - 32) as f64);
        assert!(
            diff_sq > 1e-3,
            "eta=1.0 should inject non-trivial stochastic variance vs eta=0.0 (mse={diff_sq})"
        );

        // 3. Scheduler defaults match LTX-2.5 reference (8 Stage 1 steps eta=1.0, 3 Stage 2 eta=0.0).
        let sched = Ltx25CanvasScheduler::distilled_canvas(777);
        assert_eq!(sched.stage1_steps(), 8);
        assert_eq!(sched.stage2_steps(), 3);
        assert_eq!(sched.total_steps(), 11);
        assert_eq!(sched.stage1_eta, 1.0);
        assert_eq!(sched.stage2_eta, 0.0);
        assert_eq!(sched.stage2_noise_scale(), LTX25_REFINE_SIGMAS[0]);
        assert_eq!(
            sched.stage1_step_draw(2, LTX25_VIDEO_NOISE_STREAM),
            Ltx25NoiseDraw::new(777 + LTX25_ANCESTRAL_SEED_OFFSET, 2, 0)
        );
    }

    #[test]
    fn temporal_region_mask_i2v_pickup_and_retake_sync_video_and_audio() {
        let cfg = Ltx25Config::ltx25_22b();
        let grid = Ltx25LatentGrid::from_pixels(73, 128, 128, 24.0).unwrap();
        assert_eq!((grid.latent_frames, grid.tokens_per_frame(), grid.audio_latent_frames), (10, 16, 76));

        // 1. I2V: frame 0 locked, frames 1.. editable, all audio editable, keyframe marker on frame 0.
        let i2v = TemporalRegionMask::i2v(grid);
        assert_eq!(i2v.locked_video_frames(), 1);
        assert_eq!(i2v.editable_video_frames(), 9);
        assert_eq!(i2v.locked_audio_tokens(), 0);
        assert_eq!(i2v.editable_audio_tokens(), 76);
        let kf = i2v.first_frame_keyframe_mask();
        assert!(kf[..16].iter().all(|&v| v == 1.0));
        assert!(kf[16..].iter().all(|&v| v == 0.0));
        let i2v_plan = i2v.modulation_plan(&cfg, 0.975);
        assert_eq!(i2v_plan.frame_timesteps[0], 0.0);
        assert!((i2v_plan.frame_timesteps[1] - 975.0).abs() < 1e-4);

        // 2. Pickup: 25 carried frames locked (~1.04 s) -> first 4 latent frames [0..=3] locked,
        //    later latent frames editable, and audio tokens synchronized to the same ~1.04 s seam.
        let piece = plan_pickup(120, 48).unwrap();
        assert_eq!(piece.frames, 73);
        let pickup = TemporalRegionMask::pickup(&cfg, grid, &piece);
        assert_eq!(pickup.video_frame_mask[0], 0.0);
        assert_eq!(pickup.video_frame_mask[3], 0.0);
        assert_eq!(pickup.video_frame_mask[4], 1.0);
        assert_eq!(pickup.video_frame_mask[9], 1.0);
        assert_eq!(pickup.audio_token_mask[0], 0.0);
        assert_eq!(pickup.audio_token_mask[25], 0.0);
        assert_eq!(pickup.audio_token_mask[75], 1.0);

        // 3. Retake window [1.0s, 2.0s) video-only (audio held frozen -> audio_sigma == 0.0).
        let retake_v_only = TemporalRegionMask::retake(&cfg, grid, Some((1.0, 2.0)), None);
        assert!(retake_v_only.has_editable_video());
        assert!(!retake_v_only.has_editable_audio());
        assert_eq!(retake_v_only.locked_audio_tokens(), 76);
        let plan_v_only = retake_v_only.modulation_plan(&cfg, 0.909375);
        assert!((plan_v_only.video_sigma - 909.375).abs() < 1e-3);
        assert_eq!(plan_v_only.audio_sigma, 0.0);

        // 4. Hard-lock & masked lerp invariants.
        let clean = vec![10.0, 20.0, 30.0, 40.0];
        let mut state = vec![99.0, 88.0, 77.0, 66.0];
        let m = vec![0.0, 0.0, 1.0, 0.5];
        TemporalRegionMask::apply_hard_lock_f32(&mut state, &clean, &m).unwrap();
        assert_eq!(state, vec![10.0, 20.0, 77.0, 66.0]);
        let lerped = TemporalRegionMask::masked_lerp_f32(&clean, &[0.0, 0.0, 0.0, 0.0], &m).unwrap();
        assert_eq!(lerped, vec![10.0, 20.0, 0.0, 20.0]);
    }

    #[test]
    fn two_stage_plan_geometry_and_schedule_invariants() {
        let (w_1080, h_1080) = resolve_canvas_dimensions(Ltx25Resolution::P1080, None, None);
        assert_eq!((w_1080, h_1080), (1920, 1088));
        let (w_720, h_720) = resolve_canvas_dimensions(Ltx25Resolution::P720, None, None);
        assert_eq!((w_720, h_720), (1280, 704));
        assert_eq!(snap_duration_frames(5.0, 24.0), 121);
        assert_eq!(snap_duration_frames(30.0, 24.0), 481);
        // Non-finite aspect ratio and extreme fps/NaN duration must not panic or overflow.
        assert_eq!(
            resolve_canvas_dimensions(Ltx25Resolution::P1080, Some((f64::NAN, 9.0)), None),
            (1920, 1088)
        );
        assert_eq!(
            resolve_canvas_dimensions(Ltx25Resolution::P720, Some((f64::INFINITY, 1.0)), None),
            (1280, 704)
        );
        assert_eq!(snap_duration_frames(5.0, 1e12), 481);
        assert_eq!(snap_duration_frames(f64::NAN, 24.0), 25);

        let plan = Ltx25TwoStagePlan::from_pixels(121, h_1080, w_1080, LTX25_FPS).unwrap();
        assert_eq!(plan.stage1_grid.pixel_height, 544);
        assert_eq!(plan.stage1_grid.pixel_width, 960);
        assert_eq!(plan.stage2_grid.pixel_height, 1088);
        assert_eq!(plan.stage2_grid.pixel_width, 1920);
        assert_eq!(plan.stage2_grid.latent_height, plan.stage1_grid.latent_height * 2);
        assert_eq!(plan.stage2_grid.latent_width, plan.stage1_grid.latent_width * 2);
        assert_eq!(plan.stage2_grid.latent_frames, plan.stage1_grid.latent_frames);
        assert_eq!(plan.stage2_grid.audio_latent_frames, plan.stage1_grid.audio_latent_frames);
        assert_eq!((plan.stage1_steps(), plan.stage2_steps(), plan.total_steps()), (8, 3, 11));
        assert_eq!(plan.stage1_sigmas[0], LTX25_DISTILLED_SIGMAS[0]);
        assert_eq!(plan.stage2_sigmas[0], LTX25_REFINE_SIGMAS[0]);
        assert_eq!(plan.stage2_noise_scale, LTX25_REFINE_SIGMAS[0]);

        // Reject non-64px-aligned dimensions (stage1 half-res wouldn't be 32px-aligned).
        assert!(Ltx25TwoStagePlan::from_pixels(17, 96, 128, 24.0).is_err());

        // Pack/unpack round-trips for 5D video and 4D audio latents.
        let v5: Vec<f32> = (0..(4 * 2 * 3 * 5)).map(|i| i as f32).collect();
        let v2 = pack_video_latents_5d_to_2d_f32(&v5, 4, 2, 3, 5).unwrap();
        assert_eq!(unpack_video_latents_2d_to_5d_f32(&v2, 4, 2, 3, 5).unwrap(), v5);

        let a4: Vec<f32> = (0..(3 * 5 * 4)).map(|i| (i as f32) * 0.25).collect();
        let a2 = pack_audio_latents_4d_to_2d_f32(&a4, 3, 5, 4).unwrap();
        assert_eq!(unpack_audio_latents_2d_to_4d_f32(&a2, 3, 5, 4).unwrap(), a4);
    }

    #[test]
    fn unequal_ulysses_cross_attention_single_rank_multi_rank_parity_and_validation() {
        // Strict head divisibility validation:
        assert!(Ltx25SequenceParallelConfig::new(0, 0, 32, 64).is_err());
        assert!(Ltx25SequenceParallelConfig::new(4, 4, 32, 64).is_err());
        assert!(Ltx25SequenceParallelConfig::new(3, 0, 32, 64).is_err()); // 32 % 3 != 0
        assert!(UnequalUlyssesPlan::new(3, 13, 7, 32, 64, true).is_err());
        assert!(UnequalUlyssesPlan::new(4, 0, 7, 32, 64, true).is_err());
        assert!(UnequalUlyssesPlan::new(4, 13, 0, 32, 64, true).is_err());

        // Valid LTX-2.5 SP degrees (1, 2, 4, 8) + uneven-head opt-in (3, 7):
        let cfg = Ltx25Config::ltx25_22b();
        let grid = Ltx25LatentGrid::from_pixels(25, 128, 128, 24.0).unwrap();
        for &ws in &[1_usize, 2, 4, 8] {
            let block_plan = Ltx25ShardedBlockPlan::new(&cfg, &grid, 64, ws, true).unwrap();
            assert_eq!(block_plan.is_single_rank_noop(), ws == 1);
            assert_eq!(block_plan.a2v_cross.seq_q(), grid.video_tokens());
            assert_eq!(block_plan.a2v_cross.seq_kv(), grid.audio_tokens());
            assert_eq!(block_plan.v2a_cross.seq_q(), grid.audio_tokens());
            assert_eq!(block_plan.v2a_cross.seq_kv(), grid.video_tokens());
            if ws == 1 {
                assert_eq!(block_plan.a2v_cross.all_to_all_tx_bytes(0, 2), 0);
            } else {
                assert!(block_plan.a2v_cross.all_to_all_tx_bytes(0, 2) > 0);
            }
        }

        // Exact numerical parity: S_q = 19 != S_kv = 7 (prime lengths!), H = 8, D = 16
        // across P = 1 (single-rank no-op), P = 2, P = 4 (divisible), and P = 3 (uneven heads).
        let (sq, skv, h, d) = (19, 7, 8, 16);
        let q_full = counter_gaussian_f32(sq * h * d, Ltx25NoiseDraw::new(11, 0, 0));
        let k_full = counter_gaussian_f32(skv * h * d, Ltx25NoiseDraw::new(22, 0, 0));
        let v_full = counter_gaussian_f32(skv * h * d, Ltx25NoiseDraw::new(33, 0, 0));
        let scale = 1.0 / (d as f32).sqrt();
        let ref_out = reference_cross_sdpa_f32(&q_full, &k_full, &v_full, sq, skv, h, d, scale).unwrap();

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 8 * 1024 * 1024).unwrap();

        for (ws, strict) in [(1, true), (2, true), (4, true), (3, false)] {
            let pg = ProcessGroup::simulated_cpu(ws, 0).unwrap();
            let plan = UnequalUlyssesPlan::from_process_group(&pg, sq, skv, h, d, strict).unwrap();
            let q_shards = shard_cross_modal_sequence(&plan.q_plan, &q_full).unwrap();
            let k_shards = shard_cross_modal_sequence(&plan.kv_plan, &k_full).unwrap();
            let v_shards = shard_cross_modal_sequence(&plan.kv_plan, &v_full).unwrap();

            // 1. Pure f32 path parity.
            let o_shards =
                unequal_ulysses_cross_attention_f32(&plan, &q_shards, &k_shards, &v_shards, scale)
                    .unwrap();
            let gathered = gather_cross_modal_sequence(&plan.q_plan, &o_shards).unwrap();
            let max_diff = gathered
                .iter()
                .zip(ref_out.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "unequal Ulysses f32 parity failed for world_size={ws}: max_diff={max_diff}"
            );

            // 2. Strassen v1 Tensor / Attention path parity.
            let qt_shards: Vec<Tensor> = (0..ws)
                .map(|r| {
                    ctx.from_host_f32(&q_shards[r], [1, plan.q_plan.seq_count(r), h, d])
                        .unwrap()
                })
                .collect();
            let kt_shards: Vec<Tensor> = (0..ws)
                .map(|r| {
                    ctx.from_host_f32(&k_shards[r], [1, plan.kv_plan.seq_count(r), h, d])
                        .unwrap()
                })
                .collect();
            let vt_shards: Vec<Tensor> = (0..ws)
                .map(|r| {
                    ctx.from_host_f32(&v_shards[r], [1, plan.kv_plan.seq_count(r), h, d])
                        .unwrap()
                })
                .collect();
            let ot_shards = unequal_ulysses_cross_attention_tensor(
                &ctx,
                &plan,
                &qt_shards,
                &kt_shards,
                &vt_shards,
                Some(scale),
            )
            .unwrap();
            let o_host_shards: Vec<Vec<f32>> = ot_shards
                .iter()
                .map(|t| ctx.to_host_f32(t).unwrap())
                .collect();
            let gathered_t = gather_cross_modal_sequence(&plan.q_plan, &o_host_shards).unwrap();
            let max_diff_t = gathered_t
                .iter()
                .zip(ref_out.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff_t < 1e-5,
                "unequal Ulysses Tensor parity failed for world_size={ws}: max_diff={max_diff_t}"
            );

            // 3. Replicated prompt KV local cross-attention parity (zero cross-rank comm).
            let k_rep = ctx.from_host_f32(&k_full, [1, skv, h, d]).unwrap();
            let v_rep = ctx.from_host_f32(&v_full, [1, skv, h, d]).unwrap();
            let mut rep_shards = Vec::with_capacity(ws);
            for qt in &qt_shards {
                let ot = replicated_kv_cross_attention_tensor(
                    &ctx,
                    qt,
                    &k_rep,
                    &v_rep,
                    h,
                    d,
                    Some(scale),
                )
                .unwrap();
                rep_shards.push(ctx.to_host_f32(&ot).unwrap());
            }
            let gathered_rep = gather_cross_modal_sequence(&plan.q_plan, &rep_shards).unwrap();
            let max_diff_rep = gathered_rep
                .iter()
                .zip(ref_out.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff_rep < 1e-5,
                "replicated prompt KV parity failed for world_size={ws}: max_diff={max_diff_rep}"
            );
        }
    }

    #[test]
    fn synthetic_end_to_end_two_stage_and_canvas_orchestration_smoke() {
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);

        // Tiny synthetic configs keeping exact LTX-2.5 architectural structure (1 block, small dims).
        let dit_cfg = Ltx25Config {
            num_layers: 1,
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 8,
            cross_attention_dim: 16,
            audio_in_channels: 4,
            audio_out_channels: 4,
            audio_num_attention_heads: 2,
            audio_attention_head_dim: 4,
            audio_cross_attention_dim: 8,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            ..Ltx25Config::ltx25_22b()
        };
        let mut pipeline = Ltx25Pipeline::synthetic(
            Arc::clone(&engine),
            dit_cfg.clone(),
            QuantLane::Bf16,
            101,
            false,
        )
        .unwrap()
        .with_scratch_bytes(16 * 1024 * 1024);

        let conn_cfg = Ltx25ConnectorsConfig {
            caption_channels: 4,
            text_proj_in_factor: 2,
            video_hidden_dim: 16,
            audio_hidden_dim: 8,
            video_connector_num_attention_heads: 2,
            video_connector_attention_head_dim: 8,
            video_connector_num_layers: 1,
            video_connector_num_learnable_registers: Some(4),
            audio_connector_num_attention_heads: 2,
            audio_connector_attention_head_dim: 4,
            audio_connector_num_layers: 1,
            audio_connector_num_learnable_registers: Some(4),
            ..Ltx25ConnectorsConfig::ltx25()
        };
        let mut connectors = Ltx25TextConnectors::load(conn_cfg, &loader).unwrap();

        let vae_cfg = Ltx25VideoVaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            patch_size: 2,
            patch_size_t: 1,
            block_out_channels: vec![8, 8],
            layers_per_block: vec![1, 1, 1],
            spatio_temporal_scaling: vec![true, true],
            downsample_type: vec![
                Ltx25VideoScaleMode::Spatial,
                Ltx25VideoScaleMode::Temporal,
            ],
            decoder_block_out_channels: vec![8, 8],
            decoder_layers_per_block: vec![1, 1, 1],
            decoder_spatio_temporal_scaling: vec![true, true],
            upsample_type: vec![
                Ltx25VideoScaleMode::Temporal,
                Ltx25VideoScaleMode::Spatial,
            ],
            upsample_residual: vec![true, true],
            upsample_factor: vec![2, 1],
            encoder_causal: true,
            decoder_causal: false,
            encoder_spatial_padding_mode: SpatialPaddingMode::Zeros,
            decoder_spatial_padding_mode: SpatialPaddingMode::Reflect,
            rms_norm_eps: 1e-8,
            scaling_factor: 1.0,
            tiling: Ltx25VideoTileConfig {
                enabled: false,
                tile_sample_min_height: 16,
                tile_sample_min_width: 16,
                tile_sample_stride_height: 12,
                tile_sample_stride_width: 12,
            },
        };
        let video_vae = AutoencoderKLLTX2Video::load(vae_cfg, &loader).unwrap();

        let up_cfg = Ltx25LatentUpsamplerConfig {
            in_channels: 4,
            mid_channels: 8,
            num_blocks_per_stage: 1,
            spatial_upscale_factor: 2,
            group_norm_groups: 4,
            group_norm_eps: 1e-5,
        };
        let upsampler = LTX2LatentUpsamplerModel::load(up_cfg, &loader).unwrap();

        let audio_cfg = Ltx25AudioVaeConfig {
            base_channels: 4,
            output_channels: 2,
            ch_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            in_channels: 2,
            latent_channels: 2,
            mel_bins: 8,
            ..Ltx25AudioVaeConfig::ltx25()
        };
        let audio_vae = AutoencoderKLLTX2Audio::load(audio_cfg, &loader).unwrap();

        let voc_cfg = Ltx25VocoderWithBweConfig::tiny_for_test();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let voc_manifest = voc_cfg.manifest().unwrap();
        let mut raw_voc_weights = std::collections::BTreeMap::new();
        for w in &voc_manifest.weights {
            let n = w.shape.numel().unwrap();
            let vals = if w.key.ends_with(".filter") {
                crate::mel::kaiser_sinc_filter1d(0.25, 0.3, n).unwrap()
            } else {
                vec![0.01_f32; n]
            };
            raw_voc_weights.insert(w.key.clone(), vals);
        }
        let vocoder = LTX2VocoderWithBWE::from_f32_weights(voc_cfg, &raw_voc_weights, &ctx).unwrap();

        // Build tiny 2-stage plan: 1 latent frame (pixel_frames = 1), Stage 1 = 32x32 (1x1 latent),
        // Stage 2 = 64x64 (2x2 latent), 2 Stage 1 steps + 1 Stage 2 step.
        let plan = Ltx25TwoStagePlan::for_canvas_two_stage(1, 64, 64, 24.0)
            .unwrap()
            .with_schedules(vec![1.0, 0.5, 0.0], vec![0.5, 0.0])
            .unwrap();
        let mut req = Ltx25TwoStageRequest::new(plan, 999);
        req.scratch_bytes = 16 * 1024 * 1024;

        let text_in = ctx
            .from_host_f32_as_bf16(&[0.1_f32; 4 * 8], [1, 4, 8])
            .unwrap();
        let text_mask = [true, true, false, false];
        let mut cb = NoopCallbacks::default();

        let out = run_two_stage_av(
            &mut connectors,
            &mut pipeline,
            &upsampler,
            &video_vae,
            &audio_vae,
            &vocoder,
            &text_in,
            &text_mask,
            None,
            None,
            &req,
            &mut cb,
        )
        .unwrap();
        assert_eq!(out.stage1_video_latents_5d.len(), 4);
        assert_eq!(out.upscaled_video_latents_5d.len(), 16);
        assert_eq!(out.final_video_latents_5d.len(), 16);
        assert_eq!(out.decoded_video_shape[0..3], [1, 3, 1]);
        assert!(out.decoded_video_f32.iter().all(|v| v.is_finite()));
        assert!(out.decoded_audio_waveform_f32.as_ref().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(out.audio_output_sample_rate, 48_000);
        assert_eq!(out.stage1_step_ms.len(), 2);
        assert_eq!(out.stage2_step_ms.len(), 1);

        // Also smoke-test `run_canvas_av` (same-size ancestral Stage 1 + Euler Stage 2) with a
        // retake mask locking audio completely clean.
        let canvas_grid = Ltx25LatentGrid::from_pixels(1, 32, 32, 24.0).unwrap();
        let canvas_mask =
            TemporalRegionMask::retake(&dit_cfg, canvas_grid, Some((0.0, 1.0)), None);
        let canvas_sched = Ltx25CanvasScheduler {
            stage1_sigmas: vec![1.0, 0.5, 0.0],
            stage2_sigmas: vec![0.5, 0.0],
            stage1_eta: 1.0,
            stage2_eta: 0.0,
            seed: 555,
            ancestral_seed_offset: LTX25_ANCESTRAL_SEED_OFFSET,
        };
        let clean_v = vec![0.25_f32; 4];
        let clean_a = vec![0.5_f32; 2 * canvas_grid.audio_tokens() * 2];
        let canvas_out = run_canvas_av(
            &mut connectors,
            &mut pipeline,
            &video_vae,
            &audio_vae,
            &text_in,
            &text_mask,
            &clean_v,
            Some(&clean_a),
            &canvas_mask,
            &canvas_sched,
            QuantPolicy::default(),
            AttentionPolicy::default(),
            16 * 1024 * 1024,
            &mut cb,
        )
        .unwrap();
        assert_eq!(canvas_out.video_latents_5d.len(), clean_v.len());
        assert_eq!(canvas_out.audio_latents_4d.len(), clean_a.len());
        // Audio was locked (audio_span = None) -> round-trip stays numerically anchored to clean_a!
        for (a, b) in canvas_out.audio_latents_4d.iter().zip(clean_a.iter()) {
            assert!((a - b).abs() < 1e-4, "locked audio drifted: got {a}, expected {b}");
        }

        // Regression test (Blocking Fix #3): mismatched I2V first_frame_pixels_low_res and
        // first_frame_pixels_full_res shapes must fail loudly with `Ltx25Error::Config`.
        let mut i2v_req = req.clone();
        i2v_req.i2v = true;
        // `tiny_vae_config` has spatial compression 4 (patch 2 * spatial 2), so 8x8 -> 2x2 latent,
        // which mismatches Stage 1's expected 1x1 latent shape `[1, 4, 1, 1, 1]`.
        let wrong_low_px = ctx
            .from_host_f32_as_bf16(&[0.0_f32; 3 * 8 * 8], [1, 3, 1, 8, 8])
            .unwrap();
        let err_low = run_two_stage_av(
            &mut connectors,
            &mut pipeline,
            &upsampler,
            &video_vae,
            &audio_vae,
            &vocoder,
            &text_in,
            &text_mask,
            Some(&wrong_low_px),
            None,
            &i2v_req,
            &mut cb,
        );
        assert!(
            matches!(err_low, Err(Ltx25Error::Config(_))),
            "expected Config error for mismatched low-res first frame, got {err_low:?}"
        );

        // Passing a 4x4 pixel frame (encodes to 1x1 latent) for Stage 2 full-res (expects 2x2)
        // must also return `Err(Ltx25Error::Config)`.
        let ok_low_px = ctx
            .from_host_f32_as_bf16(&[0.0_f32; 3 * 4 * 4], [1, 3, 1, 4, 4])
            .unwrap();
        let err_full = run_two_stage_av(
            &mut connectors,
            &mut pipeline,
            &upsampler,
            &video_vae,
            &audio_vae,
            &vocoder,
            &text_in,
            &text_mask,
            Some(&ok_low_px),
            Some(&ok_low_px),
            &i2v_req,
            &mut cb,
        );
        assert!(
            matches!(err_full, Err(Ltx25Error::Config(_))),
            "expected Config error for mismatched full-res first frame, got {err_full:?}"
        );

        // Matching Stage 1 (4x4 -> 1x1) and Stage 2 (8x8 -> 2x2) I2V first frames succeed cleanly.
        let i2v_out = run_two_stage_av(
            &mut connectors,
            &mut pipeline,
            &upsampler,
            &video_vae,
            &audio_vae,
            &vocoder,
            &text_in,
            &text_mask,
            Some(&ok_low_px),
            Some(&wrong_low_px),
            &i2v_req,
            &mut cb,
        )
        .unwrap();
        assert_eq!(i2v_out.final_video_latents_5d.len(), 16);
    }

    #[test]
    fn unequal_ulysses_cross_attention_tensor_preserves_bf16_dtype_and_parity() {
        let (sq, skv, h, d) = (13, 5, 8, 16);
        let q_full = counter_gaussian_f32(sq * h * d, Ltx25NoiseDraw::new(101, 0, 0));
        let k_full = counter_gaussian_f32(skv * h * d, Ltx25NoiseDraw::new(102, 0, 0));
        let v_full = counter_gaussian_f32(skv * h * d, Ltx25NoiseDraw::new(103, 0, 0));
        let scale = 1.0 / (d as f32).sqrt();
        let ref_out =
            reference_cross_sdpa_f32(&q_full, &k_full, &v_full, sq, skv, h, d, scale).unwrap();

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 8 * 1024 * 1024).unwrap();

        for ws in [1_usize, 2, 4] {
            let plan = UnequalUlyssesPlan::new(ws, sq, skv, h, d, true).unwrap();
            let q_shards = shard_cross_modal_sequence(&plan.q_plan, &q_full).unwrap();
            let k_shards = shard_cross_modal_sequence(&plan.kv_plan, &k_full).unwrap();
            let v_shards = shard_cross_modal_sequence(&plan.kv_plan, &v_full).unwrap();

            let qt_shards: Vec<Tensor> = (0..ws)
                .map(|r| {
                    ctx.from_host_f32_as_bf16(&q_shards[r], [1, plan.q_plan.seq_count(r), h, d])
                        .unwrap()
                })
                .collect();
            let kt_shards: Vec<Tensor> = (0..ws)
                .map(|r| {
                    ctx.from_host_f32_as_bf16(&k_shards[r], [1, plan.kv_plan.seq_count(r), h, d])
                        .unwrap()
                })
                .collect();
            let vt_shards: Vec<Tensor> = (0..ws)
                .map(|r| {
                    ctx.from_host_f32_as_bf16(&v_shards[r], [1, plan.kv_plan.seq_count(r), h, d])
                        .unwrap()
                })
                .collect();

            let ot_shards = unequal_ulysses_cross_attention_tensor(
                &ctx,
                &plan,
                &qt_shards,
                &kt_shards,
                &vt_shards,
                Some(scale),
            )
            .unwrap();
            assert!(ot_shards.iter().all(|t| t.dtype() == DType::Bf16));

            let host_shards: Vec<Vec<f32>> = ot_shards
                .iter()
                .map(|t| ctx.to_host_f32(t).unwrap())
                .collect();
            let gathered = gather_cross_modal_sequence(&plan.q_plan, &host_shards).unwrap();
            let max_diff = gathered
                .iter()
                .zip(ref_out.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "BF16 unequal Ulysses parity failed for ws={ws}: max_diff={max_diff}"
            );
        }
    }
}
