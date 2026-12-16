//! LTX-2.5 `canvas()` ancestral Euler scheduler (`eta = 1.0` Stage 1 / `eta = 0.0` Stage 2),
//! [`TemporalRegionMask`] (I2V / keyframe / pickup / retake), and 2-stage orchestration
//! (`Ltx25TextConnectors` -> Stage 1 low-res AV -> `LTX2LatentUpsamplerModel` 2× -> Stage 2
//! high-res refine -> `AutoencoderKLLTX2Video` + `AutoencoderKLLTX2Audio` + `LTX2VocoderWithBWE`).
//!
//! Strictly `#![forbid(unsafe_code)]`, built cleanly on `strassen::v1::*` / public `strassen`
//! APIs with exact FP32 scheduler state updates and deterministic counter-based seeded Gaussian
//! sampling matching `packages/ltx-2.5/ltx_2_5/model.py`.

use std::f64::consts::TAU;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::model::RunCallbacks;
use strassen::tensor::{DType, Tensor};
use strassen_components::fixture::splitmix64;
use strassen_media::resize::{RoundingMode, resize_lanczos3_rgb8};

use crate::audio_vae::AutoencoderKLLTX2Audio;
use crate::conditioning::{
    DFR_ANCESTRAL_STAGE2_SEED_OFFSET, DFR_EPILOGUE_ANCESTRAL_SEED_OFFSET,
    DFR_EPILOGUE_KEYFRAME_STRENGTH, Ltx25ConditioningSet, Ltx25ExtendedVideoState,
    Ltx25GeneratedKeyframeSlots, Ltx25KeyframeConditioning, Ltx25ReferenceVideoConditioning,
    Ltx25SpatialTilingPlan, dfr_conditioning_fps, dfr_resolve_canvas, dfr_trim_video_latents_5d,
};
use crate::connectors::Ltx25TextConnectors;
use crate::edits::{EditPiece, LTX25_CANVAS_MAX_FRAMES};
use crate::mel::{Ltx25MelConfig, waveform_to_log_mel_tensor};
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
    let noise = if eta > 0.0 && next_sigma > 0.0 && mask.iter().any(|&m| m > 0.0) {
        Some(counter_gaussian_f32(n, draw))
    } else {
        None
    };
    strassen_components::schedule::ancestral_euler_step(
        sample,
        velocity,
        clean,
        mask,
        sigma,
        next_sigma,
        eta,
        noise.as_deref(),
    )
    .map_err(|e| Ltx25Error::Config(e.to_string()))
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

    /// Audio-to-Video (`A2Vid`) mask: all audio tokens are hard-locked (`0.0`, forcing
    /// `audio_sigma = 0.0` verbatim per upstream `A2VidPipelineTwoStage`), while video is editable
    /// (optionally locking frame `0` when paired with `first_frame`).
    pub fn a2vid(grid: Ltx25LatentGrid, lock_first_frame: bool) -> Self {
        let base = if lock_first_frame {
            Self::i2v(grid)
        } else {
            Self::t2v(grid)
        };
        base.with_frozen_audio()
    }

    /// Freeze the entire audio modality (`audio_token_mask = 0.0`, `audio_span = None`).
    pub fn with_frozen_audio(mut self) -> Self {
        self.audio_token_mask.fill(0.0);
        self.audio_span = None;
        self
    }

    /// Mark latent frame `0` with `keyframes_abs_pos_embedding` unconditionally (matching upstream
    /// `VideoLatentTools._first_frame_keyframes_mask` used by DFR and multi-keyframe runs).
    pub fn with_first_frame_keyframe_marker(mut self, marked: bool) -> Self {
        self.mark_first_frame_keyframe = marked;
        self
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

/// Standard LTX-2.5 target resolution presets matching `packages/ltx-2.5/ltx_2_5/__init__.py`
/// plus official 4K UHD DFR (`3840×2176`, aligned to 128 px for 2-spatial-upscaling DFR).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ltx25Resolution {
    P720,
    P1080,
    P4K,
}

impl Ltx25Resolution {
    /// Native 16:9 canvas `(width, height)` (`64`-px grid for 720p/1080p, `128`-px grid for 4K DFR).
    #[inline]
    pub const fn native_wh(self) -> (u32, u32) {
        match self {
            Self::P720 => (1280, 704),
            Self::P1080 => (1920, 1088),
            Self::P4K => (3840, 2176),
        }
    }

    /// Required spatial alignment divisor in pixels (`64` for 2-stage, `128` for 4K 2-upscale DFR).
    #[inline]
    pub const fn spatial_align(self) -> u32 {
        match self {
            Self::P720 | Self::P1080 => LTX25_TWO_STAGE_SPATIAL_ALIGN,
            Self::P4K => LTX25_TWO_STAGE_SPATIAL_ALIGN * 2,
        }
    }
}

/// Resolve `(width, height)` on LTX-2.5's spatial alignment grid (`64` px for 720p/1080p, `128` px
/// for 4K DFR — exact port of `packages/ltx-2.5/ltx_2_5/__init__.py::canvas`).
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
    let align = resolution.spatial_align();
    let align_f = f64::from(align);
    let snap = |v: f64| -> u32 { (((v / align_f).round() as u32).saturating_mul(align)).max(align) };
    (snap((area * r).sqrt()), snap((area / r).sqrt()))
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

    // 5. Release Stage-2 DiT ephemeral buffers + idle streamed block VRAM pages before 3D causal
    //    Video VAE decode, then denormalize & decode final video via reactive `varena::run_adaptive`
    //    `(temporal_chunk, spatial_tile)` step-down (+ optional audio VAE -> BWE vocoder).
    debug_assert_eq!(ctx.scratch().cursor(), 0);
    pipeline.release_streamed_residency();

    let final_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &s2_out_v_packed,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    )?;

    let v_shape = [
        1,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    ];
    let final_video_latents_5d = ctx.scope(|s| {
        let v_norm_t = s.from_host_f32_as_bf16(&final_v_5d_norm, v_shape)?;
        let v_denorm_t = video_vae
            .denormalize_latents(s, &v_norm_t)
            .map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
        s.to_host_f32(&v_denorm_t)
    })?;

    let (decoded_video_shape, decoded_video_f32) = video_vae
        .decode_denormalized_host_f32_adaptive(
            &ctx,
            &final_video_latents_5d,
            v_shape,
            DType::Bf16,
            None,
        )?;

    let (final_audio_latents_4d, decoded_audio_shape, decoded_audio_waveform_f32) =
        ctx.scope(|s| {
            let a_packed_t =
                s.from_host_f32(&s2_out_a_packed, [1, s2_grid.audio_tokens(), a_c_packed])?;
            let a_denorm_packed = audio_vae
                .denormalize_packed(s, &a_packed_t)
                .map_err(|e| match e {
                    Ltx25Error::Dit(se) => se,
                    other => strassen::Error::Config(other.to_string()),
                })?;
            let a_denorm_packed_host = s.to_host_f32(&a_denorm_packed)?;
            let a_denorm_4d_host = unpack_audio_latents_2d_to_4d_f32(
                &a_denorm_packed_host,
                a_c,
                s2_grid.audio_tokens(),
                a_m,
            )
            .map_err(|e| strassen::Error::Config(e.to_string()))?;

            let (audio_shape, audio_wav) = if req.decode_audio {
                let a_4d_t =
                    s.from_host_f32(&a_denorm_4d_host, [1, a_c, s2_grid.audio_tokens(), a_m])?;
                let mel_t = audio_vae.decode(s, &a_4d_t).map_err(|e| match e {
                    Ltx25Error::Dit(se) => se,
                    other => strassen::Error::Config(other.to_string()),
                })?;
                let wav_t = vocoder.forward(s, &mel_t).map_err(|e| match e {
                    Ltx25Error::Dit(se) => se,
                    other => strassen::Error::Config(other.to_string()),
                })?;
                let w_shape = [wav_t.dim(0)?, wav_t.dim(1)?, wav_t.dim(2)?];
                let w_host = s.to_host_f32(&wav_t)?;
                (Some(w_shape), Some(w_host))
            } else {
                (None, None)
            };

            Ok((a_denorm_4d_host, audio_shape, audio_wav))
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

// ============================================================================
// Extended Multi-Keyframe / A2Vid / IC-LoRA / DFR 4K Orchestration
// ============================================================================

/// One image keyframe conditioning input (`last_frame`, `first_frame`, or arbitrary
/// `(frame_idx, image, strength)`), matching upstream `ImageConditioningInput` (`ImageReplace` vs
/// `ImageGuide`).
#[derive(Debug)]
pub struct Ltx25KeyframePixelInput<'a> {
    /// Zero-based pixel-frame index on the decoded video timeline.
    pub frame_idx: i32,
    /// Conditioning strength in `[0.0, 1.0]` (`1.0` = clean/locked).
    pub strength: f32,
    /// When `true` (`ImageReplace`), injects into the target latent slot at `frame_idx == 0` or
    /// `1 + 8*k`. When `false` (`ImageGuide` / `VideoConditionByKeyframeIndex`, e.g. `last_frame`),
    /// appends clean keyframe tokens to the sequence.
    pub replace_in_place: bool,
    /// Stage-1 resolution pixel tensor `[1, 3, 1, H_s1, W_s1]` in `[-1, 1]`.
    pub pixels_stage1: &'a Tensor,
    /// Optional Stage-2 resolution pixel tensor `[1, 3, 1, H_s2, W_s2]` in `[-1, 1]`.
    pub pixels_stage2: Option<&'a Tensor>,
    /// Optional 4K DFR spatial-epilogue pixel tensor `[1, 3, 1, H_epi, W_epi]` in `[-1, 1]`.
    pub pixels_epilogue: Option<&'a Tensor>,
}

/// Source audio conditioning for `A2Vid` (`A2VidPipelineTwoStage`).
#[derive(Debug)]
pub struct Ltx25AudioInput<'a> {
    /// Planar F32 waveform `[channels * samples]` in `[-1.0, 1.0]`.
    pub waveform_planar: &'a [f32],
    pub channels: usize,
    pub sample_rate: u32,
    /// When `true` (verbatim `A2VidPipelineTwoStage`), audio remains frozen in Stage 2 and the
    /// output ships the original source waveform rather than a lossy VAE decode.
    pub freeze_in_stage2: bool,
}

/// Reference / control video conditioning for IC-LoRA (`ICLoraPipeline`).
#[derive(Debug)]
pub struct Ltx25ReferenceVideoInput<'a> {
    /// Stage-1 reference pixel tensor `[1, 3, F_ref, H_ref1, W_ref1]` in `[-1, 1]`.
    pub pixels_stage1: &'a Tensor,
    /// Optional Stage-2 reference pixel tensor `[1, 3, F_ref, H_ref2, W_ref2]` in `[-1, 1]`.
    pub pixels_stage2: Option<&'a Tensor>,
    /// Spatial target/reference ratio (`reference_downscale_factor`, default `1`).
    pub downscale_factor: u32,
    /// Temporal target/reference ratio (`reference_temporal_scale_factor`, default `1`).
    pub temporal_scale_factor: u32,
    /// Conditioning strength in `[0.0, 1.0]` (default `1.0`).
    pub strength: f32,
    /// Self-attention cross weight in `[0.0, 1.0]` (default `1.0`).
    pub attention_strength: f32,
    /// Whether Stage 2 also attaches the reference video and keeps IC-LoRA active (default `false`
    /// per verbatim `DEFAULT_IC_LORA_STAGES`).
    pub apply_stage2_ic_lora: bool,
    /// Optional LoRA set to swap onto the transformer for Stage 2 (e.g. bare user LoRAs without
    /// the Stage-1 IC-LoRA when `apply_stage2_ic_lora == false`).
    pub stage2_loras: Option<Arc<LoraSet>>,
}

/// Extended conditioning inputs for [`run_two_stage_av_extended`] and [`run_dfr_av`].
#[derive(Debug, Default)]
pub struct Ltx25ExtendedInputs<'a> {
    pub first_frame_low_res: Option<&'a Tensor>,
    pub first_frame_full_res: Option<&'a Tensor>,
    /// Optional 4K DFR spatial-epilogue first-frame tensor `[1, 3, 1, H_4k, W_4k]` in `[-1, 1]`.
    pub first_frame_epilogue: Option<&'a Tensor>,
    pub keyframes: Vec<Ltx25KeyframePixelInput<'a>>,
    pub audio_input: Option<Ltx25AudioInput<'a>>,
    pub reference_video: Option<Ltx25ReferenceVideoInput<'a>>,
}

fn encode_audio_input_packed(
    ctx: &StepCtx,
    audio_vae: &AutoencoderKLLTX2Audio,
    audio_in: &Ltx25AudioInput<'_>,
    target_audio_frames: usize,
    a_c_packed: usize,
) -> Result<Vec<f32>> {
    let (enc_frames, enc_host) = ctx.scope(|s| -> strassen::Result<Result<(usize, Vec<f32>)>> {
        let mel_t = match waveform_to_log_mel_tensor(
            s,
            audio_in.waveform_planar,
            audio_in.channels,
            audio_in.sample_rate,
            &Ltx25MelConfig::ltx25(),
        ) {
            Ok(t) => t,
            Err(e) => return Ok(Err(e)),
        };
        let enc = match audio_vae.encode_mode_normalized(s, &mel_t) {
            Ok(t) => t,
            Err(e) => return Ok(Err(e)),
        };
        let frames = enc.dim(1)?;
        let cols = enc.dim(2)?;
        if cols != a_c_packed {
            return Ok(Err(Ltx25Error::Config(format!(
                "encoded audio packed dim ({cols}) != transformer audio_in_channels ({a_c_packed})"
            ))));
        }
        Ok(Ok((frames, s.to_host_f32(&enc)?)))
    })??;
    // Conform to `target_audio_frames` (truncate or zero-pad, matching `_conform_latent_length`).
    let mut out = vec![0.0_f32; target_audio_frames * a_c_packed];
    let copy_frames = enc_frames.min(target_audio_frames);
    let copy_elems = copy_frames * a_c_packed;
    out[..copy_elems].copy_from_slice(&enc_host[..copy_elems]);
    Ok(out)
}

fn trim_source_audio_stereo_f32(
    audio_in: &Ltx25AudioInput<'_>,
    num_frames: u32,
    fps: f64,
) -> (Vec<f32>, [usize; 3], u32) {
    let in_ch = audio_in.channels.max(1);
    let total_samples = audio_in.waveform_planar.len() / in_ch;
    let video_secs = f64::from(num_frames) / fps.max(1.0);
    let target_samples = ((video_secs * f64::from(audio_in.sample_rate)).round() as usize)
        .min(total_samples)
        .max(1);
    let copy_len = target_samples.min(total_samples);
    let mut stereo = vec![0.0_f32; 2 * target_samples];
    let ch0 = &audio_in.waveform_planar[..copy_len];
    stereo[..copy_len].copy_from_slice(ch0);
    if in_ch >= 2 && total_samples + copy_len <= audio_in.waveform_planar.len() {
        let ch1 = &audio_in.waveform_planar[total_samples..total_samples + copy_len];
        stereo[target_samples..target_samples + copy_len].copy_from_slice(ch1);
    } else {
        stereo[target_samples..target_samples + copy_len].copy_from_slice(ch0);
    }
    (stereo, [1, 2, target_samples], audio_in.sample_rate)
}

fn trim_decoded_audio_stereo_f32(
    wav: &[f32],
    shape: [usize; 3],
    sample_rate: u32,
    num_frames: u32,
    fps: f64,
) -> (Vec<f32>, [usize; 3]) {
    let channels = shape[1].max(1);
    let samples = shape[2];
    let max_samples = ((f64::from(num_frames) / fps.max(1.0)) * f64::from(sample_rate)).round() as usize;
    if max_samples == 0 || max_samples >= samples {
        return (wav.to_vec(), shape);
    }
    let mut out = vec![0.0_f32; channels * max_samples];
    for c in 0..channels {
        let src = c * samples;
        let dst = c * max_samples;
        if src + max_samples <= wav.len() {
            out[dst..dst + max_samples].copy_from_slice(&wav[src..src + max_samples]);
        }
    }
    (out, [shape[0], channels, max_samples])
}

#[allow(clippy::too_many_arguments)]
fn encode_and_apply_keyframes(
    ctx: &StepCtx,
    video_vae: &AutoencoderKLLTX2Video,
    grid: Ltx25LatentGrid,
    v_c: usize,
    mask: &mut TemporalRegionMask,
    clean_v_packed: &mut [f32],
    cond: &mut Ltx25ConditioningSet,
    keyframes: &[Ltx25KeyframePixelInput<'_>],
    stage_selector: u8, // 1 = stage1, 2 = stage2, 3 = epilogue
) -> Result<()> {
    let tpf_elems = grid.tokens_per_frame() * v_c;
    let expected_shape = [1, v_c, 1, grid.latent_height, grid.latent_width];
    for kf in keyframes {
        let pixels = match stage_selector {
            1 => Some(kf.pixels_stage1),
            2 => kf.pixels_stage2,
            _ => kf.pixels_epilogue,
        };
        let Some(px) = pixels else {
            continue;
        };
        let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let encoded = match video_vae.encode(s, px, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            if encoded.shape() != expected_shape {
                return Ok(Err(Ltx25Error::Config(format!(
                    "keyframe frame_idx={} encoded shape {:?} != expected {expected_shape:?}",
                    kf.frame_idx,
                    encoded.shape()
                ))));
            }
            Ok(Ok(s.to_host_f32(&encoded)?))
        })??;

        if kf.replace_in_place {
            if kf.frame_idx < 0
                || (kf.frame_idx > 0
                    && !((kf.frame_idx - 1) as u32).is_multiple_of(LTX25_VAE_TEMPORAL_STRIDE))
            {
                return Err(Ltx25Error::Config(format!(
                    "ImageReplace frame_idx={} must be 0 or 1 + {}*k",
                    kf.frame_idx, LTX25_VAE_TEMPORAL_STRIDE
                )));
            }
            let latent_idx = if kf.frame_idx == 0 {
                0usize
            } else {
                1 + ((kf.frame_idx - 1) as usize) / (LTX25_VAE_TEMPORAL_STRIDE as usize)
            };
            if latent_idx >= grid.latent_frames {
                return Err(Ltx25Error::Grid(format!(
                    "ImageReplace frame_idx={} (latent {latent_idx}) exceeds latent_frames {}",
                    kf.frame_idx, grid.latent_frames
                )));
            }
            let packed = pack_video_latents_5d_to_2d_f32(
                &enc_f32,
                v_c,
                1,
                grid.latent_height,
                grid.latent_width,
            )?;
            let start = latent_idx * tpf_elems;
            clean_v_packed[start..start + tpf_elems].copy_from_slice(&packed);
            mask.video_frame_mask[latent_idx] = (1.0 - kf.strength).clamp(0.0, 1.0);
            if latent_idx == 0 {
                mask.mark_first_frame_keyframe = true;
            }
        } else {
            cond.keyframes.push(Ltx25KeyframeConditioning::single_frame(
                enc_f32,
                grid.latent_height,
                grid.latent_width,
                kf.frame_idx,
                kf.strength,
            )?);
        }
    }
    Ok(())
}

fn encode_reference_video_conditioning(
    ctx: &StepCtx,
    video_vae: &AutoencoderKLLTX2Video,
    pixels: &Tensor,
    rv: &Ltx25ReferenceVideoInput<'_>,
) -> Result<Ltx25ReferenceVideoConditioning> {
    type RefVideoEncoded = (usize, usize, usize, Vec<f32>);
    let (f_lat, h_lat, w_lat, enc_f32) =
        ctx.scope(|s| -> strassen::Result<Result<RefVideoEncoded>> {
            let encoded = match video_vae.encode(s, pixels, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            let f = encoded.dim(2)?;
            let h = encoded.dim(3)?;
            let w = encoded.dim(4)?;
            Ok(Ok((f, h, w, s.to_host_f32(&encoded)?)))
        })??;
    Ltx25ReferenceVideoConditioning::new(
        enc_f32,
        f_lat,
        h_lat,
        w_lat,
        rv.downscale_factor,
        rv.temporal_scale_factor,
        rv.strength,
        rv.attention_strength,
    )
}

#[allow(clippy::too_many_arguments)]
fn upsample_video_5d_normalized(
    ctx: &StepCtx,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    norm_5d: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    type UpsampledTriple = (Vec<f32>, Vec<f32>, Vec<f32>);
    ctx.scope(|s| -> strassen::Result<Result<UpsampledTriple>> {
        let in_t = s.from_host_f32_as_bf16(norm_5d, [1, channels, frames, height, width])?;
        let denorm_t = match video_vae.denormalize_latents(s, &in_t) {
            Ok(t) => t,
            Err(e) => return Ok(Err(e)),
        };
        let in_denorm = s.to_host_f32(&denorm_t)?;
        let up_denorm_t = match upsampler.upsample_latents(s, &denorm_t, false, None) {
            Ok(t) => t,
            Err(e) => return Ok(Err(e)),
        };
        let up_denorm = s.to_host_f32(&up_denorm_t)?;
        let up_norm_t = match video_vae.normalize_latents(s, &up_denorm_t) {
            Ok(t) => t,
            Err(e) => return Ok(Err(e)),
        };
        let up_norm = s.to_host_f32(&up_norm_t)?;
        Ok(Ok((in_denorm, up_denorm, up_norm)))
    })?
}

fn rebuild_dfr_carry_plane_lanczos_x2(
    ctx: &StepCtx,
    video_vae: &AutoencoderKLLTX2Video,
    plane_norm_5d: &[f32],
    channels: usize,
    h_lat: usize,
    w_lat: usize,
) -> Result<Vec<f32>> {
    // Verbatim `dfr_stages.py:753-793`: decode single-frame plane, quantize to RGB8, stretch 2x
    // with Lanczos-3 (TiesToEven matching Pillow LANCZOS), convert to [-1, 1], and re-encode.
    let (px_shape, px_f32) = {
        let denorm_host = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let norm_t = s.from_host_f32_as_bf16(plane_norm_5d, [1, channels, 1, h_lat, w_lat])?;
            let denorm_t = match video_vae.denormalize_latents(s, &norm_t) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            Ok(Ok(s.to_host_f32(&denorm_t)?))
        })??;
        video_vae.decode_denormalized_host_f32_adaptive(
            ctx,
            &denorm_host,
            [1, channels, 1, h_lat, w_lat],
            DType::Bf16,
            None,
        )?
    };
    let h_px = px_shape[3];
    let w_px = px_shape[4];

    let hw = h_px * w_px;
    let mut rgb8 = Vec::with_capacity(hw * 3);
    for idx in 0..hw {
        for ch in 0..3 {
            let v = px_f32[ch * hw + idx];
            let u = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb8.push(u);
        }
    }
    let dst_w = w_px * 2;
    let dst_h = h_px * 2;
    let rgb2x = resize_lanczos3_rgb8(&rgb8, w_px, h_px, dst_w, dst_h, RoundingMode::TiesToEven)?;
    let dst_hw = dst_w * dst_h;
    let mut ncthw = vec![0.0_f32; 3 * dst_hw];
    for idx in 0..dst_hw {
        let src = idx * 3;
        ncthw[idx] = f32::from(rgb2x[src]) / 127.5 - 1.0;
        ncthw[dst_hw + idx] = f32::from(rgb2x[src + 1]) / 127.5 - 1.0;
        ncthw[2 * dst_hw + idx] = f32::from(rgb2x[src + 2]) / 127.5 - 1.0;
    }

    ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
        let px_t = if s.engine().is_cuda() {
            s.from_host_f32_as_bf16(&ncthw, [1, 3, 1, dst_h, dst_w])?
        } else {
            s.from_host_f32(&ncthw, [1, 3, 1, dst_h, dst_w])?
        };
        let enc = match video_vae.encode(s, &px_t, None) {
            Ok(t) => t,
            Err(e) => return Ok(Err(e)),
        };
        Ok(Ok(s.to_host_f32(&enc)?))
    })?
}

fn slice_5d_single_frame(
    latents_5d: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    frame_idx: usize,
) -> Vec<f32> {
    let hw = height * width;
    let mut out = vec![0.0_f32; channels * hw];
    for c in 0..channels {
        let src = (c * frames + frame_idx) * hw;
        let dst = c * hw;
        out[dst..dst + hw].copy_from_slice(&latents_5d[src..src + hw]);
    }
    out
}

/// Upsample `num_keyframes` independent single-frame keyframe planes (`[1, C, K, H, W]`)
/// one plane at a time (`frames = 1`) through `LTX2LatentUpsamplerModel` so its temporal-3
/// `Conv3d(3, 3, 3)` layers never smear unrelated keyframes across time.
#[allow(clippy::too_many_arguments)]
fn upsample_independent_keyframes_5d_normalized(
    ctx: &StepCtx,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    kf_norm_5d: &[f32],
    channels: usize,
    num_keyframes: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let out_h = height * 2;
    let out_w = width * 2;
    let out_hw = out_h * out_w;
    let mut packed = vec![0.0_f32; channels * num_keyframes * out_hw];
    for k_idx in 0..num_keyframes {
        let plane = slice_5d_single_frame(kf_norm_5d, channels, num_keyframes, height, width, k_idx);
        let (_, _, up_plane) = upsample_video_5d_normalized(
            ctx,
            upsampler,
            video_vae,
            &plane,
            channels,
            1,
            height,
            width,
        )?;
        for c in 0..channels {
            let src = c * out_hw;
            let dst = (c * num_keyframes + k_idx) * out_hw;
            packed[dst..dst + out_hw].copy_from_slice(&up_plane[src..src + out_hw]);
        }
    }
    Ok(packed)
}

/// Extended 2-stage LTX-2.5 Audio+Video pipeline supporting `first_frame`, `last_frame` +
/// arbitrary multi-keyframe conditioning, `A2Vid` (Audio-to-Video with frozen source audio),
/// and `IC-LoRA` reference video conditioning.
#[allow(clippy::too_many_arguments)]
pub fn run_two_stage_av_extended(
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    text_encoder_hidden_states: &Tensor,
    text_attention_mask: &[bool],
    inputs: &Ltx25ExtendedInputs<'_>,
    req: &Ltx25TwoStageRequest,
    cb: &mut dyn RunCallbacks,
) -> Result<Ltx25TwoStageOutput> {
    // Fast path: when no extended conditioning is present, delegate directly to `run_two_stage_av`.
    if inputs.keyframes.is_empty()
        && inputs.audio_input.is_none()
        && inputs.reference_video.is_none()
    {
        return run_two_stage_av(
            connectors,
            pipeline,
            upsampler,
            video_vae,
            audio_vae,
            vocoder,
            text_encoder_hidden_states,
            text_attention_mask,
            inputs.first_frame_low_res,
            inputs.first_frame_full_res,
            req,
            cb,
        );
    }

    req.plan.validate()?;
    let engine = Arc::clone(pipeline.engine());
    let mut ctx = StepCtx::with_engine(engine, req.scratch_bytes)?
        .with_quant_policy(req.quant_policy.clone())
        .with_attn_policy(req.attn_policy.clone())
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
    let has_a2vid = inputs.audio_input.is_some();
    let freeze_stage2_audio = inputs
        .audio_input
        .as_ref()
        .is_some_and(|a| a.freeze_in_stage2);
    let mut s1_mask = if req.i2v {
        TemporalRegionMask::i2v(s1_grid)
    } else {
        TemporalRegionMask::t2v(s1_grid).with_first_frame_keyframe_marker(true)
    };
    let mut s2_mask = if req.i2v {
        TemporalRegionMask::i2v(s2_grid)
    } else {
        TemporalRegionMask::t2v(s2_grid).with_first_frame_keyframe_marker(true)
    };
    if has_a2vid {
        s1_mask = s1_mask.with_frozen_audio();
    }
    if freeze_stage2_audio {
        s2_mask = s2_mask.with_frozen_audio();
    }

    // Encode optional A2Vid source audio once (shared across Stage 1 and Stage 2).
    let s1_clean_a = if let Some(ref audio_in) = inputs.audio_input {
        encode_audio_input_packed(&ctx, audio_vae, audio_in, s1_grid.audio_tokens(), a_c_packed)?
    } else {
        vec![0.0_f32; s1_grid.audio_tokens() * a_c_packed]
    };

    // Prepare Stage 1 video clean latent + first_frame + keyframes + IC-LoRA reference video.
    let mut s1_clean_v = vec![0.0_f32; s1_grid.video_tokens() * v_c];
    if req.i2v
        && let Some(ff_low) = inputs.first_frame_low_res
    {
        let expected_s1_shape = [1, v_c, 1, s1_grid.latent_height, s1_grid.latent_width];
        let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let encoded = match video_vae.encode(s, ff_low, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            if encoded.shape() != expected_s1_shape {
                return Ok(Err(Ltx25Error::Config(format!(
                    "first_frame_low_res encoded shape {:?} != {expected_s1_shape:?}",
                    encoded.shape()
                ))));
            }
            Ok(Ok(s.to_host_f32(&encoded)?))
        })??;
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

    let mut s1_cond = Ltx25ConditioningSet::default();
    encode_and_apply_keyframes(
        &ctx,
        video_vae,
        s1_grid,
        v_c,
        &mut s1_mask,
        &mut s1_clean_v,
        &mut s1_cond,
        &inputs.keyframes,
        1,
    )?;
    if let Some(ref rv) = inputs.reference_video {
        s1_cond.reference_videos.push(encode_reference_video_conditioning(
            &ctx,
            video_vae,
            rv.pixels_stage1,
            rv,
        )?);
    }

    let s1_video_state = Ltx25ExtendedVideoState::build(
        &cfg,
        &s1_mask,
        &s1_clean_v,
        None,
        &s1_cond,
        1.0,
        req.seed,
        0,
        s1_grid.fps,
    )?;
    let s1_a_ch_mask = s1_mask.audio_channel_mask(a_c_packed);
    let s1_init_a = noised_masked_f32(
        &s1_clean_a,
        &s1_a_ch_mask,
        if has_a2vid { 0.0 } else { 1.0 },
        Ltx25NoiseDraw::new(req.seed, 0, LTX25_AUDIO_NOISE_STREAM),
    )?;

    // Stage 1 denoising.
    let (s1_out_v_packed, s1_out_a_packed, _, stage1_step_ms, _) = pipeline.denoise_conditioned(
        &s1_video_state,
        &s1_mask.audio_token_mask,
        &s1_clean_a,
        &s1_init_a,
        &text_v_f32,
        &text_a_f32,
        text_tokens,
        &req.plan.stage1_sigmas,
        req.plan.stage1_eta,
        req.seed,
        0,
        LTX25_ANCESTRAL_SEED_OFFSET,
        None,
        req.quant_policy.clone(),
        req.attn_policy.clone(),
        cb,
    )?;

    // 2x spatial latent upsample Stage 1 -> Stage 2.
    let s1_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &s1_out_v_packed,
        v_c,
        s1_grid.latent_frames,
        s1_grid.latent_height,
        s1_grid.latent_width,
    )?;
    let (stage1_video_latents_5d, upscaled_video_latents_5d, up_norm_5d) =
        upsample_video_5d_normalized(
            &ctx,
            upsampler,
            video_vae,
            &s1_v_5d_norm,
            v_c,
            s1_grid.latent_frames,
            s1_grid.latent_height,
            s1_grid.latent_width,
        )?;
    let mut s2_clean_v = pack_video_latents_5d_to_2d_f32(
        &up_norm_5d,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    )?;

    if req.i2v
        && let Some(ff_full) = inputs.first_frame_full_res
    {
        let expected_s2_shape = [1, v_c, 1, s2_grid.latent_height, s2_grid.latent_width];
        let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let encoded = match video_vae.encode(s, ff_full, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            if encoded.shape() != expected_s2_shape {
                return Ok(Err(Ltx25Error::Config(format!(
                    "first_frame_full_res encoded shape {:?} != {expected_s2_shape:?}",
                    encoded.shape()
                ))));
            }
            Ok(Ok(s.to_host_f32(&encoded)?))
        })??;
        let packed_f0 = pack_video_latents_5d_to_2d_f32(
            &enc_f32,
            v_c,
            1,
            s2_grid.latent_height,
            s2_grid.latent_width,
        )?;
        let tpf_elems = s2_grid.tokens_per_frame() * v_c;
        s2_clean_v[..tpf_elems].copy_from_slice(&packed_f0);
    }

    let mut s2_cond = Ltx25ConditioningSet::default();
    encode_and_apply_keyframes(
        &ctx,
        video_vae,
        s2_grid,
        v_c,
        &mut s2_mask,
        &mut s2_clean_v,
        &mut s2_cond,
        &inputs.keyframes,
        2,
    )?;
    let saved_loras = Arc::clone(pipeline.loras());
    if let Some(ref rv) = inputs.reference_video
        && let Some(ref s2_loras) = rv.stage2_loras
    {
        pipeline.set_loras(Arc::clone(s2_loras));
    }
    let s2_res = (|| -> Result<_> {
        if let Some(ref rv) = inputs.reference_video
            && rv.apply_stage2_ic_lora
            && let Some(px2) = rv.pixels_stage2
        {
            s2_cond
                .reference_videos
                .push(encode_reference_video_conditioning(&ctx, video_vae, px2, rv)?);
        }

        let s2_video_state = Ltx25ExtendedVideoState::build(
            &cfg,
            &s2_mask,
            &s2_clean_v,
            None,
            &s2_cond,
            req.plan.stage2_noise_scale,
            req.seed,
            1,
            s2_grid.fps,
        )?;
        let s2_a_ch_mask = s2_mask.audio_channel_mask(a_c_packed);
        let s2_init_a = noised_masked_f32(
            &s1_out_a_packed,
            &s2_a_ch_mask,
            if freeze_stage2_audio {
                0.0
            } else {
                req.plan.stage2_noise_scale
            },
            Ltx25NoiseDraw::new(req.seed, 1, LTX25_AUDIO_NOISE_STREAM),
        )?;

        pipeline.denoise_conditioned(
            &s2_video_state,
            &s2_mask.audio_token_mask,
            &s1_out_a_packed,
            &s2_init_a,
            &text_v_f32,
            &text_a_f32,
            text_tokens,
            &req.plan.stage2_sigmas,
            req.plan.stage2_eta,
            req.seed,
            req.plan.stage1_steps(),
            LTX25_ANCESTRAL_SEED_OFFSET,
            None,
            req.quant_policy.clone(),
            req.attn_policy.clone(),
            cb,
        )
    })();
    pipeline.set_loras(saved_loras);
    let (s2_out_v_packed, s2_out_a_packed, _, stage2_step_ms, _) = s2_res?;

    // Release DiT streamed residency before reactive adaptive 3D causal Video VAE decode.
    pipeline.release_streamed_residency();

    let final_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &s2_out_v_packed,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    )?;

    let v_shape = [
        1,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    ];
    let final_video_latents_5d = ctx.scope(|s| {
        let v_norm_t = s.from_host_f32_as_bf16(&final_v_5d_norm, v_shape)?;
        let v_denorm_t = video_vae
            .denormalize_latents(s, &v_norm_t)
            .map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
        s.to_host_f32(&v_denorm_t)
    })?;
    let (decoded_video_shape, decoded_video_f32) = video_vae
        .decode_denormalized_host_f32_adaptive(
            &ctx,
            &final_video_latents_5d,
            v_shape,
            DType::Bf16,
            None,
        )?;

    let keep_source_audio = inputs.audio_input.as_ref().is_some_and(|a| a.freeze_in_stage2);
    let (
        final_audio_latents_4d,
        decoded_audio_shape,
        decoded_audio_waveform_f32,
        audio_output_sample_rate,
    ) = ctx.scope(|s| {
        let a_packed_t =
            s.from_host_f32(&s2_out_a_packed, [1, s2_grid.audio_tokens(), a_c_packed])?;
        let a_denorm_packed = audio_vae
            .denormalize_packed(s, &a_packed_t)
            .map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
        let a_denorm_packed_host = s.to_host_f32(&a_denorm_packed)?;
        let a_denorm_4d_host = unpack_audio_latents_2d_to_4d_f32(
            &a_denorm_packed_host,
            a_c,
            s2_grid.audio_tokens(),
            a_m,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let (audio_shape, audio_wav, out_sr) = if !req.decode_audio {
            (None, None, vocoder.config().output_sampling_rate)
        } else if keep_source_audio
            && let Some(ref audio_in) = inputs.audio_input
        {
            // Verbatim `A2VidPipelineTwoStage` line 497: ship original source waveform!
            let (wav, shp, sr) =
                trim_source_audio_stereo_f32(audio_in, s2_grid.pixel_frames, s2_grid.fps);
            (Some(shp), Some(wav), sr)
        } else {
            let a_4d_t = s.from_host_f32(&a_denorm_4d_host, [1, a_c, s2_grid.audio_tokens(), a_m])?;
            let mel_t = audio_vae.decode(s, &a_4d_t).map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            let wav_t = vocoder.forward(s, &mel_t).map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            let w_shape = [wav_t.dim(0)?, wav_t.dim(1)?, wav_t.dim(2)?];
            let w_host = s.to_host_f32(&wav_t)?;
            (Some(w_shape), Some(w_host), vocoder.config().output_sampling_rate)
        };

        Ok((a_denorm_4d_host, audio_shape, audio_wav, out_sr))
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
        audio_output_sample_rate,
        stage1_step_ms,
        stage2_step_ms,
    })
}

/// Request parameters for verbatim upstream [`run_dfr_av`] (`DFRPipeline`).
#[derive(Debug, Clone)]
pub struct Ltx25DfrRequest {
    pub requested_frames: u32,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// `1` = Stage 1 at `H/2` + Stage 2 detailing at `H`;
    /// `2` = Stage 1 at `H/4` + Stage 2 detailing at `H/2` + 4K UHD spatial epilogue at `H`.
    pub spatial_upscalings: u32,
    pub seed: u64,
    pub i2v: bool,
    pub decode_audio: bool,
    pub stage1_sigmas: Vec<f64>,
    pub stage2_sigmas: Vec<f64>,
    /// `reference_downscale_factor` declared by the detailing IC-LoRA (default `2`).
    pub detailing_downscale_factor: u32,
    /// Stage-2 / epilogue LoRA set (`user_loras + detailing_lora @ strength 0.5`).
    /// When `None`, reuses the pipeline's current LoRA set.
    pub detailing_loras: Option<Arc<LoraSet>>,
    pub quant_policy: QuantPolicy,
    pub attn_policy: AttentionPolicy,
    pub scratch_bytes: usize,
}

impl Ltx25DfrRequest {
    pub fn new(requested_frames: u32, width: u32, height: u32, fps: f64, seed: u64) -> Self {
        let spatial_upscalings = if width > 1920 || height > 1088 { 2 } else { 1 };
        Self {
            requested_frames,
            width,
            height,
            fps,
            spatial_upscalings,
            seed,
            i2v: false,
            decode_audio: true,
            stage1_sigmas: build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1),
            stage2_sigmas: build_ltx25_schedule(&Ltx25ScheduleKind::DistilledRefine),
            detailing_downscale_factor: 2,
            detailing_loras: None,
            quant_policy: QuantPolicy::default(),
            attn_policy: AttentionPolicy::default(),
            scratch_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Execute verbatim upstream `DFRPipeline` (`dfr_pipeline.py` + `dfr_stages.py`):
/// 1. Resolve padded DFR canvas & segment keyframe positions `[S, 2S, ..., N' - 1]` (`S ∈ {24, 32}`).
/// 2. Stage 1 (`H / 2^spatial_upscalings`, user LoRAs): denoise video + `VideoGeneratedKeyframeSlots`
///    + audio (or frozen A2Vid audio). Save Stage-1 audio as shipped audio.
/// 3. Stage 2 (`H / 2^(spatial_upscalings - 1)`, `user_loras + detailing_lora @ 0.5`): 2× upsample
///    Stage-1 video & keyframe slots, attach seeded `VideoGeneratedKeyframeSlots` + Stage-1 video as
///    IC-LoRA reference (`downscale_factor = detailing_downscale_factor`), denoise with `stage2_sigmas`.
/// 4. Spatial Epilogue (when `spatial_upscalings == 2`, e.g. 4K UHD `3840×2176`): rebuild each Stage-2
///    carry keyframe plane (plus opening frame 0 if no user image conditions frame 0) via single-frame
///    VAE decode -> Lanczos-3 2× RGB stretch -> VAE encode, 2× upsample Stage-2 video, attach Stage-2
///    video as IC-LoRA guide + rebuilt keyframes (`strength = 1.0`) + frozen Stage-1 audio, and run
///    coarse/fine spatially-tiled denoising (`32×32` latent tiles, `2`-cell trapezoidal overlap).
/// 5. Trim tail padding back to `requested_frames`, release DiT residency, decode final video &
///    Stage-1 audio (trimmed to video duration).
#[allow(clippy::too_many_arguments)]
pub fn run_dfr_av(
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    text_encoder_hidden_states: &Tensor,
    text_attention_mask: &[bool],
    inputs: &Ltx25ExtendedInputs<'_>,
    req: &Ltx25DfrRequest,
    cb: &mut dyn RunCallbacks,
) -> Result<Ltx25TwoStageOutput> {
    if !matches!(req.spatial_upscalings, 1 | 2) {
        return Err(Ltx25Error::Config(format!(
            "DFR spatial_upscalings must be 1 or 2, got {}",
            req.spatial_upscalings
        )));
    }
    let divisor = if req.spatial_upscalings == 1 { 64 } else { 128 };
    if req.width == 0
        || req.height == 0
        || !req.width.is_multiple_of(divisor)
        || !req.height.is_multiple_of(divisor)
    {
        return Err(Ltx25Error::Grid(format!(
            "DFR resolution ({}x{}) with spatial_upscalings={} must be multiples of {divisor}",
            req.width, req.height, req.spatial_upscalings
        )));
    }
    if req.stage1_sigmas.len() < 2 || req.stage2_sigmas.len() < 2 {
        return Err(Ltx25Error::Config(
            "DFR stage1_sigmas and stage2_sigmas must each have at least 2 entries".into(),
        ));
    }

    let (canvas_frames, _segment, keyframe_positions) = dfr_resolve_canvas(req.requested_frames)?;
    let spatial_div = 1u32 << req.spatial_upscalings;
    let s1_w = req.width / spatial_div;
    let s1_h = req.height / spatial_div;
    let s2_w = req.width / (spatial_div / 2);
    let s2_h = req.height / (spatial_div / 2);
    let cond_fps = dfr_conditioning_fps(req.fps);

    let s1_grid = Ltx25LatentGrid::from_pixels(canvas_frames, s1_h, s1_w, req.fps)?;
    let s2_grid = Ltx25LatentGrid::from_pixels(canvas_frames, s2_h, s2_w, req.fps)?;
    let final_grid = Ltx25LatentGrid::from_pixels(canvas_frames, req.height, req.width, req.fps)?;

    let engine = Arc::clone(pipeline.engine());
    let mut ctx = StepCtx::with_engine(engine, req.scratch_bytes)?
        .with_quant_policy(req.quant_policy.clone())
        .with_attn_policy(req.attn_policy.clone())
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

    let has_a2vid = inputs.audio_input.is_some();
    let s1_clean_a = if let Some(ref audio_in) = inputs.audio_input {
        encode_audio_input_packed(&ctx, audio_vae, audio_in, s1_grid.audio_tokens(), a_c_packed)?
    } else {
        vec![0.0_f32; s1_grid.audio_tokens() * a_c_packed]
    };

    // --- Stage 1: quarter-res (4K) or half-res (1080p) base + generated keyframe slots ---
    let mut s1_mask = if req.i2v {
        TemporalRegionMask::i2v(s1_grid)
    } else {
        TemporalRegionMask::t2v(s1_grid).with_first_frame_keyframe_marker(true)
    };
    if has_a2vid {
        s1_mask = s1_mask.with_frozen_audio();
    }
    let mut s1_clean_v = vec![0.0_f32; s1_grid.video_tokens() * v_c];
    if req.i2v
        && let Some(ff_low) = inputs.first_frame_low_res
    {
        let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let encoded = match video_vae.encode(s, ff_low, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            Ok(Ok(s.to_host_f32(&encoded)?))
        })??;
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
    let mut s1_cond = Ltx25ConditioningSet {
        generated_slots: Some(Ltx25GeneratedKeyframeSlots::new(
            keyframe_positions.clone(),
            None,
        )?),
        ..Default::default()
    };
    encode_and_apply_keyframes(
        &ctx,
        video_vae,
        s1_grid,
        v_c,
        &mut s1_mask,
        &mut s1_clean_v,
        &mut s1_cond,
        &inputs.keyframes,
        1,
    )?;

    let s1_video_state = Ltx25ExtendedVideoState::build(
        &cfg,
        &s1_mask,
        &s1_clean_v,
        None,
        &s1_cond,
        1.0,
        req.seed,
        0,
        cond_fps,
    )?;
    let s1_a_ch_mask = s1_mask.audio_channel_mask(a_c_packed);
    let s1_init_a = noised_masked_f32(
        &s1_clean_a,
        &s1_a_ch_mask,
        if has_a2vid { 0.0 } else { 1.0 },
        Ltx25NoiseDraw::new(req.seed, 0, LTX25_AUDIO_NOISE_STREAM),
    )?;

    let (s1_out_v_packed, s1_out_a_packed, s1_gen_kf_opt, stage1_step_ms, _) = pipeline
        .denoise_conditioned(
            &s1_video_state,
            &s1_mask.audio_token_mask,
            &s1_clean_a,
            &s1_init_a,
            &text_v_f32,
            &text_a_f32,
            text_tokens,
            &req.stage1_sigmas,
            1.0,
            req.seed,
            0,
            LTX25_ANCESTRAL_SEED_OFFSET,
            None,
            req.quant_policy.clone(),
            req.attn_policy.clone(),
            cb,
        )?;
    let s1_gen_kf_5d = s1_gen_kf_opt.ok_or_else(|| {
        Ltx25Error::Runtime("DFR Stage 1 produced no generated keyframe slots".into())
    })?;
    let s1_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
        &s1_out_v_packed,
        v_c,
        s1_grid.latent_frames,
        s1_grid.latent_height,
        s1_grid.latent_width,
    )?;

    // --- Stage 2: spatial 2x upsample + detailing IC-LoRA + seeded slots ---
    let (stage1_video_latents_5d, upscaled_video_latents_5d, s2_up_norm_5d) =
        upsample_video_5d_normalized(
            &ctx,
            upsampler,
            video_vae,
            &s1_v_5d_norm,
            v_c,
            s1_grid.latent_frames,
            s1_grid.latent_height,
            s1_grid.latent_width,
        )?;
    let s2_up_kf_norm_5d = upsample_independent_keyframes_5d_normalized(
        &ctx,
        upsampler,
        video_vae,
        &s1_gen_kf_5d,
        v_c,
        keyframe_positions.len(),
        s1_grid.latent_height,
        s1_grid.latent_width,
    )?;

    let mut s2_mask = if req.i2v {
        TemporalRegionMask::i2v(s2_grid)
    } else {
        TemporalRegionMask::t2v(s2_grid).with_first_frame_keyframe_marker(true)
    };
    if has_a2vid {
        s2_mask = s2_mask.with_frozen_audio();
    }
    let mut s2_clean_v = pack_video_latents_5d_to_2d_f32(
        &s2_up_norm_5d,
        v_c,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    )?;
    if req.i2v
        && let Some(ff_s2) = inputs.first_frame_full_res
    {
        let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
            let encoded = match video_vae.encode(s, ff_s2, None) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            Ok(Ok(s.to_host_f32(&encoded)?))
        })??;
        let packed_f0 = pack_video_latents_5d_to_2d_f32(
            &enc_f32,
            v_c,
            1,
            s2_grid.latent_height,
            s2_grid.latent_width,
        )?;
        let tpf_elems = s2_grid.tokens_per_frame() * v_c;
        s2_clean_v[..tpf_elems].copy_from_slice(&packed_f0);
    }

    let mut s2_cond = Ltx25ConditioningSet {
        generated_slots: Some(Ltx25GeneratedKeyframeSlots::new(
            keyframe_positions.clone(),
            Some(s2_up_kf_norm_5d),
        )?),
        reference_videos: vec![Ltx25ReferenceVideoConditioning::new(
            s1_v_5d_norm,
            s1_grid.latent_frames,
            s1_grid.latent_height,
            s1_grid.latent_width,
            req.detailing_downscale_factor,
            1,
            1.0,
            1.0,
        )?],
        ..Default::default()
    };
    encode_and_apply_keyframes(
        &ctx,
        video_vae,
        s2_grid,
        v_c,
        &mut s2_mask,
        &mut s2_clean_v,
        &mut s2_cond,
        &inputs.keyframes,
        2,
    )?;

    let s2_noise_scale = req.stage2_sigmas[0];
    let s2_video_state = Ltx25ExtendedVideoState::build(
        &cfg,
        &s2_mask,
        &s2_clean_v,
        None,
        &s2_cond,
        s2_noise_scale,
        req.seed,
        1,
        cond_fps,
    )?;
    let s2_a_ch_mask = s2_mask.audio_channel_mask(a_c_packed);
    let s2_init_a = noised_masked_f32(
        &s1_out_a_packed,
        &s2_a_ch_mask,
        if has_a2vid { 0.0 } else { s2_noise_scale },
        Ltx25NoiseDraw::new(req.seed, 1, LTX25_AUDIO_NOISE_STREAM),
    )?;

    // Swap detailing IC-LoRA in-place onto the shared transformer (0 base weight reload!) and
    // guarantee restoration on every exit path via an inner closure.
    let saved_loras = Arc::clone(pipeline.loras());
    if let Some(ref det_loras) = req.detailing_loras {
        pipeline.set_loras(Arc::clone(det_loras));
    }

    let s1_steps = req.stage1_sigmas.len().saturating_sub(1);
    let dfr_tail_res = (|| -> Result<(Vec<f32>, Vec<f64>)> {
        let (s2_out_v_packed, _s2_out_a_discarded, s2_gen_kf_opt, mut stage2_step_ms, _) =
            pipeline.denoise_conditioned(
                &s2_video_state,
                &s2_mask.audio_token_mask,
                &s1_out_a_packed,
                &s2_init_a,
                &text_v_f32,
                &text_a_f32,
                text_tokens,
                &req.stage2_sigmas,
                1.0,
                req.seed,
                s1_steps,
                DFR_ANCESTRAL_STAGE2_SEED_OFFSET,
                None,
                req.quant_policy.clone(),
                req.attn_policy.clone(),
                cb,
            )?;
        let s2_v_5d_norm = unpack_video_latents_2d_to_5d_f32(
            &s2_out_v_packed,
            v_c,
            s2_grid.latent_frames,
            s2_grid.latent_height,
            s2_grid.latent_width,
        )?;

        // --- Optional Spatial Epilogue (`spatial_upscalings == 2`, e.g. 4K UHD 3840x2176) ---
        let final_canvas_norm_5d = if req.spatial_upscalings == 2 {
            let s2_kf_5d = s2_gen_kf_opt.ok_or_else(|| {
                Ltx25Error::Runtime(
                    "DFR Stage 2 produced no carry keyframes for 4K spatial epilogue".into(),
                )
            })?;

            // Rebuild each carry keyframe plane at 4K via single-frame VAE decode -> Lanczos-x2 -> encode.
            let mut epi_cond = Ltx25ConditioningSet::default();
            let num_k = keyframe_positions.len();
            for (k_idx, &pos) in keyframe_positions.iter().enumerate() {
                let plane = slice_5d_single_frame(
                    &s2_kf_5d,
                    v_c,
                    num_k,
                    s2_grid.latent_height,
                    s2_grid.latent_width,
                    k_idx,
                );
                let rebuilt = rebuild_dfr_carry_plane_lanczos_x2(
                    &ctx,
                    video_vae,
                    &plane,
                    v_c,
                    s2_grid.latent_height,
                    s2_grid.latent_width,
                )?;
                epi_cond
                    .keyframes
                    .push(Ltx25KeyframeConditioning::single_frame(
                        rebuilt,
                        final_grid.latent_height,
                        final_grid.latent_width,
                        pos as i32,
                        DFR_EPILOGUE_KEYFRAME_STRENGTH,
                    )?);
            }
            // Verbatim `dfr_stages.py:812-818`: anchor frame 0 on generated opening plane if no user
            // image conditions frame 0 at epilogue resolution.
            let has_user_epi_frame0 = (req.i2v && inputs.first_frame_epilogue.is_some())
                || inputs
                    .keyframes
                    .iter()
                    .any(|k| k.frame_idx == 0 && k.pixels_epilogue.is_some());
            if !has_user_epi_frame0 {
                let open_plane = slice_5d_single_frame(
                    &s2_v_5d_norm,
                    v_c,
                    s2_grid.latent_frames,
                    s2_grid.latent_height,
                    s2_grid.latent_width,
                    0,
                );
                let rebuilt_open = rebuild_dfr_carry_plane_lanczos_x2(
                    &ctx,
                    video_vae,
                    &open_plane,
                    v_c,
                    s2_grid.latent_height,
                    s2_grid.latent_width,
                )?;
                epi_cond
                    .keyframes
                    .push(Ltx25KeyframeConditioning::single_frame(
                        rebuilt_open,
                        final_grid.latent_height,
                        final_grid.latent_width,
                        0,
                        DFR_EPILOGUE_KEYFRAME_STRENGTH,
                    )?);
            }

            // Upsample Stage-2 video latent 2x to 4K; keep Stage-2 latent as IC-LoRA guide.
            let (_, _, epi_up_norm_5d) = upsample_video_5d_normalized(
                &ctx,
                upsampler,
                video_vae,
                &s2_v_5d_norm,
                v_c,
                s2_grid.latent_frames,
                s2_grid.latent_height,
                s2_grid.latent_width,
            )?;
            epi_cond
                .reference_videos
                .push(Ltx25ReferenceVideoConditioning::new(
                    s2_v_5d_norm,
                    s2_grid.latent_frames,
                    s2_grid.latent_height,
                    s2_grid.latent_width,
                    req.detailing_downscale_factor,
                    1,
                    1.0,
                    1.0,
                )?);

            let mut epi_mask = if req.i2v && inputs.first_frame_epilogue.is_some() {
                TemporalRegionMask::i2v(final_grid).with_frozen_audio()
            } else {
                TemporalRegionMask::t2v(final_grid)
                    .with_first_frame_keyframe_marker(true)
                    .with_frozen_audio()
            };
            let mut epi_clean_v = pack_video_latents_5d_to_2d_f32(
                &epi_up_norm_5d,
                v_c,
                final_grid.latent_frames,
                final_grid.latent_height,
                final_grid.latent_width,
            )?;
            if req.i2v
                && let Some(ff_epi) = inputs.first_frame_epilogue
            {
                let enc_f32 = ctx.scope(|s| -> strassen::Result<Result<Vec<f32>>> {
                    let encoded = match video_vae.encode(s, ff_epi, None) {
                        Ok(t) => t,
                        Err(e) => return Ok(Err(e)),
                    };
                    Ok(Ok(s.to_host_f32(&encoded)?))
                })??;
                let packed_f0 = pack_video_latents_5d_to_2d_f32(
                    &enc_f32,
                    v_c,
                    1,
                    final_grid.latent_height,
                    final_grid.latent_width,
                )?;
                let tpf_elems = final_grid.tokens_per_frame() * v_c;
                epi_clean_v[..tpf_elems].copy_from_slice(&packed_f0);
            }
            encode_and_apply_keyframes(
                &ctx,
                video_vae,
                final_grid,
                v_c,
                &mut epi_mask,
                &mut epi_clean_v,
                &mut epi_cond,
                &inputs.keyframes,
                3,
            )?;

            // Split detailing sigmas into coarse `[s0, s1]` + fine `[s1, ..., 0]` (verbatim `dfr_stages.py:1007-1110`).
            let (coarse_sigmas, fine_sigmas) = if req.stage2_sigmas.len() == 2 {
                (&req.stage2_sigmas[..], None)
            } else {
                (&req.stage2_sigmas[..2], Some(&req.stage2_sigmas[1..]))
            };

            let coarse_state = Ltx25ExtendedVideoState::build(
                &cfg,
                &epi_mask,
                &epi_clean_v,
                None,
                &epi_cond,
                coarse_sigmas[0],
                req.seed.wrapping_add(2000),
                0,
                cond_fps,
            )?;
            let tiling_plan = Ltx25SpatialTilingPlan::for_dfr_epilogue(&coarse_state);
            let step_base = s1_steps + req.stage2_sigmas.len().saturating_sub(1);
            let (mut epi_v_packed, _, _, coarse_ms, _) = pipeline.denoise_conditioned(
                &coarse_state,
                &epi_mask.audio_token_mask,
                &s1_out_a_packed,
                &s1_out_a_packed,
                &text_v_f32,
                &text_a_f32,
                text_tokens,
                coarse_sigmas,
                1.0,
                req.seed,
                step_base,
                DFR_EPILOGUE_ANCESTRAL_SEED_OFFSET,
                tiling_plan.as_ref(),
                req.quant_policy.clone(),
                req.attn_policy.clone(),
                cb,
            )?;
            stage2_step_ms.extend(coarse_ms);

            if let Some(fine_s) = fine_sigmas {
                let fine_state = Ltx25ExtendedVideoState::build(
                    &cfg,
                    &epi_mask,
                    &epi_clean_v,
                    Some(&epi_v_packed),
                    &epi_cond,
                    0.0,
                    req.seed.wrapping_add(2000),
                    1,
                    cond_fps,
                )?;
                let fine_tiling = Ltx25SpatialTilingPlan::for_dfr_epilogue(&fine_state);
                let (v, _, _, ms, _) = pipeline.denoise_conditioned(
                    &fine_state,
                    &epi_mask.audio_token_mask,
                    &s1_out_a_packed,
                    &s1_out_a_packed,
                    &text_v_f32,
                    &text_a_f32,
                    text_tokens,
                    fine_s,
                    1.0,
                    req.seed,
                    step_base + coarse_sigmas.len().saturating_sub(1),
                    DFR_EPILOGUE_ANCESTRAL_SEED_OFFSET,
                    fine_tiling.as_ref(),
                    req.quant_policy.clone(),
                    req.attn_policy.clone(),
                    cb,
                )?;
                epi_v_packed = v;
                stage2_step_ms.extend(ms);
            }

            unpack_video_latents_2d_to_5d_f32(
                &epi_v_packed,
                v_c,
                final_grid.latent_frames,
                final_grid.latent_height,
                final_grid.latent_width,
            )?
        } else {
            s2_v_5d_norm
        };
        Ok((final_canvas_norm_5d, stage2_step_ms))
    })();
    pipeline.set_loras(saved_loras);
    let (final_canvas_norm_5d, stage2_step_ms) = dfr_tail_res?;

    // Trim padded canvas tail back to `req.requested_frames` (verbatim `dfr_helpers/ops.py:320-335`).
    let (trimmed_norm_5d, keep_latents) = dfr_trim_video_latents_5d(
        &final_canvas_norm_5d,
        v_c,
        final_grid.latent_frames,
        final_grid.latent_height,
        final_grid.latent_width,
        req.requested_frames,
    )?;

    // Release DiT streamed residency before reactive adaptive Video VAE decode (4K UHD safe).
    pipeline.release_streamed_residency();

    let v_shape = [
        1,
        v_c,
        keep_latents,
        final_grid.latent_height,
        final_grid.latent_width,
    ];
    let final_video_latents_5d = ctx.scope(|s| {
        let v_norm_t = s.from_host_f32_as_bf16(&trimmed_norm_5d, v_shape)?;
        let v_denorm_t = video_vae
            .denormalize_latents(s, &v_norm_t)
            .map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
        s.to_host_f32(&v_denorm_t)
    })?;
    let (decoded_video_shape, decoded_video_f32) = video_vae
        .decode_denormalized_host_f32_adaptive(
            &ctx,
            &final_video_latents_5d,
            v_shape,
            DType::Bf16,
            None,
        )?;

    let (
        final_audio_latents_4d,
        decoded_audio_shape,
        decoded_audio_waveform_f32,
        audio_output_sample_rate,
    ) = ctx.scope(|s| {
        // Shipped audio always comes from Stage 1 (verbatim `dfr_pipeline.py:94-98,477-481`).
        let a_packed_t =
            s.from_host_f32(&s1_out_a_packed, [1, s1_grid.audio_tokens(), a_c_packed])?;
        let a_denorm_packed = audio_vae
            .denormalize_packed(s, &a_packed_t)
            .map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
        let a_denorm_packed_host = s.to_host_f32(&a_denorm_packed)?;
        let a_denorm_4d_host = unpack_audio_latents_2d_to_4d_f32(
            &a_denorm_packed_host,
            a_c,
            s1_grid.audio_tokens(),
            a_m,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let (audio_shape, audio_wav, out_sr) = if !req.decode_audio {
            (None, None, vocoder.config().output_sampling_rate)
        } else if let Some(ref audio_in) = inputs.audio_input {
            let (wav, shp, sr) =
                trim_source_audio_stereo_f32(audio_in, req.requested_frames, req.fps);
            (Some(shp), Some(wav), sr)
        } else {
            let a_4d_t = s.from_host_f32(&a_denorm_4d_host, [1, a_c, s1_grid.audio_tokens(), a_m])?;
            let mel_t = audio_vae.decode(s, &a_4d_t).map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            let wav_t = vocoder.forward(s, &mel_t).map_err(|e| match e {
                Ltx25Error::Dit(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            let w_shape = [wav_t.dim(0)?, wav_t.dim(1)?, wav_t.dim(2)?];
            let w_host = s.to_host_f32(&wav_t)?;
            let sr = vocoder.config().output_sampling_rate;
            let (trimmed_wav, trimmed_shape) =
                trim_decoded_audio_stereo_f32(&w_host, w_shape, sr, req.requested_frames, req.fps);
            (Some(trimmed_shape), Some(trimmed_wav), sr)
        };

        Ok((a_denorm_4d_host, audio_shape, audio_wav, out_sr))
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
        audio_output_sample_rate,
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
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::model::NoopCallbacks;
    use strassen::weights::WeightLoader;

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

}
