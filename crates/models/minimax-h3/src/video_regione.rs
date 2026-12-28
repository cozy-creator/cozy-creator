//! In-pipeline `RegionE`-style DiT asymmetric Q-pruning + frozen background KV + `M_dit(t, y, x)`
//! spacetime mask handoff to Video Snapback (`cr-768`) for `_/minimax-h3` Video `edit`
//! (8-step PDD-8 Turbo & Full schedules).
//!
//! Owner decision (2026-12-28): "let's get the new in-pipeline DiT snapback working and tested
//! and show me some pictures and also some inference times"
//!
//! Design:
//! 1. **Exact MiniMax-H3 Rectified-Flow Convention (`lib.rs`, `runner.rs`, `multi_stream.rs`):**
//!    MiniMax-H3 uses data-ward flow matching:
//!    - Forward noising: `x_t = t * x_0 + (1 - t) * eps` (`t = 1 - sigma`, `t = 0` noise, `t = 1` clean)
//!    - Velocity: `v = x_0 - eps`
//!    - Euler step: `x_next = x_t + dt * v`, where `dt = (1 - sigma_next / sigma) * (1 - t) = sigma - sigma_next > 0`
//!    - Exact 1-step clean target estimate: `x0_hat = x_t + (1 - t) * v = x_t + ((1 - t) / dt) * (x_next - x_t)`
//!    - Exact analytical frozen background trajectory from `(sigma_anchor, x_bg_anchor)` to `z_src`:
//!      `r = sigma / sigma_anchor in [0, 1]`, `x_bg(sigma) = (1 - r) * z_src + r * x_bg_anchor`.
//! 2. **Audio-Video Joint Integrity:**
//!    ONLY target video tokens (`N_vid = F_l * ph * pw`) are partitioned into active (`K`) vs.
//!    frozen background (`N_vid - K`). 100% of text, reference image/video, guide video, condition
//!    audio, and target audio tokens remain UNPRUNED on every step, and every query still sees
//!    100% of target video K/V (`[P | TV_bg_frozen | U | TV_active]`) with exact asymmetric Sol
//!    block-sparse sink/diagonal alignment (`Approx::sol_block_sparse_asymmetric(P, P, tau)`).
//! 3. **3D Spacetime Probe + Strict Auto-Bypass Safeguards:**
//!    - Per-latent-frame 25%-trimmed interquartile mean (IQM) DC centering
//!    - Whole-frame & per-frame global mean shift (`global_mean_shift`, `max_channel_mean_shift`)
//!    - **4-quadrant (2×2 spatial grid) IQM directional side-lighting check** per latent frame
//!      (prevents stage spotlights / side-lights hitting half the frame from sneaking past!)
//!    - 3×3 spatial despeckle (preserving temporally persistent cells) + 8-connected 2D hysteresis
//!      + **temporal 3-frame union (`t-1, t, t+1`)** + spatial cast-shadow dilation
//!    - Coarse 128-aligned spacetime buckets `{25%, 50%, 75%}` of `N_vid` (auto-bypassing > 60%)
//!      filled with highest-energy real 3D border/halo tokens
//!    - Mid-schedule refresh drift re-verification (`verify_frozen_background_at_refresh`) that
//!      cleanly unfreezes back to 100% full canvas if frozen background drifts on long schedules.
//! 4. **Direct `M_dit(t, y, x)` → Video Snapback Handoff:**
//!    Expands the 3D active spacetime grid `(F_l, ph, pw)` via `h3_vae_latent_pixel_ranges` to a
//!    compact [`strassen_media::video_composite::DitActiveSpacetimeMask`] so untouched regions
//!    guarantee `alpha == 0` in post-VAE pixel snapback.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use strassen::adapter::InferenceProfile;
use strassen::prelude::{AuthorError, DType, HostTensor, TensorDesc};
use strassen_media::video_composite::DitActiveSpacetimeMask;

use crate::{H3DualSchedule, MinimaxH3Error, Result};

/// Env toggle to disable in-pipeline Video RegionE (`COZY_H3_VIDEO_REGIONE=0`) for clean OFF vs. ON A/B.
pub const ENV_H3_VIDEO_REGIONE: &str = "COZY_H3_VIDEO_REGIONE";
/// Env override setting explicit 1-based probe step count (`COZY_H3_VIDEO_REGIONE_PROBE_STEP=2|3|4`).
/// E.g. `4` probes after Step 3 (`step_idx = 3`, `sigma = 0.9524`) and prunes Steps `4..7` (4/8 = 50%).
pub const ENV_H3_VIDEO_REGIONE_PROBE_STEP: &str = "COZY_H3_VIDEO_REGIONE_PROBE_STEP";

/// Minimum total denoising steps required before Video RegionE activates (supports 8-step Turbo & Full).
pub const DEFAULT_H3_REGIONE_MIN_STEPS: usize = 6;
/// Target sigma threshold for full (non-turbo) schedules when choosing default probe step.
pub const DEFAULT_H3_REGIONE_PROBE_TARGET_SIGMA: f64 = 0.88;
/// Alignment multiple for coarse active-token buckets (`128` for tensor-core / INT8 MMA tiles).
pub const DEFAULT_H3_REGIONE_BUCKET_ALIGN: usize = 128;
/// Minimum DC-centered normalized RMS L2 per-token diff threshold for strong active cores.
pub const DEFAULT_H3_REGIONE_CELL_ENERGY_THRESHOLD: f32 = 0.55;
/// Minimum lower hysteresis threshold expanding strong active cores into connected cast shadows.
pub const DEFAULT_H3_REGIONE_SUBTLE_CELL_ENERGY_THRESHOLD: f32 = 0.30;
/// Additive margin above median probe background noise floor (`p50_energy`) for strong cores.
pub const DEFAULT_H3_REGIONE_BG_CORE_MARGIN: f32 = 0.35;
/// Additive margin above `p50_energy` for hysteresis expansion and frozen-background subtle-tail checks.
pub const DEFAULT_H3_REGIONE_BG_SUBTLE_MARGIN: f32 = 0.18;
/// Multiplicative factor over `p50_energy` for strong active core separation.
pub const DEFAULT_H3_REGIONE_BG_CORE_MULTIPLIER: f32 = 1.65;
/// Multiplicative factor over `p50_energy` for subtle hysteresis separation.
pub const DEFAULT_H3_REGIONE_BG_SUBTLE_MULTIPLIER: f32 = 1.30;
/// Maximum whole-frame RMS normalized channel mean shift before global-edit bypass.
pub const DEFAULT_H3_REGIONE_MAX_GLOBAL_MEAN_SHIFT: f32 = 0.60;
/// Maximum single-channel normalized mean shift before global-edit bypass.
pub const DEFAULT_H3_REGIONE_MAX_CHANNEL_MEAN_SHIFT: f32 = 1.45;
/// Maximum 4-quadrant (2×2 spatial grid) IQM RMS normalized channel mean shift before directional
/// side-lighting / spotlight auto-bypass.
pub const DEFAULT_H3_REGIONE_MAX_QUADRANT_MEAN_SHIFT: f32 = 0.70;
/// Maximum single-channel 4-quadrant IQM normalized mean shift before directional-lighting bypass.
pub const DEFAULT_H3_REGIONE_MAX_QUADRANT_CHANNEL_SHIFT: f32 = 1.65;
/// Maximum DC-centered mean energy allowed across frozen background tokens before bypass.
pub const DEFAULT_H3_REGIONE_MAX_INACTIVE_MEAN_ENERGY: f32 = 0.75;
/// Maximum fraction of frozen tokens exceeding the effective subtle threshold before bypass.
pub const DEFAULT_H3_REGIONE_MAX_INACTIVE_SUBTLE_FRACTION: f64 = 0.25;
/// Maximum dilated active spacetime fraction before cleanly bypassing to 100% full canvas (`0.60`).
pub const DEFAULT_H3_REGIONE_MAX_ACTIVE_FRACTION: f64 = 0.60;
/// Default spatial cast-shadow dilation radius in H3 DiT patch tokens (`1` DiT token = `2` VAE
/// latent cells = `32 px` at `16 px/cell * 2×2 patch`).
pub const DEFAULT_H3_REGIONE_SPATIAL_HALO_TOKENS: usize = 1;
/// Default temporal union/dilation half-window in latent frames (`1` => `t-1, t, t+1` 3-frame union).
pub const DEFAULT_H3_REGIONE_TEMPORAL_HALO_FRAMES: usize = 1;
/// Energy epsilon below which `0` strong cores indicates identity; above it, conservatively bypasses.
pub const DEFAULT_H3_REGIONE_IDENTITY_ENERGY_EPSILON: f32 = 0.02;

/// Configuration for `cr-768` in-pipeline MiniMax-H3 Video `RegionE` Q-pruning + frozen background KV.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct H3VideoRegioneConfig {
    /// Minimum total denoising steps before activation (default `6`, covering 8-step Turbo & Full).
    pub min_steps: usize,
    /// Optional explicit 1-based probe step count (`probe_steps`; e.g. `4` probes after Step 3 and
    /// prunes Steps `4..total_steps`). When `None`, defaults to `sol_dense_steps` (`4` on 8-step Turbo,
    /// `10` on 30-step Full).
    pub probe_steps: Option<usize>,
    /// Target sigma for dynamic probe placement on non-turbo full schedules (default `0.88`).
    pub probe_target_sigma: f64,
    /// Enable 1 mid-schedule full-canvas refresh + drift re-verification step on long schedules
    /// when `>= 8` pruned steps remain (default `true`; automatically skipped on 8-step Turbo).
    pub enable_mid_refresh: bool,
    /// Alignment multiple for static coarse buckets `{25%, 50%, 75%}` (default `128`).
    pub bucket_align: usize,
    /// Strong active core normalized RMS L2 diff threshold (default `0.55`).
    pub cell_energy_threshold: f32,
    /// Lower 8-connected hysteresis threshold for soft cast shadows (default `0.30`).
    pub subtle_cell_energy_threshold: f32,
    /// Additive margin over `p50_energy` for strong cores (default `0.35`).
    pub bg_core_margin: f32,
    /// Additive margin over `p50_energy` for subtle hysteresis tails (default `0.18`).
    pub bg_subtle_margin: f32,
    /// Maximum whole-frame / per-frame RMS normalized mean shift (default `0.60`).
    pub max_global_mean_shift: f32,
    /// Maximum single-channel normalized mean shift (default `1.45`).
    pub max_channel_mean_shift: f32,
    /// Maximum 4-quadrant IQM RMS normalized mean shift for directional lighting guard (default `0.70`).
    pub max_quadrant_mean_shift: f32,
    /// Maximum 4-quadrant single-channel IQM normalized mean shift (default `1.65`).
    pub max_quadrant_channel_shift: f32,
    /// Maximum DC-centered mean energy across frozen background tokens (default `0.75`).
    pub max_inactive_mean_energy: f32,
    /// Maximum fraction of frozen tokens exceeding `eff_subtle_threshold` (default `0.25`).
    pub max_inactive_subtle_fraction: f64,
    /// Maximum dilated active spacetime token fraction (`0.60`) before auto-bypassing to 100%.
    pub max_active_fraction: f64,
    /// Spatial cast-shadow dilation radius in DiT patch tokens (`1` token = `2` VAE cells = `32 px`).
    pub spatial_halo_tokens: usize,
    /// Temporal dilation half-window in latent frames (`1` => 3-frame union `t-1, t, t+1`).
    pub temporal_halo_frames: usize,
    /// Energy epsilon separating exact identity from subtle sub-threshold edits (default `0.02`).
    pub identity_energy_epsilon: f32,
}

impl Default for H3VideoRegioneConfig {
    fn default() -> Self {
        Self {
            min_steps: DEFAULT_H3_REGIONE_MIN_STEPS,
            probe_steps: None,
            probe_target_sigma: DEFAULT_H3_REGIONE_PROBE_TARGET_SIGMA,
            enable_mid_refresh: true,
            bucket_align: DEFAULT_H3_REGIONE_BUCKET_ALIGN,
            cell_energy_threshold: DEFAULT_H3_REGIONE_CELL_ENERGY_THRESHOLD,
            subtle_cell_energy_threshold: DEFAULT_H3_REGIONE_SUBTLE_CELL_ENERGY_THRESHOLD,
            bg_core_margin: DEFAULT_H3_REGIONE_BG_CORE_MARGIN,
            bg_subtle_margin: DEFAULT_H3_REGIONE_BG_SUBTLE_MARGIN,
            max_global_mean_shift: DEFAULT_H3_REGIONE_MAX_GLOBAL_MEAN_SHIFT,
            max_channel_mean_shift: DEFAULT_H3_REGIONE_MAX_CHANNEL_MEAN_SHIFT,
            max_quadrant_mean_shift: DEFAULT_H3_REGIONE_MAX_QUADRANT_MEAN_SHIFT,
            max_quadrant_channel_shift: DEFAULT_H3_REGIONE_MAX_QUADRANT_CHANNEL_SHIFT,
            max_inactive_mean_energy: DEFAULT_H3_REGIONE_MAX_INACTIVE_MEAN_ENERGY,
            max_inactive_subtle_fraction: DEFAULT_H3_REGIONE_MAX_INACTIVE_SUBTLE_FRACTION,
            max_active_fraction: DEFAULT_H3_REGIONE_MAX_ACTIVE_FRACTION,
            spatial_halo_tokens: DEFAULT_H3_REGIONE_SPATIAL_HALO_TOKENS,
            temporal_halo_frames: DEFAULT_H3_REGIONE_TEMPORAL_HALO_FRAMES,
            identity_energy_epsilon: DEFAULT_H3_REGIONE_IDENTITY_ENERGY_EPSILON,
        }
    }
}

impl H3VideoRegioneConfig {
    /// Resolve runtime Video RegionE configuration respecting `InferenceProfile::Exact` (OFF),
    /// `COZY_H3_VIDEO_REGIONE=0` (OFF), and `COZY_H3_VIDEO_REGIONE_PROBE_STEP=<N>`.
    pub fn from_env(profile: InferenceProfile) -> Option<Self> {
        if profile == InferenceProfile::Exact {
            return None;
        }
        if let Ok(raw) = std::env::var("COZY_H3_VIDEO_REGIONE") {
            let trimmed = raw.trim().to_ascii_lowercase();
            if matches!(trimmed.as_str(), "0" | "false" | "off" | "no") {
                return None;
            }
        }
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("COZY_H3_VIDEO_REGIONE_PROBE_STEP")
            && let Ok(parsed) = raw.trim().parse::<usize>()
            && parsed >= 1
        {
            cfg.probe_steps = Some(parsed);
        }
        Some(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.bucket_align == 0
            || !self.probe_target_sigma.is_finite()
            || self.probe_target_sigma <= 0.0
            || self.probe_target_sigma >= 1.0
            || !self.cell_energy_threshold.is_finite()
            || self.cell_energy_threshold <= 0.0
            || !self.subtle_cell_energy_threshold.is_finite()
            || self.subtle_cell_energy_threshold <= 0.0
            || self.subtle_cell_energy_threshold > self.cell_energy_threshold
            || !self.bg_core_margin.is_finite()
            || self.bg_core_margin < 0.0
            || !self.bg_subtle_margin.is_finite()
            || self.bg_subtle_margin < 0.0
            || self.bg_subtle_margin > self.bg_core_margin
            || !self.max_global_mean_shift.is_finite()
            || self.max_global_mean_shift <= 0.0
            || !self.max_channel_mean_shift.is_finite()
            || self.max_channel_mean_shift <= 0.0
            || !self.max_quadrant_mean_shift.is_finite()
            || self.max_quadrant_mean_shift <= 0.0
            || !self.max_quadrant_channel_shift.is_finite()
            || self.max_quadrant_channel_shift <= 0.0
            || !self.max_inactive_mean_energy.is_finite()
            || self.max_inactive_mean_energy <= 0.0
            || !self.max_inactive_subtle_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_inactive_subtle_fraction)
            || !self.max_active_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_active_fraction)
            || !self.identity_energy_epsilon.is_finite()
            || self.identity_energy_epsilon < 0.0
        {
            return Err(MinimaxH3Error::Config(
                "invalid H3VideoRegioneConfig parameters".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic step schedule for MiniMax-H3 Video RegionE.
///
/// Steps `0..probe_step` run via normal fast monolithic `sample_streams`.
/// Step `probe_step` (`== probe_steps - 1`) executes full-sequence block-by-block while writing
/// target-video `(K_vid, V_vid)` into `strassen::KvCache`, then evaluates `x0_hat` vs `z_src`.
/// Steps `probe_steps..total_steps` execute pruned (`K = bucket_tokens`) with optional mid-schedule
/// refresh + drift re-verification on long schedules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct H3VideoRegioneSchedule {
    /// Number of full-sequence steps executed through probe (`1..total_steps - 1`).
    pub probe_steps: usize,
    /// 0-indexed step index (`probe_steps - 1`) where `x0_hat` and `(K_vid, V_vid)` are captured.
    pub probe_step: usize,
    /// Video noise level `sigma[probe_step]` at the probe step.
    pub probe_sigma: f64,
    /// Optional 0-indexed mid-schedule full-canvas refresh step (re-verifies background & refreshes KV).
    pub refresh_step: Option<usize>,
    /// Total denoising steps in the request.
    pub total_steps: usize,
}

impl H3VideoRegioneSchedule {
    /// Plan a deterministic Video RegionE schedule for `schedule`.
    ///
    /// - **8-step PDD-8 Turbo (`sol_dense_steps = 4`):** default `probe_steps = 4` (`probe_step = 3`,
    ///   `sigma = 0.9524`), pruning Steps `4..7` (`4/8 = 50%`, right at H3's 4-dense -> 4-sparse
    ///   boundary), `refresh_step = None`.
    /// - **30-step Full (`sol_dense_steps = 10`):** default `probe_steps = 10` (`probe_step = 9`),
    ///   pruning `19/30` steps with 1 mid-schedule refresh & drift check at Step `20`.
    /// - **`COZY_H3_VIDEO_REGIONE_PROBE_STEP=<N>`:** honors explicit `probe_steps = N` clamped into
    ///   `[1, total_steps - 2]`.
    pub fn plan(schedule: &H3DualSchedule, cfg: &H3VideoRegioneConfig) -> Option<Self> {
        let total_steps = schedule.num_evaluations();
        if total_steps < cfg.min_steps.max(4) || schedule.video.sigmas.len() <= total_steps {
            return None;
        }
        let max_probe_allowed = total_steps.checked_sub(2)?;
        if max_probe_allowed == 0 {
            return None;
        }
        let probe_steps = match cfg.probe_steps {
            Some(explicit) => explicit.clamp(1, max_probe_allowed),
            None if schedule.turbo => {
                let natural = schedule.sol_dense_steps.max(2);
                natural.clamp(2.min(max_probe_allowed), max_probe_allowed)
            }
            None => {
                let min_probe = schedule
                    .sol_dense_steps
                    .min(total_steps / 3)
                    .max(4)
                    .min(max_probe_allowed);
                let max_probe = (total_steps / 3).max(min_probe).min(max_probe_allowed);
                let target = schedule.video.sigmas[..total_steps]
                    .iter()
                    .position(|&s| f64::from(s) <= cfg.probe_target_sigma)
                    .map_or(max_probe, |k| k + 1);
                target.clamp(min_probe, max_probe)
            }
        };
        let remaining_pruned = total_steps.saturating_sub(probe_steps);
        if remaining_pruned < 2 {
            return None;
        }
        let probe_step = probe_steps - 1;
        let probe_sigma = f64::from(schedule.video.sigmas[probe_step]);
        let refresh_step = if cfg.enable_mid_refresh && remaining_pruned >= 8 {
            let candidate = probe_steps + remaining_pruned / 2;
            (candidate > probe_steps && candidate + 1 < total_steps).then_some(candidate)
        } else {
            None
        };
        Some(Self {
            probe_steps,
            probe_step,
            probe_sigma,
            refresh_step,
            total_steps,
        })
    }

    /// Number of steps executed in pruned `K = bucket_tokens` mode (excluding probe and refresh).
    #[inline]
    pub fn pruned_step_count(&self) -> usize {
        let full_steps = self.probe_steps + usize::from(self.refresh_step.is_some());
        self.total_steps.saturating_sub(full_steps)
    }
}

/// Reason why Video RegionE bypassed (or unfroze back) to 100% full-canvas denoising.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3VideoRegioneBypassReason {
    ResumedPastProbe,
    TooFewTokens,
    NonContiguousLayout,
    NonFiniteLatent,
    GlobalMeanShift,
    QuadrantMeanShift,
    ActiveFractionExceeded,
    BackgroundEnergyExceeded,
    SubtleBelowThreshold,
    NoActiveCore,
    RefreshDrift,
    VramBudget,
}

impl H3VideoRegioneBypassReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ResumedPastProbe => "resumed_past_probe",
            Self::TooFewTokens => "too_few_tokens",
            Self::NonContiguousLayout => "non_contiguous_layout",
            Self::NonFiniteLatent => "non_finite_latent",
            Self::GlobalMeanShift => "global_mean_shift",
            Self::QuadrantMeanShift => "quadrant_mean_shift",
            Self::ActiveFractionExceeded => "active_fraction_exceeded",
            Self::BackgroundEnergyExceeded => "background_energy_exceeded",
            Self::SubtleBelowThreshold => "subtle_below_threshold",
            Self::NoActiveCore => "no_active_core",
            Self::RefreshDrift => "refresh_drift",
            Self::VramBudget => "vram_budget",
        }
    }
}

/// Diagnostic statistics computed at the probe step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct H3VideoRegioneStats {
    pub total_tokens: usize,
    pub raw_active_tokens: usize,
    pub despeckled_active_tokens: usize,
    pub hysteresis_active_tokens: usize,
    pub temporal_active_tokens: usize,
    pub dilated_active_tokens: usize,
    pub bucket_tokens: usize,
    pub frozen_tokens: usize,
    pub probe_sigma: f64,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_quadrant_mean_shift: f32,
    pub max_quadrant_channel_shift: f32,
    pub inactive_mean_energy: f32,
    pub p25_energy: f32,
    pub p50_energy: f32,
    pub p90_energy: f32,
    pub max_cell_energy: f32,
}

/// 3D boolean active spacetime mask grid `(f_lat, ph, pw)` matching H3's target video patch grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3VideoRegioneMaskGrid {
    pub f_lat: usize,
    pub ph: usize,
    pub pw: usize,
    pub active: Vec<bool>,
}

impl H3VideoRegioneMaskGrid {
    /// Expand this latent spacetime mask `(f_lat, ph, pw)` into a compact per-pixel-frame
    /// [`DitActiveSpacetimeMask`] using MiniMax-H3's exact VAE latent-to-pixel frame mapping
    /// (`h3_vae_latent_pixel_ranges`).
    pub fn to_pixel_frame_mask(
        &self,
        latent_pixel_ranges: &[Range<usize>],
        num_pixel_frames: usize,
    ) -> Result<DitActiveSpacetimeMask> {
        DitActiveSpacetimeMask::from_latent_grid(
            &self.active,
            self.f_lat,
            self.ph,
            self.pw,
            latent_pixel_ranges,
            num_pixel_frames,
        )
        .map_err(|e| MinimaxH3Error::Geometry(e.to_string()))
    }
}

/// Disjoint partition of H3 target video tokens `0..N_vid` into active (`K = bucket_tokens`) and
/// frozen (`N_vid - K`) subsets, plus inverse permutation for on-device scatter and 3D grid mask.
#[derive(Debug, Clone, PartialEq)]
pub struct H3VideoRegionePartition {
    pub f_lat: usize,
    pub ph: usize,
    pub pw: usize,
    /// Strictly ascending active target-video token indices in `0..N_vid` (`len == bucket_tokens`).
    pub active_indices: Vec<i32>,
    /// Strictly ascending frozen background token indices in `0..N_vid` (`len == frozen_tokens`).
    pub frozen_indices: Vec<i32>,
    /// Length-`N_vid` inverse permutation mapping `concat([active, frozen], axis=0)` back to `0..N_vid`.
    pub scatter_inv_perm: Vec<i32>,
    /// Row-major `[f_lat, ph, pw]` boolean active flags (`true` iff in `active_indices`).
    pub active_mask_3d: Vec<bool>,
    pub stats: H3VideoRegioneStats,
}

impl H3VideoRegionePartition {
    /// Reconstruct a validated partition deterministically from a saved boolean active mask
    /// (used for `cr-497` step-boundary pause/resume determinism).
    pub fn from_active_mask(
        active_mask_3d: Vec<bool>,
        f_lat: usize,
        ph: usize,
        pw: usize,
        mut stats: H3VideoRegioneStats,
    ) -> Result<Self> {
        let total = f_lat
            .checked_mul(ph)
            .and_then(|v| v.checked_mul(pw))
            .ok_or_else(|| MinimaxH3Error::Geometry("3D token grid overflow".into()))?;
        if active_mask_3d.len() != total || total < 2 {
            return Err(MinimaxH3Error::Geometry(format!(
                "active_mask_3d len {} != {f_lat}*{ph}*{pw}={total}",
                active_mask_3d.len()
            )));
        }
        let bucket_tokens = active_mask_3d.iter().filter(|&&v| v).count();
        if bucket_tokens == 0 || bucket_tokens >= total {
            return Err(MinimaxH3Error::Geometry(format!(
                "saved active mask must be a strict non-empty subset, got {bucket_tokens}/{total}"
            )));
        }
        let (active_indices, frozen_indices, scatter_inv_perm) =
            build_partition_indices(&active_mask_3d, bucket_tokens)?;
        stats.total_tokens = total;
        stats.bucket_tokens = bucket_tokens;
        stats.frozen_tokens = total - bucket_tokens;
        Ok(Self {
            f_lat,
            ph,
            pw,
            active_indices,
            frozen_indices,
            scatter_inv_perm,
            active_mask_3d,
            stats,
        })
    }

    pub fn mask_grid(&self) -> H3VideoRegioneMaskGrid {
        H3VideoRegioneMaskGrid {
            f_lat: self.f_lat,
            ph: self.ph,
            pw: self.pw,
            active: self.active_mask_3d.clone(),
        }
    }
}

/// Compact bit-packed RegionE decision persisted in `COZYSC01` `H3PostDenoiseMeta` so paused and
/// resumed video edits preserve the exact active spacetime mask deterministically (~4.6 KiB at 768p 5s).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3VideoRegioneCheckpointMeta {
    pub bypassed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass_reason: Option<H3VideoRegioneBypassReason>,
    pub probe_steps: usize,
    pub f_lat: usize,
    pub ph: usize,
    pub pw: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_bits: Vec<u8>,
    pub stats: H3VideoRegioneStats,
}

impl H3VideoRegioneCheckpointMeta {
    pub fn from_partition(partition: &H3VideoRegionePartition, probe_steps: usize) -> Self {
        Self {
            bypassed: false,
            bypass_reason: None,
            probe_steps,
            f_lat: partition.f_lat,
            ph: partition.ph,
            pw: partition.pw,
            active_bits: pack_active_bits(&partition.active_mask_3d),
            stats: partition.stats,
        }
    }

    pub fn bypassed(
        reason: H3VideoRegioneBypassReason,
        probe_steps: usize,
        f_lat: usize,
        ph: usize,
        pw: usize,
        stats: H3VideoRegioneStats,
    ) -> Self {
        Self {
            bypassed: true,
            bypass_reason: Some(reason),
            probe_steps,
            f_lat,
            ph,
            pw,
            active_bits: Vec::new(),
            stats,
        }
    }

    pub fn restore_partition(&self) -> Result<Option<H3VideoRegionePartition>> {
        if self.bypassed {
            return Ok(None);
        }
        let total = self
            .f_lat
            .checked_mul(self.ph)
            .and_then(|v| v.checked_mul(self.pw))
            .ok_or_else(|| MinimaxH3Error::Geometry("checkpoint 3D grid overflow".into()))?;
        let active_mask = unpack_active_bits(&self.active_bits, total)?;
        Ok(Some(H3VideoRegionePartition::from_active_mask(
            active_mask,
            self.f_lat,
            self.ph,
            self.pw,
            self.stats,
        )?))
    }
}

/// Bit-pack boolean active mask (LSB-first per byte).
pub fn pack_active_bits(mask: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; mask.len().div_ceil(8)];
    for (i, &bit) in mask.iter().enumerate() {
        if bit {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

/// Unpack LSB-first bit-packed active mask of exact length `total_tokens`.
pub fn unpack_active_bits(bits: &[u8], total_tokens: usize) -> Result<Vec<bool>> {
    let want_bytes = total_tokens.div_ceil(8);
    if bits.len() != want_bytes {
        return Err(MinimaxH3Error::Geometry(format!(
            "active_bits len {} != expected {want_bytes} for {total_tokens} tokens",
            bits.len()
        )));
    }
    let mut out = vec![false; total_tokens];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ((bits[i >> 3] >> (i & 7)) & 1) != 0;
    }
    Ok(out)
}

/// Result of probe-step 3D spacetime ROI evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum H3VideoRegioneDecision {
    Prune(H3VideoRegionePartition),
    Bypass {
        reason: H3VideoRegioneBypassReason,
        stats: H3VideoRegioneStats,
    },
}

impl H3VideoRegioneDecision {
    #[inline]
    pub fn stats(&self) -> &H3VideoRegioneStats {
        match self {
            Self::Prune(p) => &p.stats,
            Self::Bypass { stats, .. } => stats,
        }
    }

    #[inline]
    pub fn stats_mut(&mut self) -> &mut H3VideoRegioneStats {
        match self {
            Self::Prune(p) => &mut p.stats,
            Self::Bypass { stats, .. } => stats,
        }
    }

    #[inline]
    pub fn bypass_reason(&self) -> Option<H3VideoRegioneBypassReason> {
        match self {
            Self::Prune(_) => None,
            Self::Bypass { reason, .. } => Some(*reason),
        }
    }
}

/// Structured telemetry emitted for `h3_video_regione`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct H3VideoRegioneTelemetry {
    pub pruned: bool,
    /// 0-indexed probe step (`probe_steps - 1`).
    pub probe_step: usize,
    /// 1-based probe step count executed before pruning.
    pub probe_steps: usize,
    pub probe_sigma: f64,
    pub raw_active_tokens: usize,
    pub dilated_tokens: usize,
    pub bucket_tokens: usize,
    pub total_tokens: usize,
    pub pruned_steps: usize,
    pub refresh_performed: bool,
    pub refresh_unfrozen: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass_reason: Option<H3VideoRegioneBypassReason>,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_quadrant_mean_shift: f32,
    pub max_quadrant_channel_shift: f32,
    pub inactive_mean_energy: f32,
    pub p25_energy: f32,
    pub p50_energy: f32,
    pub p90_energy: f32,
    pub max_cell_energy: f32,
}

impl H3VideoRegioneTelemetry {
    pub fn bypassed(
        total_tokens: usize,
        probe_steps: usize,
        reason: H3VideoRegioneBypassReason,
        stats: &H3VideoRegioneStats,
        pruned_steps_before_unfreeze: usize,
        refresh_performed: bool,
        refresh_unfrozen: bool,
    ) -> Self {
        Self {
            pruned: false,
            probe_step: probe_steps.saturating_sub(1),
            probe_steps,
            probe_sigma: stats.probe_sigma,
            raw_active_tokens: stats.raw_active_tokens,
            dilated_tokens: stats.dilated_active_tokens,
            bucket_tokens: total_tokens,
            total_tokens,
            pruned_steps: pruned_steps_before_unfreeze,
            refresh_performed,
            refresh_unfrozen,
            bypass_reason: Some(reason),
            global_mean_shift: stats.global_mean_shift,
            max_channel_mean_shift: stats.max_channel_mean_shift,
            max_quadrant_mean_shift: stats.max_quadrant_mean_shift,
            max_quadrant_channel_shift: stats.max_quadrant_channel_shift,
            inactive_mean_energy: stats.inactive_mean_energy,
            p25_energy: stats.p25_energy,
            p50_energy: stats.p50_energy,
            p90_energy: stats.p90_energy,
            max_cell_energy: stats.max_cell_energy,
        }
    }

    pub fn pruned(
        stats: &H3VideoRegioneStats,
        probe_steps: usize,
        pruned_steps: usize,
        refresh_performed: bool,
    ) -> Self {
        Self {
            pruned: true,
            probe_step: probe_steps.saturating_sub(1),
            probe_steps,
            probe_sigma: stats.probe_sigma,
            raw_active_tokens: stats.raw_active_tokens,
            dilated_tokens: stats.dilated_active_tokens,
            bucket_tokens: stats.bucket_tokens,
            total_tokens: stats.total_tokens,
            pruned_steps,
            refresh_performed,
            refresh_unfrozen: false,
            bypass_reason: None,
            global_mean_shift: stats.global_mean_shift,
            max_channel_mean_shift: stats.max_channel_mean_shift,
            max_quadrant_mean_shift: stats.max_quadrant_mean_shift,
            max_quadrant_channel_shift: stats.max_quadrant_channel_shift,
            inactive_mean_energy: stats.inactive_mean_energy,
            p25_energy: stats.p25_energy,
            p50_energy: stats.p50_energy,
            p90_energy: stats.p90_energy,
            max_cell_energy: stats.max_cell_energy,
        }
    }
}

// ============================================================================
// Exact MiniMax-H3 Rectified-Flow Clean Estimate & Analytical BG Trajectory
// ============================================================================

/// Exact MiniMax-H3 data-ward rectified-flow clean estimate:
/// `x0_hat = x_t + (1 - t) * v_pred` (`x_t = t * x_0 + (1 - t) * eps`, `v = x_0 - eps`).
pub fn estimate_h3_x0_from_velocity_f32(x_t: &[f32], v_pred: &[f32], t: f32) -> Result<Vec<f32>> {
    if x_t.len() != v_pred.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "estimate_h3_x0_from_velocity_f32 len mismatch: x={} vs v={}",
            x_t.len(),
            v_pred.len()
        )));
    }
    if !t.is_finite() || !(0.0..=1.0).contains(&t) {
        return Err(MinimaxH3Error::Schedule(format!(
            "estimate_h3_x0_from_velocity_f32 invalid timestep t={t}"
        )));
    }
    let one_minus_t = f64::from(1.0_f32 - t);
    Ok(x_t
        .iter()
        .zip(v_pred.iter())
        .map(|(&xi, &vi)| (f64::from(xi) + one_minus_t * f64::from(vi)) as f32)
        .collect())
}

/// Exact MiniMax-H3 clean estimate `x0_hat` recovered from consecutive FP32 Euler states
/// `x_before = x(sigma)` and `x_after = x_before + dt * v`, where
/// `dt = euler_dt(sigma, sigma_next, t) = (1 - sigma_next / sigma) * (1 - t)`:
///
/// ```text
/// v      = (x_after - x_before) / dt
/// x0_hat = x_before + (1 - t) * v
/// ```
pub fn estimate_h3_x0_from_euler_step_f32(
    x_before: &[f32],
    x_after: &[f32],
    sigma: f32,
    sigma_next: f32,
    t: f32,
) -> Result<Vec<f32>> {
    if x_before.len() != x_after.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "estimate_h3_x0_from_euler_step_f32 len mismatch: before={} vs after={}",
            x_before.len(),
            x_after.len()
        )));
    }
    let dt = crate::runner::euler_dt(sigma, sigma_next, t);
    if !sigma.is_finite()
        || !sigma_next.is_finite()
        || !t.is_finite()
        || !dt.is_finite()
        || dt.abs() <= 1e-12
    {
        return Err(MinimaxH3Error::Schedule(format!(
            "estimate_h3_x0_from_euler_step_f32 invalid step params: sigma={sigma}, sigma_next={sigma_next}, t={t}, dt={dt}"
        )));
    }
    let scale = f64::from(1.0_f32 - t) / f64::from(dt);
    Ok(x_before
        .iter()
        .zip(x_after.iter())
        .map(|(&xb, &xa)| {
            let xb64 = f64::from(xb);
            (xb64 + scale * (f64::from(xa) - xb64)) as f32
        })
        .collect())
}

/// Exact MiniMax-H3 analytical background interpolation weights `(w_src, w_anchor)` advancing
/// a frozen background video token anchored at `(sigma_anchor, x_bg_anchor)` along the constant
/// data-ward flow velocity `v_bg = (z_src - x_bg_anchor) / sigma_anchor` toward `z_src` (`sigma = 0`, `t = 1`):
///
/// ```text
/// r           = clamp(sigma / sigma_anchor, 0, 1)
/// x_bg(sigma) = (1 - r) * z_src + r * x_bg_anchor
/// ```
///
/// Satisfies `x_bg(sigma_anchor) == x_bg_anchor` (0 discontinuity) and `x_bg(0.0) == z_src` (exact).
pub fn analytical_h3_bg_weights(sigma: f32, sigma_anchor: f32) -> Result<(f32, f32)> {
    if !sigma.is_finite()
        || !sigma_anchor.is_finite()
        || sigma_anchor <= 1e-12
        || sigma < -1e-6
    {
        return Err(MinimaxH3Error::Schedule(format!(
            "analytical_h3_bg_weights invalid sigma={sigma}, sigma_anchor={sigma_anchor}"
        )));
    }
    let r = (f64::from(sigma) / f64::from(sigma_anchor)).clamp(0.0, 1.0);
    Ok(((1.0 - r) as f32, r as f32))
}

/// Host FP32 reference implementation of `x_bg(sigma) = w_src * z_src_frozen + w_anchor * x_bg_anchor`.
pub fn interpolate_h3_bg_latent_f32(
    z_src_frozen: &[f32],
    x_bg_anchor: &[f32],
    sigma: f32,
    sigma_anchor: f32,
) -> Result<Vec<f32>> {
    if z_src_frozen.len() != x_bg_anchor.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "interpolate_h3_bg_latent_f32 len mismatch: z_src={} vs anchor={}",
            z_src_frozen.len(),
            x_bg_anchor.len()
        )));
    }
    let (w_src, w_anchor) = analytical_h3_bg_weights(sigma, sigma_anchor)?;
    Ok(z_src_frozen
        .iter()
        .zip(x_bg_anchor.iter())
        .map(|(&z, &a)| w_src * z + w_anchor * a)
        .collect())
}

// ============================================================================
// Pure-Rust 2D/3D Statistics, Morphology & Bucketing Helpers
// ============================================================================

/// 25%-trimmed interquartile mean (IQM) computed in place.
fn trimmed_mean_f32_in_place(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f32::total_cmp);
    let n = values.len();
    let trim = n / 4;
    let slice = if trim * 2 < n {
        &values[trim..n - trim]
    } else {
        values
    };
    let sum: f64 = slice.iter().map(|&v| f64::from(v)).sum();
    (sum / (slice.len().max(1) as f64)) as f32
}

/// Return `(p25, p50, p90)` percentiles of `values`.
fn energy_percentiles_f32(values: &[f32]) -> (f32, f32, f32) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let last = sorted.len() - 1;
    let at = |q: f64| -> f32 {
        let idx = ((last as f64) * q).round() as usize;
        sorted[idx.min(last)]
    };
    (at(0.25), at(0.50), at(0.90))
}

/// Snap `dilated_active` up to static `bucket_align`-aligned buckets
/// `{align(ceil(0.25 * N)), align(ceil(0.50 * N)), align(ceil(0.75 * N))}`,
/// cleanly returning `None` (auto-bypass to 100%) when `dilated_active > floor(max_active_fraction * N)`
/// or when no bucket leaves a meaningful frozen background (`b < N` and `b <= floor(0.80 * N)`).
pub fn choose_video_coarse_bucket(
    dilated_active: usize,
    total_tokens: usize,
    cfg: &H3VideoRegioneConfig,
) -> Option<usize> {
    if total_tokens < 2 || cfg.bucket_align == 0 {
        return None;
    }
    let max_active_tokens = ((total_tokens as f64) * cfg.max_active_fraction).floor() as usize;
    if dilated_active > max_active_tokens {
        return None;
    }
    let align = cfg.bucket_align;
    let b25 = total_tokens.div_ceil(4).checked_next_multiple_of(align);
    let b50 = total_tokens.div_ceil(2).checked_next_multiple_of(align);
    let b75 = total_tokens
        .saturating_mul(3)
        .div_ceil(4)
        .checked_next_multiple_of(align);
    let max_useful_bucket = total_tokens.saturating_mul(4) / 5;

    [b25, b50, b75]
        .into_iter()
        .flatten()
        .find(|&b| dilated_active <= b && b < total_tokens && b <= max_useful_bucket)
}

/// 3×3 spatial despeckle per latent frame, preserving any cell that has >= 1 active 8-connected
/// spatial neighbor on the same frame OR is active at the same `(y, x)` in an adjacent frame `f±1`.
fn despeckle_spacetime_3d(raw: &[bool], f_lat: usize, ph: usize, pw: usize) -> (Vec<bool>, usize) {
    let frame_tokens = ph * pw;
    let total = f_lat * frame_tokens;
    let mut out = vec![false; total];
    let mut kept = 0usize;
    for f in 0..f_lat {
        let f_off = f * frame_tokens;
        for y in 0..ph {
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(ph - 1);
            for x in 0..pw {
                let idx = f_off + y * pw + x;
                if !raw[idx] {
                    continue;
                }
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(pw - 1);
                let mut has_neighbor = (f > 0 && raw[idx - frame_tokens])
                    || (f + 1 < f_lat && raw[idx + frame_tokens]);
                if !has_neighbor {
                    'nb: for ny in y_lo..=y_hi {
                        let row_off = f_off + ny * pw;
                        for nx in x_lo..=x_hi {
                            let nidx = row_off + nx;
                            if nidx != idx && raw[nidx] {
                                has_neighbor = true;
                                break 'nb;
                            }
                        }
                    }
                }
                if has_neighbor {
                    out[idx] = true;
                    kept += 1;
                }
            }
        }
    }
    (out, kept)
}

/// 8-connected 2D hysteresis expansion on one latent frame (`ph × pw`).
fn hysteresis_expand_frame_2d(
    seeds: &[bool],
    energy: &[f32],
    ph: usize,
    pw: usize,
    low_thresh: f32,
) -> (Vec<bool>, usize) {
    let n = ph * pw;
    let mut active = seeds.to_vec();
    let mut queue = VecDeque::new();
    let mut count = 0usize;
    for (idx, &s) in seeds.iter().enumerate() {
        if s {
            count += 1;
            queue.push_back(idx);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let (y, x) = (idx / pw, idx % pw);
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(ph - 1);
        let x_lo = x.saturating_sub(1);
        let x_hi = (x + 1).min(pw - 1);
        for ny in y_lo..=y_hi {
            let row_off = ny * pw;
            for nx in x_lo..=x_hi {
                let nidx = row_off + nx;
                if !active[nidx] && energy[nidx] > low_thresh {
                    active[nidx] = true;
                    count += 1;
                    queue.push_back(nidx);
                }
            }
        }
    }
    debug_assert_eq!(active.len(), n);
    (active, count)
}

/// Temporal union/dilation across `[f - radius ..= f + radius]` (default `radius = 1` => 3-frame union).
fn dilate_temporal_3d(
    mask: &[bool],
    f_lat: usize,
    ph: usize,
    pw: usize,
    radius: usize,
) -> (Vec<bool>, usize) {
    let frame_tokens = ph * pw;
    if radius == 0 || f_lat <= 1 {
        let count = mask.iter().filter(|&&v| v).count();
        return (mask.to_vec(), count);
    }
    let mut out = vec![false; f_lat * frame_tokens];
    let mut count = 0usize;
    for f in 0..f_lat {
        let f_lo = f.saturating_sub(radius);
        let f_hi = (f + radius).min(f_lat - 1);
        let dst_off = f * frame_tokens;
        for cell in 0..frame_tokens {
            let mut any = false;
            for nf in f_lo..=f_hi {
                if mask[nf * frame_tokens + cell] {
                    any = true;
                    break;
                }
            }
            if any {
                out[dst_off + cell] = true;
                count += 1;
            }
        }
    }
    (out, count)
}

/// 2D Chebyshev dilation of radius `radius` on one frame (`ph × pw`).
fn dilate_spatial_frame_2d(mask: &[bool], ph: usize, pw: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || ph == 0 || pw == 0 {
        return mask.to_vec();
    }
    // Separable horizontal then vertical max-pass -> O(ph * pw) independent of radius.
    let mut horiz = vec![false; ph * pw];
    for y in 0..ph {
        let row = y * pw;
        for x in 0..pw {
            if mask[row + x] {
                let x_lo = x.saturating_sub(radius);
                let x_hi = (x + radius).min(pw - 1);
                for nx in x_lo..=x_hi {
                    horiz[row + nx] = true;
                }
            }
        }
    }
    let mut out = vec![false; ph * pw];
    for y in 0..ph {
        let row = y * pw;
        let y_lo = y.saturating_sub(radius);
        let y_hi = (y + radius).min(ph - 1);
        for x in 0..pw {
            if horiz[row + x] {
                for ny in y_lo..=y_hi {
                    out[ny * pw + x] = true;
                }
            }
        }
    }
    out
}

/// 3D 6-connected spacetime ring distance from every `seed == true` cell on `(f_lat, ph, pw)`.
fn bfs_ring_distance_3d(seed: &[bool], f_lat: usize, ph: usize, pw: usize) -> Vec<u32> {
    let frame_tokens = ph * pw;
    let total = f_lat * frame_tokens;
    let mut dist = vec![u32::MAX; total];
    let mut queue = VecDeque::new();
    for (idx, &is_seed) in seed.iter().enumerate() {
        if is_seed {
            dist[idx] = 0;
            queue.push_back(idx);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let next_d = dist[idx].saturating_add(1);
        let f = idx / frame_tokens;
        let rem = idx % frame_tokens;
        let y = rem / pw;
        let x = rem % pw;
        if f > 0 {
            let n = idx - frame_tokens;
            if dist[n] == u32::MAX {
                dist[n] = next_d;
                queue.push_back(n);
            }
        }
        if f + 1 < f_lat {
            let n = idx + frame_tokens;
            if dist[n] == u32::MAX {
                dist[n] = next_d;
                queue.push_back(n);
            }
        }
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(ph - 1);
        let x_lo = x.saturating_sub(1);
        let x_hi = (x + 1).min(pw - 1);
        let f_off = f * frame_tokens;
        for ny in y_lo..=y_hi {
            let row_off = f_off + ny * pw;
            for nx in x_lo..=x_hi {
                let n = row_off + nx;
                if dist[n] == u32::MAX {
                    dist[n] = next_d;
                    queue.push_back(n);
                }
            }
        }
    }
    dist
}

fn build_partition_indices(
    active: &[bool],
    bucket_tokens: usize,
) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
    let total = active.len();
    let mut active_indices = Vec::with_capacity(bucket_tokens);
    let mut frozen_indices = Vec::with_capacity(total.saturating_sub(bucket_tokens));
    let mut scatter_inv_perm = vec![0i32; total];
    for (idx, &is_act) in active.iter().enumerate() {
        let idx_i32 = i32::try_from(idx)
            .map_err(|_| MinimaxH3Error::Geometry(format!("token index {idx} overflows i32")))?;
        if is_act {
            let pos = active_indices.len() as i32;
            active_indices.push(idx_i32);
            scatter_inv_perm[idx] = pos;
        } else {
            let pos = (bucket_tokens + frozen_indices.len()) as i32;
            frozen_indices.push(idx_i32);
            scatter_inv_perm[idx] = pos;
        }
    }
    Ok((active_indices, frozen_indices, scatter_inv_perm))
}

/// Encode 1D `i32` token indices as a contiguous `[indices.len()] DType::I32` [`HostTensor`].
pub fn i32_vec_to_host_tensor(indices: &[i32]) -> strassen::prelude::Result<HostTensor> {
    let mut bytes = Vec::with_capacity(indices.len().saturating_mul(4));
    for &idx in indices {
        bytes.extend_from_slice(&idx.to_le_bytes());
    }
    HostTensor::from_raw(TensorDesc::contiguous(vec![indices.len()], DType::I32), bytes)
}

/// Convert [`MinimaxH3Error`] into [`AuthorError::InvalidOp`].
pub(crate) fn video_regione_author_err(op: &str, err: MinimaxH3Error) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: err.to_string(),
    }
}

struct SpacetimeFieldMetrics {
    global_mean_shift: f32,
    max_channel_mean_shift: f32,
    max_quadrant_mean_shift: f32,
    max_quadrant_channel_shift: f32,
    energy: Vec<f32>,
    p25_energy: f32,
    p50_energy: f32,
    p90_energy: f32,
    max_cell_energy: f32,
}

/// Compute finiteness, per-channel source scale, whole/per-frame mean shifts, 4-quadrant IQM
/// directional side-lighting shifts, and per-frame IQM DC-centered normalized RMS L2 energies.
/// Returns `Ok(None)` if any non-finite value is encountered.
fn analyze_spacetime_diff_field(
    x0_hat: &[f32],
    z_src: &[f32],
    f_lat: usize,
    ph: usize,
    pw: usize,
    channels: usize,
) -> Option<SpacetimeFieldMetrics> {
    let frame_tokens = ph * pw;
    let total_tokens = f_lat * frame_tokens;
    let inv_n = 1.0_f64 / (total_tokens as f64);

    // 1. Finiteness + clip-wide source mean/variance & x0_hat mean (FP64 accum).
    let mut sum_src = vec![0.0_f64; channels];
    let mut sum_out = vec![0.0_f64; channels];
    for t in 0..total_tokens {
        let off = t * channels;
        let s_row = &z_src[off..off + channels];
        let o_row = &x0_hat[off..off + channels];
        for c in 0..channels {
            let (s, o) = (s_row[c], o_row[c]);
            if !s.is_finite() || !o.is_finite() {
                return None;
            }
            sum_src[c] += f64::from(s);
            sum_out[c] += f64::from(o);
        }
    }
    let mut mean_src = vec![0.0_f64; channels];
    let mut mean_out = vec![0.0_f64; channels];
    for c in 0..channels {
        mean_src[c] = sum_src[c] * inv_n;
        mean_out[c] = sum_out[c] * inv_n;
    }
    let mut var_src = vec![0.0_f64; channels];
    for t in 0..total_tokens {
        let s_row = &z_src[t * channels..(t + 1) * channels];
        for c in 0..channels {
            let d = f64::from(s_row[c]) - mean_src[c];
            var_src[c] += d * d;
        }
    }
    for v in &mut var_src {
        *v *= inv_n;
    }

    let global_std = (var_src.iter().sum::<f64>() / (channels as f64)).sqrt();
    let mut inv_scale = vec![0.0_f32; channels];
    let mut clip_shift_sq = 0.0_f64;
    let mut max_channel_mean_shift = 0.0_f32;
    for c in 0..channels {
        let scale = var_src[c].sqrt().max(global_std * 0.25).max(0.5);
        inv_scale[c] = (1.0 / scale) as f32;
        let dm = (mean_out[c] - mean_src[c]) / scale;
        clip_shift_sq += dm * dm;
        max_channel_mean_shift = max_channel_mean_shift.max(dm.abs() as f32);
    }
    let mut global_mean_shift = (clip_shift_sq / (channels as f64)).sqrt() as f32;

    // Also inspect per-latent-frame mean shift so single-moment flashes/cuts cannot hide in clip mean.
    let inv_frame = 1.0_f64 / (frame_tokens as f64);
    let mut frame_sum_diff = vec![0.0_f64; channels];
    for f in 0..f_lat {
        frame_sum_diff.fill(0.0);
        let f_off = f * frame_tokens;
        for local in 0..frame_tokens {
            let off = (f_off + local) * channels;
            let s_row = &z_src[off..off + channels];
            let o_row = &x0_hat[off..off + channels];
            for c in 0..channels {
                frame_sum_diff[c] += f64::from(o_row[c]) - f64::from(s_row[c]);
            }
        }
        let mut f_sq = 0.0_f64;
        for c in 0..channels {
            let dm = frame_sum_diff[c] * inv_frame * f64::from(inv_scale[c]);
            f_sq += dm * dm;
            max_channel_mean_shift = max_channel_mean_shift.max(dm.abs() as f32);
        }
        let f_rms = (f_sq / (channels as f64)).sqrt() as f32;
        global_mean_shift = global_mean_shift.max(f_rms);
    }

    // 2. Per-latent-frame 4-quadrant (2×2 spatial grid) IQM directional side-lighting guard:
    //    using 25%-trimmed IQM per quadrant catches directional spotlights / side-lights shifting
    //    a whole quadrant while remaining immune to a localized actor occupying < 30% of one quadrant.
    let mut max_quadrant_mean_shift = 0.0_f32;
    let mut max_quadrant_channel_shift = 0.0_f32;
    if ph >= 4 && pw >= 4 {
        let mid_y = ph / 2;
        let mid_x = pw / 2;
        let quads = [
            (0..mid_y, 0..mid_x),
            (0..mid_y, mid_x..pw),
            (mid_y..ph, 0..mid_x),
            (mid_y..ph, mid_x..pw),
        ];
        let mut q_scratch = Vec::with_capacity((ph - mid_y) * (pw - mid_x));
        for f in 0..f_lat {
            let f_off = f * frame_tokens;
            for (yr, xr) in &quads {
                let q_tokens = yr.len() * xr.len();
                if q_tokens < 4 {
                    continue;
                }
                let mut q_sq = 0.0_f64;
                for (c, &inv_s) in inv_scale.iter().enumerate() {
                    q_scratch.clear();
                    for y in yr.clone() {
                        let row_off = f_off + y * pw;
                        for x in xr.clone() {
                            let idx = (row_off + x) * channels + c;
                            q_scratch.push(x0_hat[idx] - z_src[idx]);
                        }
                    }
                    let iqm = trimmed_mean_f32_in_place(&mut q_scratch);
                    let dm = f64::from(iqm) * f64::from(inv_s);
                    q_sq += dm * dm;
                    max_quadrant_channel_shift = max_quadrant_channel_shift.max(dm.abs() as f32);
                }
                let q_rms = (q_sq / (channels as f64)).sqrt() as f32;
                max_quadrant_mean_shift = max_quadrant_mean_shift.max(q_rms);
            }
        }
    }

    // 3. Per-latent-frame IQM 25%-trimmed DC-centered normalized RMS L2 per-token energy.
    let inv_c = 1.0_f32 / (channels as f32);
    let mut energy = vec![0.0_f32; total_tokens];
    let mut dc_bias = vec![0.0_f32; channels];
    let mut diff_scratch = vec![0.0_f32; frame_tokens];
    let mut max_cell_energy = 0.0_f32;

    for f in 0..f_lat {
        let f_off = f * frame_tokens;
        for (c, bias_slot) in dc_bias.iter_mut().enumerate() {
            for (local, diff_slot) in diff_scratch.iter_mut().enumerate() {
                let idx = (f_off + local) * channels + c;
                *diff_slot = x0_hat[idx] - z_src[idx];
            }
            *bias_slot = trimmed_mean_f32_in_place(&mut diff_scratch);
        }
        for local in 0..frame_tokens {
            let tok = f_off + local;
            let off = tok * channels;
            let s_row = &z_src[off..off + channels];
            let o_row = &x0_hat[off..off + channels];
            let mut sq = 0.0_f32;
            for c in 0..channels {
                let d = (o_row[c] - s_row[c] - dc_bias[c]) * inv_scale[c];
                sq += d * d;
            }
            let e = (sq * inv_c).sqrt();
            energy[tok] = e;
            if e > max_cell_energy {
                max_cell_energy = e;
            }
        }
    }

    let (p25_energy, p50_energy, p90_energy) = energy_percentiles_f32(&energy);
    Some(SpacetimeFieldMetrics {
        global_mean_shift,
        max_channel_mean_shift,
        max_quadrant_mean_shift,
        max_quadrant_channel_shift,
        energy,
        p25_energy,
        p50_energy,
        p90_energy,
        max_cell_energy,
    })
}

/// Partition packed `[f_lat * ph * pw, channels]` probe clean estimate `x0_hat` vs clean source
/// plate latent `z_src` into a static coarse 3D spacetime bucket (`25% / 50% / 75%`) or return
/// a strict auto-bypass decision.
pub fn select_video_regione_partition(
    x0_hat: &[f32],
    z_src: &[f32],
    f_lat: usize,
    ph: usize,
    pw: usize,
    channels: usize,
    cfg: &H3VideoRegioneConfig,
) -> Result<H3VideoRegioneDecision> {
    cfg.validate()?;
    let frame_tokens = ph
        .checked_mul(pw)
        .ok_or_else(|| MinimaxH3Error::Geometry("frame token grid overflow".into()))?;
    let total_tokens = f_lat
        .checked_mul(frame_tokens)
        .ok_or_else(|| MinimaxH3Error::Geometry("3D spacetime token grid overflow".into()))?;
    if total_tokens == 0 || channels == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "select_video_regione_partition requires non-empty grid ({f_lat}x{ph}x{pw}x{channels})"
        )));
    }
    let expected = total_tokens
        .checked_mul(channels)
        .ok_or_else(|| MinimaxH3Error::Geometry("latent element count overflow".into()))?;
    if x0_hat.len() != expected || z_src.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "select_video_regione_partition len mismatch: x0_hat={}, z_src={}, expected={expected}",
            x0_hat.len(),
            z_src.len()
        )));
    }

    let make_stats = |raw_active_tokens,
                      despeckled_active_tokens,
                      hysteresis_active_tokens,
                      temporal_active_tokens,
                      dilated_active_tokens,
                      bucket_tokens,
                      global_mean_shift,
                      max_channel_mean_shift,
                      max_quadrant_mean_shift,
                      max_quadrant_channel_shift,
                      inactive_mean_energy,
                      p25_energy,
                      p50_energy,
                      p90_energy,
                      max_cell_energy| {
        H3VideoRegioneStats {
            total_tokens,
            raw_active_tokens,
            despeckled_active_tokens,
            hysteresis_active_tokens,
            temporal_active_tokens,
            dilated_active_tokens,
            bucket_tokens,
            frozen_tokens: total_tokens.saturating_sub(bucket_tokens),
            probe_sigma: 0.0,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            max_quadrant_channel_shift,
            inactive_mean_energy,
            p25_energy,
            p50_energy,
            p90_energy,
            max_cell_energy,
        }
    };

    if choose_video_coarse_bucket(1, total_tokens, cfg).is_none() {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::TooFewTokens,
            stats: make_stats(
                0, 0, 0, 0, 0, total_tokens, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ),
        });
    }

    let Some(field) = analyze_spacetime_diff_field(x0_hat, z_src, f_lat, ph, pw, channels) else {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::NonFiniteLatent,
            stats: make_stats(
                0,
                0,
                0,
                0,
                0,
                total_tokens,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
            ),
        });
    };

    let bg_floor = field.p50_energy.min(cfg.max_inactive_mean_energy);
    let eff_core_threshold = cfg
        .cell_energy_threshold
        .max(bg_floor + cfg.bg_core_margin)
        .max(bg_floor * DEFAULT_H3_REGIONE_BG_CORE_MULTIPLIER);
    let eff_subtle_threshold = cfg
        .subtle_cell_energy_threshold
        .max(bg_floor + cfg.bg_subtle_margin)
        .max(bg_floor * DEFAULT_H3_REGIONE_BG_SUBTLE_MULTIPLIER)
        .min(eff_core_threshold);

    let mut raw_active = vec![false; total_tokens];
    let mut raw_active_tokens = 0usize;
    let mut base_core_tokens = 0usize;
    for (t, &e) in field.energy.iter().enumerate() {
        if e > cfg.cell_energy_threshold {
            base_core_tokens += 1;
        }
        if e > eff_core_threshold {
            raw_active[t] = true;
            raw_active_tokens += 1;
        }
    }

    // Whole-frame / per-frame global lighting/scene-cut guard.
    if field.global_mean_shift > cfg.max_global_mean_shift
        || field.max_channel_mean_shift > cfg.max_channel_mean_shift
    {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::GlobalMeanShift,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                0,
                0,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                field.p50_energy,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    }

    // 4-quadrant directional side-lighting / spotlight guard.
    if field.max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
        || field.max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
    {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::QuadrantMeanShift,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                0,
                0,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                field.p50_energy,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    }

    // High median background noise floor guard.
    if field.p50_energy > cfg.max_inactive_mean_energy {
        let mean_all = (field.energy.iter().map(|&v| f64::from(v)).sum::<f64>()
            / total_tokens as f64) as f32;
        let reason = if field.p25_energy <= cfg.max_inactive_mean_energy
            && (base_core_tokens as f64 / total_tokens as f64) > cfg.max_active_fraction
        {
            H3VideoRegioneBypassReason::ActiveFractionExceeded
        } else {
            H3VideoRegioneBypassReason::BackgroundEnergyExceeded
        };
        return Ok(H3VideoRegioneDecision::Bypass {
            reason,
            stats: make_stats(
                base_core_tokens,
                0,
                0,
                0,
                0,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                mean_all,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    }

    if (raw_active_tokens as f64 / total_tokens as f64) > cfg.max_active_fraction {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::ActiveFractionExceeded,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                0,
                0,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                field.p50_energy,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    }

    if raw_active_tokens == 0 {
        let reason = if field.max_cell_energy > cfg.identity_energy_epsilon
            || field.global_mean_shift > cfg.identity_energy_epsilon
        {
            H3VideoRegioneBypassReason::SubtleBelowThreshold
        } else {
            H3VideoRegioneBypassReason::NoActiveCore
        };
        return Ok(H3VideoRegioneDecision::Bypass {
            reason,
            stats: make_stats(
                0,
                0,
                0,
                0,
                0,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                field.p50_energy,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    }

    // 3×3 spatial despeckle (with temporal persistence check).
    let (despeckled, despeckled_active_tokens) = despeckle_spacetime_3d(&raw_active, f_lat, ph, pw);
    if despeckled_active_tokens == 0 {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::SubtleBelowThreshold,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                0,
                0,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                field.p50_energy,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    }

    // Per-frame 8-connected 2D hysteresis expansion.
    let mut hyst_active = vec![false; total_tokens];
    let mut hysteresis_active_tokens = 0usize;
    for f in 0..f_lat {
        let f_off = f * frame_tokens;
        let (frame_h, cnt) = hysteresis_expand_frame_2d(
            &despeckled[f_off..f_off + frame_tokens],
            &field.energy[f_off..f_off + frame_tokens],
            ph,
            pw,
            eff_subtle_threshold,
        );
        hyst_active[f_off..f_off + frame_tokens].copy_from_slice(&frame_h);
        hysteresis_active_tokens += cnt;
    }

    // Temporal 3-frame union/dilation (`t-1, t, t+1`) bridging fast-moving limbs/hands.
    let (temporal_active, temporal_active_tokens) =
        dilate_temporal_3d(&hyst_active, f_lat, ph, pw, cfg.temporal_halo_frames);

    // Spatial cast-shadow dilation per latent frame.
    let mut active = vec![false; total_tokens];
    let mut dilated_active_tokens = 0usize;
    for f in 0..f_lat {
        let f_off = f * frame_tokens;
        let frame_d = dilate_spatial_frame_2d(
            &temporal_active[f_off..f_off + frame_tokens],
            ph,
            pw,
            cfg.spatial_halo_tokens,
        );
        dilated_active_tokens += frame_d.iter().filter(|&&v| v).count();
        active[f_off..f_off + frame_tokens].copy_from_slice(&frame_d);
    }

    let Some(bucket_tokens) = choose_video_coarse_bucket(dilated_active_tokens, total_tokens, cfg)
    else {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::ActiveFractionExceeded,
            stats: make_stats(
                raw_active_tokens,
                despeckled_active_tokens,
                hysteresis_active_tokens,
                temporal_active_tokens,
                dilated_active_tokens,
                total_tokens,
                field.global_mean_shift,
                field.max_channel_mean_shift,
                field.max_quadrant_mean_shift,
                field.max_quadrant_channel_shift,
                field.p50_energy,
                field.p25_energy,
                field.p50_energy,
                field.p90_energy,
                field.max_cell_energy,
            ),
        });
    };

    // Fill `bucket_tokens - dilated_active_tokens` slack with highest-energy real 3D border tokens.
    let slack = bucket_tokens.saturating_sub(dilated_active_tokens);
    if slack > 0 {
        let dist = bfs_ring_distance_3d(&active, f_lat, ph, pw);
        let band_width = (cfg.spatial_halo_tokens.max(2)) as u32;
        let mut candidates: Vec<(u32, f32, u32, usize)> =
            Vec::with_capacity(total_tokens.saturating_sub(dilated_active_tokens));
        for (idx, &is_act) in active.iter().enumerate() {
            if !is_act {
                let d = dist[idx];
                let band = d.saturating_sub(1) / band_width;
                candidates.push((band, field.energy[idx], d, idx));
            }
        }
        let cmp = |a: &(u32, f32, u32, usize), b: &(u32, f32, u32, usize)| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        };
        if slack < candidates.len() {
            candidates.select_nth_unstable_by(slack, cmp);
            candidates.truncate(slack);
        }
        for &(_, _, _, idx) in &candidates {
            active[idx] = true;
        }
    }

    // Final frozen-background drift / subtle-tail guard on truly frozen `!active` slots.
    let (mut frozen_count, mut frozen_subtle_count, mut frozen_energy_sum) =
        (0usize, 0usize, 0.0_f64);
    for (idx, &is_act) in active.iter().enumerate() {
        if !is_act {
            let e = field.energy[idx];
            frozen_count += 1;
            frozen_energy_sum += f64::from(e);
            if e > eff_subtle_threshold {
                frozen_subtle_count += 1;
            }
        }
    }
    let inactive_mean_energy = if frozen_count > 0 {
        (frozen_energy_sum / frozen_count as f64) as f32
    } else {
        0.0
    };
    let inactive_subtle_frac = if frozen_count > 0 {
        frozen_subtle_count as f64 / frozen_count as f64
    } else {
        0.0
    };
    let stats = make_stats(
        raw_active_tokens,
        despeckled_active_tokens,
        hysteresis_active_tokens,
        temporal_active_tokens,
        dilated_active_tokens,
        bucket_tokens,
        field.global_mean_shift,
        field.max_channel_mean_shift,
        field.max_quadrant_mean_shift,
        field.max_quadrant_channel_shift,
        inactive_mean_energy,
        field.p25_energy,
        field.p50_energy,
        field.p90_energy,
        field.max_cell_energy,
    );
    if inactive_mean_energy > cfg.max_inactive_mean_energy
        || inactive_subtle_frac > cfg.max_inactive_subtle_fraction
    {
        return Ok(H3VideoRegioneDecision::Bypass {
            reason: H3VideoRegioneBypassReason::BackgroundEnergyExceeded,
            stats,
        });
    }

    let (active_indices, frozen_indices, scatter_inv_perm) =
        build_partition_indices(&active, bucket_tokens)?;
    Ok(H3VideoRegioneDecision::Prune(H3VideoRegionePartition {
        f_lat,
        ph,
        pw,
        active_indices,
        frozen_indices,
        scatter_inv_perm,
        active_mask_3d: active,
        stats,
    }))
}

/// Mid-schedule refresh safety guard: re-verify that the frozen background region (`!active_mask_3d`)
/// has NOT drifted past global, 4-quadrant, or per-token energy thresholds on the refresh step's
/// full-canvas `x0_hat`. Returns `Ok(())` if safe to stay pruned, or `Err(bypass_reason)` to
/// unfreeze immediately back to 100% full-canvas denoising.
#[allow(clippy::too_many_arguments)]
pub fn verify_frozen_background_at_refresh(
    x0_hat: &[f32],
    z_src: &[f32],
    partition: &H3VideoRegionePartition,
    channels: usize,
    cfg: &H3VideoRegioneConfig,
) -> std::result::Result<(), H3VideoRegioneBypassReason> {
    let total = partition.active_mask_3d.len();
    if x0_hat.len() != total * channels || z_src.len() != total * channels {
        return Err(H3VideoRegioneBypassReason::RefreshDrift);
    }
    let Some(field) = analyze_spacetime_diff_field(
        x0_hat,
        z_src,
        partition.f_lat,
        partition.ph,
        partition.pw,
        channels,
    ) else {
        return Err(H3VideoRegioneBypassReason::NonFiniteLatent);
    };
    if field.global_mean_shift > cfg.max_global_mean_shift
        || field.max_channel_mean_shift > cfg.max_channel_mean_shift
    {
        return Err(H3VideoRegioneBypassReason::GlobalMeanShift);
    }
    if field.max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
        || field.max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
    {
        return Err(H3VideoRegioneBypassReason::QuadrantMeanShift);
    }
    let bg_floor = field.p50_energy.min(cfg.max_inactive_mean_energy);
    let eff_subtle_threshold = cfg
        .subtle_cell_energy_threshold
        .max(bg_floor + cfg.bg_subtle_margin)
        .max(bg_floor * DEFAULT_H3_REGIONE_BG_SUBTLE_MULTIPLIER);

    let (mut frozen_cnt, mut subtle_cnt, mut sum_e) = (0usize, 0usize, 0.0_f64);
    for &idx_i32 in &partition.frozen_indices {
        let idx = idx_i32 as usize;
        let e = field.energy[idx];
        frozen_cnt += 1;
        sum_e += f64::from(e);
        if e > eff_subtle_threshold {
            subtle_cnt += 1;
        }
    }
    if frozen_cnt == 0 {
        return Err(H3VideoRegioneBypassReason::RefreshDrift);
    }
    let mean_e = (sum_e / frozen_cnt as f64) as f32;
    let subtle_frac = subtle_cnt as f64 / frozen_cnt as f64;
    if mean_e > cfg.max_inactive_mean_energy || subtle_frac > cfg.max_inactive_subtle_fraction {
        return Err(H3VideoRegioneBypassReason::RefreshDrift);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MinimaxH3Scheduler;

    fn synthetic_video_z_src(f_lat: usize, ph: usize, pw: usize, c: usize) -> Vec<f32> {
        let total = f_lat * ph * pw;
        let mut out = vec![0.0_f32; total * c];
        for t in 0..total {
            for ch in 0..c {
                let phase = ((t * 17 + ch * 31) % 97) as f32 / 97.0;
                out[t * c + ch] = (phase * std::f32::consts::TAU).sin() * 1.25;
            }
        }
        out
    }

    fn verify_partition_invariants(p: &H3VideoRegionePartition, total: usize, align: usize) {
        assert_eq!(p.active_indices.len(), p.stats.bucket_tokens);
        assert_eq!(p.frozen_indices.len(), p.stats.frozen_tokens);
        assert_eq!(p.active_indices.len() + p.frozen_indices.len(), total);
        assert!(p.active_indices.len().is_multiple_of(align));
        assert!(p.active_indices.windows(2).all(|w| w[0] < w[1]));
        assert!(p.frozen_indices.windows(2).all(|w| w[0] < w[1]));

        let mut seen = vec![false; total];
        for &a in &p.active_indices {
            let u = a as usize;
            assert!(!seen[u], "duplicate active index {u}");
            assert!(p.active_mask_3d[u]);
            seen[u] = true;
        }
        for &f in &p.frozen_indices {
            let u = f as usize;
            assert!(!seen[u], "overlap or duplicate frozen index {u}");
            assert!(!p.active_mask_3d[u]);
            seen[u] = true;
        }
        assert!(seen.into_iter().all(|v| v));

        // Verify gather(concat([active, frozen]), scatter_inv_perm) == [0..N].
        let mut merged = Vec::with_capacity(total);
        merged.extend_from_slice(&p.active_indices);
        merged.extend_from_slice(&p.frozen_indices);
        for orig in 0..total {
            assert_eq!(merged[p.scatter_inv_perm[orig] as usize], orig as i32);
        }
    }

    #[test]
    fn h3_x0_hat_and_analytical_bg_trajectory_match_exact_dataward_euler_and_recover_z_src() {
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        let probe_step = 3usize; // Step 3, sigma ≈ 0.9524, t ≈ 0.0476
        let sigma = sched.video.sigmas[probe_step];
        let sigma_next = sched.video.sigmas[probe_step + 1];
        let t = sched.video.timesteps[probe_step];
        let dt = crate::runner::euler_dt(sigma, sigma_next, t);

        let x0_true: Vec<f32> = (0..192).map(|i| ((i as f32) * 0.13).cos() * 1.8).collect();
        let eps: Vec<f32> = (0..192).map(|i| ((i as f32) * 0.29 + 0.7).sin() * 1.1).collect();

        // Exact MiniMax-H3 forward trajectory: x_t = t * x_0 + (1 - t) * eps, v = x_0 - eps.
        let x_before = MinimaxH3Scheduler::scale_noise(&x0_true, &eps, t).unwrap();
        let v_true: Vec<f32> = x0_true.iter().zip(&eps).map(|(&z, &e)| z - e).collect();
        // Exact data-ward Euler update from `runner.rs::euler_dt` / `multi_stream.rs`.
        let x_after: Vec<f32> = x_before
            .iter()
            .zip(&v_true)
            .map(|(&xb, &v)| xb + dt * v)
            .collect();

        let x0_direct = estimate_h3_x0_from_velocity_f32(&x_before, &v_true, t).unwrap();
        let x0_euler =
            estimate_h3_x0_from_euler_step_f32(&x_before, &x_after, sigma, sigma_next, t).unwrap();

        for i in 0..x0_true.len() {
            assert!(
                (x0_direct[i] - x0_true[i]).abs() < 1e-5,
                "direct x0_hat mismatch at {i}: {} vs {}",
                x0_direct[i],
                x0_true[i]
            );
            assert!(
                (x0_euler[i] - x0_true[i]).abs() < 1e-4,
                "euler-recovered x0_hat mismatch at {i}: {} vs {}",
                x0_euler[i],
                x0_true[i]
            );
        }

        // Exact analytical frozen background trajectory from Step 4 (sigma_anchor) down to sigma = 0.
        let anchor_step = 4usize;
        let sigma_anchor = sched.video.sigmas[anchor_step];
        let z_src = vec![0.4_f32, -1.2, 2.5, -0.75, 0.0, 1.1, -0.3, 0.9];
        let x_anchor = vec![-0.8_f32, 0.5, -1.1, 1.4, 0.6, -0.9, 1.3, -0.2];
        // Constant data-ward flow velocity toward z_src: v_bg = (z_src - x_anchor) / sigma_anchor.
        let v_bg: Vec<f64> = z_src
            .iter()
            .zip(&x_anchor)
            .map(|(&z, &xa)| (f64::from(z) - f64::from(xa)) / f64::from(sigma_anchor))
            .collect();

        let mut x_euler: Vec<f64> = x_anchor.iter().map(|&v| f64::from(v)).collect();
        for step in anchor_step..sched.num_evaluations() {
            let s_cur = sched.video.sigmas[step];
            let closed =
                interpolate_h3_bg_latent_f32(&z_src, &x_anchor, s_cur, sigma_anchor).unwrap();
            for i in 0..z_src.len() {
                assert!(
                    (f64::from(closed[i]) - x_euler[i]).abs() < 1e-5,
                    "step {step} idx {i}: closed={} vs euler={}",
                    closed[i],
                    x_euler[i]
                );
            }
            let step_dt = f64::from(crate::runner::euler_dt(
                s_cur,
                sched.video.sigmas[step + 1],
                sched.video.timesteps[step],
            ));
            for i in 0..z_src.len() {
                x_euler[i] += step_dt * v_bg[i];
            }
        }
        // Endpoint at sigma = 0.0 (t = 1.0) recovers z_src to < 1e-6 (exact!).
        let at_zero = interpolate_h3_bg_latent_f32(&z_src, &x_anchor, 0.0, sigma_anchor).unwrap();
        for i in 0..z_src.len() {
            assert!((at_zero[i] - z_src[i]).abs() < 1e-6);
            assert!((x_euler[i] - f64::from(z_src[i])).abs() < 1e-5);
        }
        let at_anchor =
            interpolate_h3_bg_latent_f32(&z_src, &x_anchor, sigma_anchor, sigma_anchor).unwrap();
        assert_eq!(at_anchor, x_anchor);
    }

    #[test]
    fn spacetime_3d_partition_despeckles_bridges_fast_motion_and_hits_coarse_bucket() {
        let cfg = H3VideoRegioneConfig::default();
        // 8 latent frames × 16 × 16 = 2048 tokens (96 patch channels, matching H3 24 * 4).
        let (f_lat, ph, pw, c) = (8, 16, 16, 96);
        let z_src = synthetic_video_z_src(f_lat, ph, pw, c);
        let mut x0_hat = z_src.clone();

        // Localized moving actor moving right across frames (3×3 core -> ~3.5% raw active).
        for f in 0..f_lat {
            let x0 = 2 + f;
            for y in 6..9 {
                for x in x0..(x0 + 3) {
                    let tok = (f * ph + y) * pw + x;
                    let off = tok * c;
                    for ch in 0..c {
                        let sign = if (f + y + x + ch) % 2 == 0 { 1.0 } else { -1.0 };
                        x0_hat[off + ch] += sign * 1.6;
                    }
                }
            }
        }
        // Plant an isolated 1-cell single-frame noise speck at far corner (f=4, y=0, x=15).
        let speck_tok = (4 * ph) * pw + 15;
        for ch in 0..c {
            let sign = if ch % 2 == 0 { 1.0 } else { -1.0 };
            x0_hat[speck_tok * c + ch] += sign * 1.8;
        }

        let dec = select_video_regione_partition(&x0_hat, &z_src, f_lat, ph, pw, c, &cfg).unwrap();
        let H3VideoRegioneDecision::Prune(p) = dec else {
            panic!("expected localized moving actor to prune into 25% bucket, got {dec:?}");
        };
        verify_partition_invariants(&p, f_lat * ph * pw, 128);
        assert_eq!(p.stats.bucket_tokens, 512, "25% of 2048 == 512");
        assert!(
            p.stats.despeckled_active_tokens < p.stats.raw_active_tokens,
            "isolated 1-cell speck must be despeckled before dilation"
        );
        // Temporal 3-frame union: actor at frame 3 occupies x=5..8, so frame 2 MUST cover x=7
        // (next frame's leading limb position) even before spatial dilation!
        let lead_tok = (2 * ph + 7) * pw + 7;
        assert!(
            p.active_mask_3d[lead_tok],
            "temporal t+1 union must protect fast-moving limb position on frame 2"
        );

        // Bitmask checkpoint round-trip must reconstruct the exact same partition deterministically.
        let ckpt = H3VideoRegioneCheckpointMeta::from_partition(&p, 4);
        assert_eq!(ckpt.active_bits.len(), (f_lat * ph * pw).div_ceil(8));
        let restored = ckpt.restore_partition().unwrap().unwrap();
        assert_eq!(restored.active_indices, p.active_indices);
        assert_eq!(restored.frozen_indices, p.frozen_indices);
        assert_eq!(restored.scatter_inv_perm, p.scatter_inv_perm);
        assert_eq!(restored.active_mask_3d, p.active_mask_3d);
    }

    #[test]
    fn directional_side_lighting_quadrant_and_global_cuts_auto_bypass() {
        let cfg = H3VideoRegioneConfig::default();
        let (f_lat, ph, pw, c) = (4, 16, 16, 96);
        let z_src = synthetic_video_z_src(f_lat, ph, pw, c);

        // 1. Directional stage spotlight hitting ONLY the left half (x < pw/2):
        //    Whole-frame RMS mean shift is ~0.48 (< 0.60!), so it WOULD sneak past whole-frame
        //    mean shift — MUST be caught by the 4-quadrant IQM guard (`QuadrantMeanShift`)!
        let mut side_light = z_src.clone();
        for f in 0..f_lat {
            for y in 0..ph {
                for x in 0..(pw / 2) {
                    let off = ((f * ph + y) * pw + x) * c;
                    for ch in 0..c {
                        side_light[off + ch] += 0.90;
                    }
                }
            }
        }
        let side_dec =
            select_video_regione_partition(&side_light, &z_src, f_lat, ph, pw, c, &cfg).unwrap();
        assert_eq!(
            side_dec.bypass_reason(),
            Some(H3VideoRegioneBypassReason::QuadrantMeanShift),
            "directional side-light must trigger QuadrantMeanShift auto-bypass, got {side_dec:?}"
        );
        assert!(
            side_dec.stats().global_mean_shift < cfg.max_global_mean_shift,
            "test verifies side-light stays below whole-frame cap ({}) and is caught by quadrant guard ({})",
            side_dec.stats().global_mean_shift,
            side_dec.stats().max_quadrant_mean_shift
        );

        // 2. Global lighting / scene cut across whole frame -> GlobalMeanShift.
        let mut global_cut = z_src.clone();
        for v in &mut global_cut {
            *v += 1.1;
        }
        assert_eq!(
            select_video_regione_partition(&global_cut, &z_src, f_lat, ph, pw, c, &cfg)
                .unwrap()
                .bypass_reason(),
            Some(H3VideoRegioneBypassReason::GlobalMeanShift)
        );

        // 3. Large edit covering > 60% of tokens -> ActiveFractionExceeded.
        let mut large_edit = z_src.clone();
        for f in 0..f_lat {
            for y in 0..11 {
                for x in 0..pw {
                    let off = ((f * ph + y) * pw + x) * c;
                    for ch in 0..c {
                        large_edit[off + ch] += if (f + y + x + ch) % 2 == 0 { 1.4 } else { -1.4 };
                    }
                }
            }
        }
        assert_eq!(
            select_video_regione_partition(&large_edit, &z_src, f_lat, ph, pw, c, &cfg)
                .unwrap()
                .bypass_reason(),
            Some(H3VideoRegioneBypassReason::ActiveFractionExceeded)
        );
    }

    #[test]
    fn mid_schedule_refresh_drift_guard_unfreezes_when_frozen_bg_drifts() {
        let cfg = H3VideoRegioneConfig::default();
        let (f_lat, ph, pw, c) = (4, 16, 16, 96);
        let z_src = synthetic_video_z_src(f_lat, ph, pw, c);
        let mut x0_probe = z_src.clone();
        for f in 0..f_lat {
            for y in 6..10 {
                for x in 6..10 {
                    let off = ((f * ph + y) * pw + x) * c;
                    for ch in 0..c {
                        x0_probe[off + ch] += if (f + y + x + ch) % 2 == 0 { 1.5 } else { -1.5 };
                    }
                }
            }
        }
        let H3VideoRegioneDecision::Prune(p) =
            select_video_regione_partition(&x0_probe, &z_src, f_lat, ph, pw, c, &cfg).unwrap()
        else {
            panic!("expected localized edit to prune");
        };

        // Clean background at refresh stays pruned.
        assert!(verify_frozen_background_at_refresh(&x0_probe, &z_src, &p, c, &cfg).is_ok());

        // Drifting frozen background at refresh triggers immediate unfreeze!
        let mut x0_drifted = x0_probe.clone();
        for &idx_i32 in &p.frozen_indices {
            let off = (idx_i32 as usize) * c;
            for ch in 0..c {
                x0_drifted[off + ch] += if (idx_i32 as usize + ch).is_multiple_of(2) {
                    1.1
                } else {
                    -1.1
                };
            }
        }
        assert_eq!(
            verify_frozen_background_at_refresh(&x0_drifted, &z_src, &p, c, &cfg),
            Err(H3VideoRegioneBypassReason::RefreshDrift)
        );
    }

    #[test]
    fn schedule_planner_handles_turbo_8_step_overrides_and_full_30_step() {
        let turbo = H3DualSchedule::pdd8_turbo().unwrap();
        let default_cfg = H3VideoRegioneConfig::default();
        let plan_turbo = H3VideoRegioneSchedule::plan(&turbo, &default_cfg).unwrap();
        assert_eq!(plan_turbo.probe_steps, 4);
        assert_eq!(plan_turbo.probe_step, 3);
        assert_eq!(plan_turbo.refresh_step, None);
        assert_eq!(plan_turbo.pruned_step_count(), 4);
        assert!((plan_turbo.probe_sigma - 0.95238).abs() < 1e-3);

        // Explicit env override COZY_H3_VIDEO_REGIONE_PROBE_STEP=3 -> probe after Step 2, prune 5/8.
        let cfg_p3 = H3VideoRegioneConfig {
            probe_steps: Some(3),
            ..default_cfg
        };
        let plan_p3 = H3VideoRegioneSchedule::plan(&turbo, &cfg_p3).unwrap();
        assert_eq!((plan_p3.probe_steps, plan_p3.probe_step, plan_p3.pruned_step_count()), (3, 2, 5));

        // 30-step Full -> probe at 10-dense boundary, 1 mid-refresh at Step 20, 19 pruned steps.
        let full30 = H3DualSchedule::full(30).unwrap();
        let plan_full = H3VideoRegioneSchedule::plan(&full30, &default_cfg).unwrap();
        assert_eq!(plan_full.probe_steps, 10);
        assert_eq!(plan_full.probe_step, 9);
        assert_eq!(plan_full.refresh_step, Some(20));
        assert_eq!(plan_full.pruned_step_count(), 19);
    }
}
