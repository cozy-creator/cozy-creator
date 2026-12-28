//! Shared early-step asymmetric Q-pruning + frozen background KV (`RegionE`-style) core for
//! multi-step in-place image-edit DiTs (`strassen::toolkit::diffusion::regione`, `cr-744` Level 2).
//!
//! Lives beside [`super::KeptTokens`] and [`super::spatial_prune`] so every multi-step image-edit
//! DiT (`flux-3-klein` 16-step Turbo default, `qwen-image-2` 40-step Base, `ideogram-4-6`,
//! `minimax-h3`) shares ONE strict, model-agnostic partitioner, mid-schedule refresh drift
//! checker, and exact analytical rectified-flow background stepper with zero duplicated logic.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero hardcoded model names, and zero custom kernels.
//!
//! ## Safety Invariants (Strictly Conservative — Never Looser Than Pixel-Snapback `#6301`)
//! 1. **Whole-frame & directional side-lighting auto-bypass:** Bypasses to 100% full canvas on
//!    whole-frame RMS or single-channel mean shift, 4-quadrant (2×2 grid) per-channel mean-shift
//!    or inter-quadrant contrast (catches zero-mean directional side-lighting where one side
//!    brightens and the other darkens), and inner-vs-outer radial mean-shift contrast (catches
//!    symmetric vignettes).
//! 2. **Fading-light halo-ring & background energy guards:** Despeckles 1–2 token stochastic
//!    outliers before 8-connected hysteresis + spatial halo dilation, rejects edits whose energy
//!    fades across the beside-the-edit outer ring instead of ending cleanly (mirroring `#6301`'s
//!    `FADES_DELTA_E`), and caps both frozen-background mean energy and subtle-tail fraction.
//! 3. **Mid-schedule refresh late-emerging change detection:** On the mid-schedule full-canvas
//!    refresh step, [`check_regione_refresh_drift`] re-evaluates `x0_hat` vs. `z_src` across the
//!    previously frozen tokens and unfreezes back to 100% full canvas for all remaining steps if
//!    any late-emerging cluster, directional shift, or background drift appears.
//! 4. **Deterministic coarse buckets & `cr-497` pause/resume:** Real-border-padded coarse
//!    `128`-aligned buckets `{25%, 50%}` serialize via a compact boolean active mask
//!    ([`RegionePartition::active_mask`] / [`RegionePartition::from_active_mask`]) so paused runs
//!    reconstruct bit-identical partitions and outputs.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use strassen_media::tiling::{
    DEFAULT_ROI_IDENTITY_ENERGY_EPSILON, DEFAULT_ROI_MAX_ACTIVE_CELL_FRACTION,
    despeckle_bool_mask_2d, dilate_bool_mask_2d, energy_percentiles_f32, hysteresis_expand_2d,
    trimmed_mean_f32_in_place,
};

use crate::adapter::InferenceProfile;
use crate::prelude::{AuthorError, AuthorResult, DType, HostTensor, Ops, TensorDesc, Value};
use crate::{Error, Result};

/// Minimum total denoising steps required before Level 2 early-step Q-pruning activates
/// (leaves 4-step Turbo and very short schedules 100% untouched while covering 12–16 step Turbo
/// and 40–50 step Base defaults).
pub const DEFAULT_REGIONE_MIN_STEPS: usize = 10;
/// Target noise level `sigma` below which the dynamic probe step evaluates `x0_hat` (`0.85`).
pub const DEFAULT_REGIONE_PROBE_TARGET_SIGMA: f64 = 0.85;
/// Alignment multiple for coarse active-token buckets (`128` for tensor-core / INT8 MMA tiles).
pub const DEFAULT_REGIONE_BUCKET_ALIGN: usize = 128;
/// Default minimum DC-centered normalized RMS L2 per-token diff threshold for strong active cores
/// at the probe step (`0.55`).
pub const DEFAULT_REGIONE_CELL_ENERGY_THRESHOLD: f32 = 0.55;
/// Default minimum lower hysteresis threshold expanding strong active cores into connected cast
/// shadows (`0.30`).
pub const DEFAULT_REGIONE_SUBTLE_CELL_ENERGY_THRESHOLD: f32 = 0.30;
/// Default additive margin above the DC-centered median probe background noise floor (`p50_energy`)
/// required for strong active core tokens (`0.35`).
pub const DEFAULT_REGIONE_BG_CORE_MARGIN: f32 = 0.35;
/// Default additive margin above the DC-centered median probe background noise floor (`p50_energy`)
/// used for hysteresis expansion and frozen-background subtle-tail checks (`0.18`).
pub const DEFAULT_REGIONE_BG_SUBTLE_MARGIN: f32 = 0.18;
/// Default multiplicative factor over `p50_energy` for strong active core separation (`1.65`).
pub const DEFAULT_REGIONE_BG_CORE_MULTIPLIER: f32 = 1.65;
/// Default multiplicative factor over `p50_energy` for subtle hysteresis separation (`1.30`).
pub const DEFAULT_REGIONE_BG_SUBTLE_MULTIPLIER: f32 = 1.30;
/// Additive margin above `eff_core_threshold` required for an isolated singleton token to survive
/// 3×3 speck despeckling (`0.65`, matching `#6299` `635d24dcea`).
pub const DEFAULT_REGIONE_STRONG_SINGLETON_MARGIN: f32 = 0.65;
/// Default maximum whole-frame RMS normalized channel mean shift before global-edit bypass (`0.50`).
/// Strictly tighter than Pixel-Snapback's global bypass (`q2_relight` measured `0.710`, localized
/// `q2_glasses` `0.400`, `q2_bowtie` `0.184`).
pub const DEFAULT_REGIONE_MAX_GLOBAL_MEAN_SHIFT: f32 = 0.50;
/// Default maximum single-channel normalized mean shift before global-edit bypass (`1.30`).
/// Strictly below `q2_relight` (`1.826` / `1.962`) and above `q2_glasses` (`1.166`).
pub const DEFAULT_REGIONE_MAX_CHANNEL_MEAN_SHIFT: f32 = 1.30;
/// Default maximum per-quadrant (2×2 grid) RMS normalized channel mean shift (`0.50`).
pub const DEFAULT_REGIONE_MAX_QUADRANT_MEAN_SHIFT: f32 = 0.50;
/// Default maximum per-quadrant (2×2 grid) worst single-channel normalized mean shift (`1.30`).
pub const DEFAULT_REGIONE_MAX_QUADRANT_CHANNEL_MEAN_SHIFT: f32 = 1.30;
/// Default maximum RMS inter-quadrant (`max_q - min_q`) or inner-vs-outer radial shift contrast
/// (`0.35`), catching zero-mean directional side-lighting and symmetric vignettes cleanly.
pub const DEFAULT_REGIONE_MAX_QUADRANT_CONTRAST: f32 = 0.35;
/// Default maximum single-channel inter-quadrant or inner-vs-outer radial shift contrast (`0.95`).
pub const DEFAULT_REGIONE_MAX_QUADRANT_CHANNEL_CONTRAST: f32 = 0.95;
/// Default maximum DC-centered mean energy allowed across frozen background tokens (`0.55`),
/// strictly below relight median energy (`0.613`) so zero-mean relights cannot sneak past.
pub const DEFAULT_REGIONE_MAX_INACTIVE_MEAN_ENERGY: f32 = 0.55;
/// Default maximum fraction of finally frozen tokens exceeding the effective subtle threshold
/// (`0.10`, tightened from `0.25` so subtle whole-frame lighting never stays frozen).
pub const DEFAULT_REGIONE_MAX_INACTIVE_SUBTLE_FRACTION: f64 = 0.10;
/// Minimum spatial dilation radius in DiT tokens (`4` tokens = `64 px` at `vae_scale = 16`).
pub const DEFAULT_REGIONE_MIN_HALO_TOKENS: usize = 4;
/// Fractional spatial dilation radius of longest token side (`0.0625` -> `4` at 1 MP, `8` at 4 MP).
pub const DEFAULT_REGIONE_HALO_SIDE_FRACTION: f64 = 0.0625;

/// Check whether `RegionE` early-step Q-pruning is enabled by the `COZY_REGIONE` environment
/// variable (`0` / `false` / `off` / `no` cleanly disables RegionE for apples-to-apples OFF vs ON
/// GPU qualification; unset or any other value keeps RegionE enabled).
pub fn regione_env_enabled() -> bool {
    match std::env::var("COZY_REGIONE") {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Model-agnostic configuration for `cr-744` Level 2 `RegionE`-style early-step Q-pruning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegionePruneConfig {
    /// Minimum total denoising steps before Level 2 activates (default `10`).
    pub min_steps: usize,
    /// Optional explicit probe step count (`None` = first step with `sigma <= probe_target_sigma`,
    /// clamped to `[min(4, total/4).max(1), total/3]`).
    pub probe_steps: Option<usize>,
    /// Target noise level `sigma` for dynamic probe step selection (default `0.85`).
    pub probe_target_sigma: f64,
    /// Perform 1 mid-schedule full-canvas refresh step to update frozen `(K_bg, V_bg)` AND verify
    /// that no late-emerging change appeared in the frozen region (default `true`).
    pub enable_mid_refresh: bool,
    /// Alignment granularity for coarse active buckets (default `128`).
    pub bucket_align: usize,
    /// Minimum strong active core DC-centered normalized RMS L2 token energy threshold (default `0.55`).
    pub cell_energy_threshold: f32,
    /// Minimum lower hysteresis threshold for 8-connected shadow/reflection tails (default `0.30`).
    pub subtle_cell_energy_threshold: f32,
    /// Additive margin above the median background noise floor (`p50_energy`) for strong cores.
    pub bg_core_margin: f32,
    /// Additive margin above the median background noise floor (`p50_energy`) for subtle tails.
    pub bg_subtle_margin: f32,
    /// Maximum whole-frame RMS normalized channel mean shift before global-edit bypass (default `0.50`).
    pub max_global_mean_shift: f32,
    /// Maximum whole-frame single-channel normalized mean shift before bypass (default `1.30`).
    pub max_channel_mean_shift: f32,
    /// Maximum per-quadrant (2×2 grid) RMS normalized channel mean shift before bypass (default `0.50`).
    pub max_quadrant_mean_shift: f32,
    /// Maximum per-quadrant (2×2 grid) single-channel normalized mean shift before bypass (default `1.30`).
    pub max_quadrant_channel_mean_shift: f32,
    /// Maximum RMS inter-quadrant or inner-vs-outer radial shift contrast (default `0.35`).
    pub max_quadrant_contrast: f32,
    /// Maximum single-channel inter-quadrant or inner-vs-outer radial shift contrast (default `0.95`).
    pub max_quadrant_channel_contrast: f32,
    /// Maximum DC-centered mean energy across frozen background tokens before bypass (default `0.55`).
    pub max_inactive_mean_energy: f32,
    /// Maximum fraction of frozen tokens exceeding the effective subtle threshold (default `0.10`).
    pub max_inactive_subtle_fraction: f64,
    /// Maximum active token fraction (`0.0..=1.0`) before bypassing to full canvas (default `0.50`).
    pub max_active_fraction: f64,
    /// Minimum spatial dilation halo radius in DiT tokens (default `4`).
    pub min_halo_tokens: usize,
    /// Per-side spatial dilation radius as a fraction of `max(h_tok, w_tok)` (default `0.0625`).
    pub halo_side_fraction: f64,
    /// Energy epsilon below which `0` strong cores indicates identity; above this epsilon,
    /// conservatively bypasses so subtle edits or tints are never dropped.
    pub identity_energy_epsilon: f32,
}

impl Default for RegionePruneConfig {
    fn default() -> Self {
        Self {
            min_steps: DEFAULT_REGIONE_MIN_STEPS,
            probe_steps: None,
            probe_target_sigma: DEFAULT_REGIONE_PROBE_TARGET_SIGMA,
            enable_mid_refresh: true,
            bucket_align: DEFAULT_REGIONE_BUCKET_ALIGN,
            cell_energy_threshold: DEFAULT_REGIONE_CELL_ENERGY_THRESHOLD,
            subtle_cell_energy_threshold: DEFAULT_REGIONE_SUBTLE_CELL_ENERGY_THRESHOLD,
            bg_core_margin: DEFAULT_REGIONE_BG_CORE_MARGIN,
            bg_subtle_margin: DEFAULT_REGIONE_BG_SUBTLE_MARGIN,
            max_global_mean_shift: DEFAULT_REGIONE_MAX_GLOBAL_MEAN_SHIFT,
            max_channel_mean_shift: DEFAULT_REGIONE_MAX_CHANNEL_MEAN_SHIFT,
            max_quadrant_mean_shift: DEFAULT_REGIONE_MAX_QUADRANT_MEAN_SHIFT,
            max_quadrant_channel_mean_shift: DEFAULT_REGIONE_MAX_QUADRANT_CHANNEL_MEAN_SHIFT,
            max_quadrant_contrast: DEFAULT_REGIONE_MAX_QUADRANT_CONTRAST,
            max_quadrant_channel_contrast: DEFAULT_REGIONE_MAX_QUADRANT_CHANNEL_CONTRAST,
            max_inactive_mean_energy: DEFAULT_REGIONE_MAX_INACTIVE_MEAN_ENERGY,
            max_inactive_subtle_fraction: DEFAULT_REGIONE_MAX_INACTIVE_SUBTLE_FRACTION,
            max_active_fraction: DEFAULT_ROI_MAX_ACTIVE_CELL_FRACTION,
            min_halo_tokens: DEFAULT_REGIONE_MIN_HALO_TOKENS,
            halo_side_fraction: DEFAULT_REGIONE_HALO_SIDE_FRACTION,
            identity_energy_epsilon: DEFAULT_ROI_IDENTITY_ENERGY_EPSILON,
        }
    }
}

impl RegionePruneConfig {
    /// Resolve the default RegionE config for `profile`, honoring `COZY_REGIONE=0` and keeping
    /// `InferenceProfile::Exact` strictly unpruned.
    pub fn for_profile(profile: InferenceProfile) -> Option<Self> {
        if profile == InferenceProfile::Exact || !regione_env_enabled() {
            None
        } else {
            Some(Self::default())
        }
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
            || !self.max_quadrant_channel_mean_shift.is_finite()
            || self.max_quadrant_channel_mean_shift <= 0.0
            || !self.max_quadrant_contrast.is_finite()
            || self.max_quadrant_contrast <= 0.0
            || !self.max_quadrant_channel_contrast.is_finite()
            || self.max_quadrant_channel_contrast <= 0.0
            || !self.max_inactive_mean_energy.is_finite()
            || self.max_inactive_mean_energy <= 0.0
            || !self.max_inactive_subtle_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_inactive_subtle_fraction)
            || !self.max_active_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_active_fraction)
            || !self.halo_side_fraction.is_finite()
            || self.halo_side_fraction < 0.0
            || !self.identity_energy_epsilon.is_finite()
            || self.identity_energy_epsilon < 0.0
        {
            return Err(Error::Config(
                "invalid RegionePruneConfig parameters".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic sigma-aware step schedule for Level 2 early-step Q-pruning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegioneSchedule {
    /// Number of full-canvas probe steps (`0..probe_steps`; `x0_hat` evaluated after `probe_steps - 1`).
    pub probe_steps: usize,
    /// Exact noise level `sigmas[probe_steps - 1]` at which the probe step evaluates `x0_hat`.
    pub probe_sigma: f64,
    /// Full-canvas transition step capturing initial per-block `(K_bg, V_bg)` (`== probe_steps`).
    pub transition_step: usize,
    /// Optional mid-schedule full-canvas refresh step refreshing `(K_bg, V_bg)` AND checking for
    /// late-emerging changes on previously frozen background tokens.
    pub refresh_step: Option<usize>,
    /// Total denoising steps in the request.
    pub total_steps: usize,
}

impl RegioneSchedule {
    /// Plan a sigma-aware Level 2 schedule for `sigmas` (`len == total_steps + 1`, ending at `0.0`),
    /// returning `None` if the schedule is too short to benefit from early-step Q-pruning.
    pub fn plan(sigmas: &[f64], cfg: &RegionePruneConfig) -> Option<Self> {
        if sigmas.len() < 2 {
            return None;
        }
        let total_steps = sigmas.len() - 1;
        if total_steps < cfg.min_steps.max(6) {
            return None;
        }
        let probe_steps = match cfg.probe_steps {
            Some(explicit) => explicit.max(1),
            None => {
                let min_probe = 4usize.min(total_steps / 4).max(1);
                let max_probe = (total_steps / 3).max(min_probe);
                let target = sigmas[..total_steps]
                    .iter()
                    .position(|&s| s <= cfg.probe_target_sigma)
                    .map_or(max_probe, |k| k + 1);
                target.clamp(min_probe, max_probe)
            }
        };
        let transition_step = probe_steps;
        let first_pruned = transition_step.checked_add(1)?;
        let remaining_after_transition = total_steps.checked_sub(first_pruned)?;
        // Require at least 4 pruned steps after the transition capture step to pay back overhead.
        if remaining_after_transition < 4 {
            return None;
        }
        let probe_sigma = sigmas[probe_steps - 1];
        let refresh_step = if cfg.enable_mid_refresh && remaining_after_transition >= 8 {
            let candidate = first_pruned + remaining_after_transition / 2;
            (candidate > first_pruned && candidate + 1 < total_steps).then_some(candidate)
        } else {
            None
        };
        Some(Self {
            probe_steps,
            probe_sigma,
            transition_step,
            refresh_step,
            total_steps,
        })
    }

    /// Number of steps executed in pruned `M_bucket` mode (excluding probe, transition, and refresh).
    #[inline]
    pub fn pruned_step_count(&self) -> usize {
        let full_steps = self.probe_steps + 1 + usize::from(self.refresh_step.is_some());
        self.total_steps.saturating_sub(full_steps)
    }

    /// Number of pruned steps executed before `refresh_step` (used for telemetry when unfreezing at
    /// the mid-schedule refresh).
    #[inline]
    pub fn pruned_steps_before_refresh(&self) -> usize {
        match self.refresh_step {
            Some(r) => r.saturating_sub(self.transition_step + 1),
            None => self.pruned_step_count(),
        }
    }
}

/// Reason why Level 2 Q-pruning bypassed (or unfroze) back to full-canvas denoising.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegioneBypassReason {
    ResumedPastProbe,
    TooFewTokens,
    NonFiniteLatent,
    GlobalMeanShift,
    DirectionalMeanShift,
    ActiveFractionExceeded,
    BackgroundEnergyExceeded,
    SubtleBelowThreshold,
    NoActiveCore,
    VramBudget,
    RefreshDriftDetected,
}

impl RegioneBypassReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ResumedPastProbe => "resumed_past_probe",
            Self::TooFewTokens => "too_few_tokens",
            Self::NonFiniteLatent => "non_finite_latent",
            Self::GlobalMeanShift => "global_mean_shift",
            Self::DirectionalMeanShift => "directional_mean_shift",
            Self::ActiveFractionExceeded => "active_fraction_exceeded",
            Self::BackgroundEnergyExceeded => "background_energy_exceeded",
            Self::SubtleBelowThreshold => "subtle_below_threshold",
            Self::NoActiveCore => "no_active_core",
            Self::VramBudget => "vram_budget",
            Self::RefreshDriftDetected => "refresh_drift_detected",
        }
    }
}

/// Diagnostic statistics computed at the end of the probe phase.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RegioneSelectionStats {
    pub total_tokens: usize,
    pub raw_active_tokens: usize,
    pub hysteresis_active_tokens: usize,
    pub dilated_active_tokens: usize,
    pub bucket_tokens: usize,
    pub frozen_tokens: usize,
    pub halo_tokens: usize,
    pub probe_sigma: f64,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    #[serde(default)]
    pub max_quadrant_mean_shift: f32,
    #[serde(default)]
    pub quadrant_contrast_shift: f32,
    #[serde(default)]
    pub radial_contrast_shift: f32,
    #[serde(default)]
    pub ring_p50_energy: f32,
    pub inactive_mean_energy: f32,
    pub p25_energy: f32,
    pub p50_energy: f32,
    pub p90_energy: f32,
    pub max_cell_energy: f32,
}

/// Disjoint partition of target latent tokens `0..total_tokens` into active (`M_bucket`) and
/// frozen (`N - M_bucket`) subsets with exact inverse gather permutation for on-device scatter.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionePartition {
    /// Strictly ascending active token indices in `0..N` (`len == stats.bucket_tokens`).
    pub active_indices: Vec<i32>,
    /// Strictly ascending frozen background token indices in `0..N` (`len == stats.frozen_tokens`).
    pub frozen_indices: Vec<i32>,
    /// Length-`N` inverse permutation mapping `concat([active, frozen], axis=token_axis)` back to `0..N`.
    pub scatter_inv_perm: Vec<i32>,
    pub stats: RegioneSelectionStats,
}

impl RegionePartition {
    /// Compact `N`-element boolean mask (`true` = active, `false` = frozen) suitable for
    /// step-boundary checkpoint persistence (`1 B/token`).
    pub fn active_mask(&self) -> Vec<bool> {
        let total = self.active_indices.len() + self.frozen_indices.len();
        let mut mask = vec![false; total];
        for &idx in &self.active_indices {
            if let Ok(u) = usize::try_from(idx)
                && u < total
            {
                mask[u] = true;
            }
        }
        mask
    }

    /// Deterministically reconstruct an exact [`RegionePartition`] (strictly ascending
    /// `active_indices`, `frozen_indices`, and exact inverse `scatter_inv_perm`) from a saved
    /// boolean active mask and stats.
    pub fn from_active_mask(mask: &[bool], mut stats: RegioneSelectionStats) -> Result<Self> {
        let total_tokens = mask.len();
        if total_tokens < 2 {
            return Err(Error::Config(format!(
                "RegionePartition::from_active_mask requires at least 2 tokens, got {total_tokens}"
            )));
        }
        let bucket_tokens = mask.iter().filter(|&&b| b).count();
        let frozen_tokens = total_tokens - bucket_tokens;
        if bucket_tokens == 0 || frozen_tokens == 0 {
            return Err(Error::Config(format!(
                "RegionePartition::from_active_mask requires non-empty active ({bucket_tokens}) and frozen ({frozen_tokens}) subsets"
            )));
        }
        let mut active_indices = Vec::with_capacity(bucket_tokens);
        let mut frozen_indices = Vec::with_capacity(frozen_tokens);
        let mut scatter_inv_perm = vec![0i32; total_tokens];
        for (idx, &is_act) in mask.iter().enumerate() {
            let idx_i32 = i32::try_from(idx)
                .map_err(|_| Error::Config(format!("token index {idx} overflows i32")))?;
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
        stats.total_tokens = total_tokens;
        stats.bucket_tokens = bucket_tokens;
        stats.frozen_tokens = frozen_tokens;
        Ok(Self {
            active_indices,
            frozen_indices,
            scatter_inv_perm,
            stats,
        })
    }
}

/// Result of probe-step ROI evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum RegioneDecision {
    Prune(RegionePartition),
    Bypass {
        reason: RegioneBypassReason,
        stats: RegioneSelectionStats,
    },
}

impl RegioneDecision {
    #[inline]
    pub fn stats(&self) -> &RegioneSelectionStats {
        match self {
            Self::Prune(p) => &p.stats,
            Self::Bypass { stats, .. } => stats,
        }
    }

    #[inline]
    pub fn stats_mut(&mut self) -> &mut RegioneSelectionStats {
        match self {
            Self::Prune(p) => &mut p.stats,
            Self::Bypass { stats, .. } => stats,
        }
    }

    #[inline]
    pub fn bypass_reason(&self) -> Option<RegioneBypassReason> {
        match self {
            Self::Prune(_) => None,
            Self::Bypass { reason, .. } => Some(*reason),
        }
    }
}

/// Result of mid-schedule full-canvas refresh drift verification on previously frozen tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegioneRefreshVerdict {
    /// Previously frozen background tokens still match `z_src` within conservative limits; stay
    /// pruned with freshly captured `(K_bg, V_bg)`.
    StayPruned {
        frozen_mean_energy: f32,
        frozen_subtle_fraction: f64,
        max_quadrant_mean_shift: f32,
        quadrant_contrast_shift: f32,
    },
    /// Late-emerging change or directional shift detected on the previously frozen region; drop
    /// `bg_kv` and continue all remaining steps on 100% full canvas.
    Unfreeze {
        reason: RegioneBypassReason,
        frozen_mean_energy: f32,
        frozen_subtle_fraction: f64,
        late_core_tokens: usize,
        max_quadrant_mean_shift: f32,
        quadrant_contrast_shift: f32,
    },
}

impl RegioneRefreshVerdict {
    #[inline]
    pub fn should_unfreeze(&self) -> bool {
        matches!(self, Self::Unfreeze { .. })
    }
}

/// Per-request Level 2 telemetry reported in `tracing::info!`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RegioneTelemetry {
    pub regione_pruned: bool,
    pub probe_steps: usize,
    pub probe_sigma: f64,
    pub raw_active_tokens: usize,
    pub dilated_active_tokens: usize,
    pub active_tokens: usize,
    pub bucket_tokens: usize,
    pub total_tokens: usize,
    pub pruned_steps: usize,
    pub refresh_performed: bool,
    pub unfrozen_at_refresh: bool,
    pub bypass_reason: Option<RegioneBypassReason>,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_quadrant_mean_shift: f32,
    pub quadrant_contrast_shift: f32,
    pub radial_contrast_shift: f32,
    pub ring_p50_energy: f32,
    pub inactive_mean_energy: f32,
    pub p25_energy: f32,
    pub p50_energy: f32,
    pub p90_energy: f32,
    pub max_cell_energy: f32,
}

impl RegioneTelemetry {
    pub fn bypassed(
        total_tokens: usize,
        probe_steps: usize,
        reason: RegioneBypassReason,
        stats: &RegioneSelectionStats,
    ) -> Self {
        Self {
            regione_pruned: false,
            probe_steps,
            probe_sigma: stats.probe_sigma,
            raw_active_tokens: stats.raw_active_tokens,
            dilated_active_tokens: stats.dilated_active_tokens,
            active_tokens: stats.dilated_active_tokens,
            bucket_tokens: total_tokens,
            total_tokens,
            pruned_steps: 0,
            refresh_performed: false,
            unfrozen_at_refresh: false,
            bypass_reason: Some(reason),
            global_mean_shift: stats.global_mean_shift,
            max_channel_mean_shift: stats.max_channel_mean_shift,
            max_quadrant_mean_shift: stats.max_quadrant_mean_shift,
            quadrant_contrast_shift: stats.quadrant_contrast_shift,
            radial_contrast_shift: stats.radial_contrast_shift,
            ring_p50_energy: stats.ring_p50_energy,
            inactive_mean_energy: stats.inactive_mean_energy,
            p25_energy: stats.p25_energy,
            p50_energy: stats.p50_energy,
            p90_energy: stats.p90_energy,
            max_cell_energy: stats.max_cell_energy,
        }
    }

    pub fn pruned(
        stats: &RegioneSelectionStats,
        probe_steps: usize,
        pruned_steps: usize,
        refresh_performed: bool,
    ) -> Self {
        Self {
            regione_pruned: true,
            probe_steps,
            probe_sigma: stats.probe_sigma,
            raw_active_tokens: stats.raw_active_tokens,
            dilated_active_tokens: stats.dilated_active_tokens,
            active_tokens: stats.dilated_active_tokens,
            bucket_tokens: stats.bucket_tokens,
            total_tokens: stats.total_tokens,
            pruned_steps,
            refresh_performed,
            unfrozen_at_refresh: false,
            bypass_reason: None,
            global_mean_shift: stats.global_mean_shift,
            max_channel_mean_shift: stats.max_channel_mean_shift,
            max_quadrant_mean_shift: stats.max_quadrant_mean_shift,
            quadrant_contrast_shift: stats.quadrant_contrast_shift,
            radial_contrast_shift: stats.radial_contrast_shift,
            ring_p50_energy: stats.ring_p50_energy,
            inactive_mean_energy: stats.inactive_mean_energy,
            p25_energy: stats.p25_energy,
            p50_energy: stats.p50_energy,
            p90_energy: stats.p90_energy,
            max_cell_energy: stats.max_cell_energy,
        }
    }

    pub fn unfrozen_at_refresh(
        stats: &RegioneSelectionStats,
        probe_steps: usize,
        pruned_steps_before_refresh: usize,
        reason: RegioneBypassReason,
    ) -> Self {
        Self {
            regione_pruned: false,
            probe_steps,
            probe_sigma: stats.probe_sigma,
            raw_active_tokens: stats.raw_active_tokens,
            dilated_active_tokens: stats.dilated_active_tokens,
            active_tokens: stats.dilated_active_tokens,
            bucket_tokens: stats.total_tokens,
            total_tokens: stats.total_tokens,
            pruned_steps: pruned_steps_before_refresh,
            refresh_performed: true,
            unfrozen_at_refresh: true,
            bypass_reason: Some(reason),
            global_mean_shift: stats.global_mean_shift,
            max_channel_mean_shift: stats.max_channel_mean_shift,
            max_quadrant_mean_shift: stats.max_quadrant_mean_shift,
            quadrant_contrast_shift: stats.quadrant_contrast_shift,
            radial_contrast_shift: stats.radial_contrast_shift,
            ring_p50_energy: stats.ring_p50_energy,
            inactive_mean_energy: stats.inactive_mean_energy,
            p25_energy: stats.p25_energy,
            p50_energy: stats.p50_energy,
            p90_energy: stats.p90_energy,
            max_cell_energy: stats.max_cell_energy,
        }
    }
}

/// Exact rectified-flow (`SigmaSpace::Flow`, `PredictionKind::Velocity`) clean target estimate
/// `x0_hat = x - sigma * v_pred`.
pub fn estimate_x0_from_velocity_f32(x: &[f32], v_pred: &[f32], sigma: f64) -> Result<Vec<f32>> {
    if x.len() != v_pred.len() {
        return Err(Error::Config(format!(
            "estimate_x0_from_velocity_f32 len mismatch: x={} vs v={}",
            x.len(),
            v_pred.len()
        )));
    }
    if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
        return Err(Error::Config(format!(
            "estimate_x0_from_velocity_f32 invalid sigma {sigma}"
        )));
    }
    Ok(x.iter()
        .zip(v_pred.iter())
        .map(|(&xi, &vi)| (f64::from(xi) - sigma * f64::from(vi)) as f32)
        .collect())
}

/// Exact rectified-flow clean estimate `x0_hat` recovered from consecutive FP32 Euler states
/// `x_before = x(sigma)` and `x_after = x(sigma_next) = x_before + (sigma_next - sigma) * v`:
///
/// ```text
/// v      = (x_after - x_before) / (sigma_next - sigma)
/// x0_hat = x_before - sigma * v
/// ```
///
/// Reuses the exact standard compiled `forward_step + Euler` graph with zero extra graph compiles.
pub fn estimate_x0_from_euler_step_f32(
    x_before: &[f32],
    x_after: &[f32],
    sigma: f64,
    sigma_next: f64,
) -> Result<Vec<f32>> {
    if x_before.len() != x_after.len() {
        return Err(Error::Config(format!(
            "estimate_x0_from_euler_step_f32 len mismatch: before={} vs after={}",
            x_before.len(),
            x_after.len()
        )));
    }
    let dt = sigma_next - sigma;
    if !sigma.is_finite() || !sigma_next.is_finite() || dt.abs() <= 1e-12 {
        return Err(Error::Config(format!(
            "estimate_x0_from_euler_step_f32 invalid sigmas: sigma={sigma}, sigma_next={sigma_next}"
        )));
    }
    let inv_dt = 1.0 / dt;
    Ok(x_before
        .iter()
        .zip(x_after.iter())
        .map(|(&xb, &xa)| {
            let xb64 = f64::from(xb);
            let v = (f64::from(xa) - xb64) * inv_dt;
            (xb64 - sigma * v) as f32
        })
        .collect())
}

/// Exact rectified-flow linear weights `(w_src, w_anchor)` advancing a frozen background token
/// anchored at `(sigma_anchor, x_bg_anchor)` analytically toward `z_src` at `sigma = 0`:
///
/// ```text
/// r           = sigma / sigma_anchor   in [0, 1]
/// x_bg(sigma) = (1 - r) * z_src + r * x_bg_anchor
/// ```
///
/// Satisfies `x_bg(sigma_anchor) == x_bg_anchor`, `x_bg(0) == z_src`, and exact constant flow
/// velocity `v_bg = (x_bg_anchor - z_src) / sigma_anchor`.
pub fn analytical_bg_weights(sigma: f64, sigma_anchor: f64) -> Result<(f32, f32)> {
    if !sigma.is_finite() || !sigma_anchor.is_finite() || sigma_anchor <= 1e-12 || sigma < -1e-7 {
        return Err(Error::Config(format!(
            "analytical_bg_weights invalid sigma={sigma}, sigma_anchor={sigma_anchor}"
        )));
    }
    let r = (sigma / sigma_anchor).clamp(0.0, 1.0);
    Ok(((1.0 - r) as f32, r as f32))
}

/// Host FP32 reference implementation of the analytical background trajectory
/// `x_bg(sigma) = w_src * z_src_frozen + w_anchor * x_bg_anchor`.
pub fn interpolate_bg_latent_f32(
    z_src_frozen: &[f32],
    x_bg_anchor: &[f32],
    sigma: f64,
    sigma_anchor: f64,
) -> Result<Vec<f32>> {
    if z_src_frozen.len() != x_bg_anchor.len() {
        return Err(Error::Config(format!(
            "interpolate_bg_latent_f32 len mismatch: z_src={} vs anchor={}",
            z_src_frozen.len(),
            x_bg_anchor.len()
        )));
    }
    let (w_src, w_anchor) = analytical_bg_weights(sigma, sigma_anchor)?;
    Ok(z_src_frozen
        .iter()
        .zip(x_bg_anchor.iter())
        .map(|(&z, &a)| w_src * z + w_anchor * a)
        .collect())
}

/// Snap `dilated_active` up to fixed coarse `align`-aligned buckets
/// `{align(ceil(0.25 * N)), align(ceil(0.50 * N))}`, returning `None` (auto-bypass to full `1.0 * N`)
/// when `dilated_active > floor(max_active_fraction * N)` or when no valid bucket leaves a
/// non-trivial frozen background (`>= 25%` of `N` and `>= 1` token).
pub fn choose_coarse_bucket(
    dilated_active: usize,
    total_tokens: usize,
    cfg: &RegionePruneConfig,
) -> Option<usize> {
    if total_tokens < 2 || cfg.bucket_align == 0 {
        return None;
    }
    let max_active_tokens = ((total_tokens as f64) * cfg.max_active_fraction).floor() as usize;
    if dilated_active > max_active_tokens {
        return None;
    }
    let align = cfg.bucket_align;
    let bucket_25 = total_tokens.div_ceil(4).checked_next_multiple_of(align)?;
    let bucket_50 = total_tokens.div_ceil(2).checked_next_multiple_of(align);
    let max_useful_bucket = total_tokens.saturating_mul(3) / 4;

    for b in [Some(bucket_25), bucket_50].into_iter().flatten() {
        if dilated_active <= b && b < total_tokens && b <= max_useful_bucket {
            return Some(b);
        }
    }
    None
}

/// Encode 1D `i32` token indices as a contiguous `[indices.len()] DType::I32` [`HostTensor`].
pub fn i32_vec_to_host_tensor(indices: &[i32]) -> AuthorResult<HostTensor> {
    let mut bytes = Vec::with_capacity(indices.len().saturating_mul(4));
    for &idx in indices {
        bytes.extend_from_slice(&idx.to_le_bytes());
    }
    HostTensor::from_raw(TensorDesc::contiguous(vec![indices.len()], DType::I32), bytes)
}

/// Scatter active tokens and frozen tokens back into full spatial order on device via
/// `concat` + `gather_rows(inv_perm)` along `token_axis` (`0` for 2D `[N, C]` models like
/// `flux-3-klein`, `1` for 3D `[1, N, C]` models like `qwen-image-2`). Zero custom ops.
pub fn scatter_active_and_frozen_tokens<'g>(
    ops: &Ops<'g>,
    active: Value<'g>,
    frozen: Value<'g>,
    scatter_inv_perm: Value<'g>,
    token_axis: usize,
) -> AuthorResult<Value<'g>> {
    let merged = ops.concat(&[active, frozen], token_axis)?;
    ops.gather_rows(merged, scatter_inv_perm, token_axis)
}

/// Exact on-device analytical background interpolation `w_src * z_src_frozen + w_anchor * x_bg_anchor`.
pub fn interpolate_bg_tokens<'g>(
    ops: &Ops<'g>,
    z_src_frozen: Value<'g>,
    x_bg_anchor: Value<'g>,
    w_src: f32,
    w_anchor: f32,
) -> AuthorResult<Value<'g>> {
    if w_anchor == 0.0 && w_src == 1.0 {
        return Ok(z_src_frozen);
    }
    if w_src == 0.0 && w_anchor == 1.0 {
        return Ok(x_bg_anchor);
    }
    let a = ops.scale(z_src_frozen, w_src)?;
    let b = ops.scale(x_bg_anchor, w_anchor)?;
    ops.add(a, b)
}

/// Convert a [`strassen::Error`](Error) from shared RegionE helpers into [`AuthorError::InvalidOp`].
pub fn regione_author_err(op: &str, err: Error) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: err.to_string(),
    }
}

/// Compute 8-connected Chebyshev ring distance from every `seed == true` cell on an `h × w` grid.
fn bfs_ring_distance_2d(seed: &[bool], h: usize, w: usize) -> Vec<u32> {
    let n = h * w;
    let mut dist = vec![u32::MAX; n];
    let mut queue = VecDeque::new();
    for (idx, &is_seed) in seed.iter().enumerate() {
        if is_seed {
            dist[idx] = 0;
            queue.push_back(idx);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let next_d = dist[idx].saturating_add(1);
        let (y, x) = (idx / w, idx % w);
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(h - 1);
        let x_lo = x.saturating_sub(1);
        let x_hi = (x + 1).min(w - 1);
        for ny in y_lo..=y_hi {
            let row_off = ny * w;
            for nx in x_lo..=x_hi {
                let nidx = row_off + nx;
                if dist[nidx] == u32::MAX {
                    dist[nidx] = next_d;
                    queue.push_back(nidx);
                }
            }
        }
    }
    dist
}

/// Per-channel scale normalization + whole-frame mean shift computed from `x0_hat` and `z_src`.
struct GlobalChannelStats {
    inv_scale: Vec<f32>,
    global_mean_shift: f32,
    max_channel_mean_shift: f32,
}

fn compute_global_channel_stats(
    x0_hat: &[f32],
    z_src: &[f32],
    total_tokens: usize,
    channels: usize,
) -> Option<GlobalChannelStats> {
    let inv_n = 1.0_f64 / (total_tokens as f64);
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
    let mut mean_shift_sq = 0.0_f64;
    let mut max_channel_mean_shift = 0.0_f32;
    for c in 0..channels {
        let scale = var_src[c].sqrt().max(global_std * 0.25).max(0.5);
        inv_scale[c] = (1.0 / scale) as f32;
        let dm = (mean_out[c] - mean_src[c]) / scale;
        mean_shift_sq += dm * dm;
        max_channel_mean_shift = max_channel_mean_shift.max(dm.abs() as f32);
    }
    let global_mean_shift = (mean_shift_sq / (channels as f64)).sqrt() as f32;
    Some(GlobalChannelStats {
        inv_scale,
        global_mean_shift,
        max_channel_mean_shift,
    })
}

/// Pre-mask 2×2 quadrant + left/right & top/bottom half-frame 25%-trimmed IQM directional lighting
/// metrics. Immune to a localized object occupying one quadrant (which covers <= 25% of a half)
/// while immediately catching directional lighting across left/right, top/bottom, or >= 2 quadrants.
#[derive(Clone, Copy, Default)]
struct PreMaskDirectionalMetrics {
    max_quadrant_mean_shift: f32,
    exceeding_quadrants: usize,
    half_contrast_rms: f32,
    half_contrast_max_ch: f32,
}

fn compute_pre_mask_directional_metrics(
    x0_hat: &[f32],
    z_src: &[f32],
    inv_scale: &[f32],
    h_tok: usize,
    w_tok: usize,
    channels: usize,
    cfg: &RegionePruneConfig,
) -> PreMaskDirectionalMetrics {
    if h_tok < 2 || w_tok < 2 {
        return PreMaskDirectionalMetrics::default();
    }
    let mid_y = h_tok / 2;
    let mid_x = w_tok / 2;
    let mut quad_shifts = [vec![0.0_f32; channels], vec![0.0_f32; channels], vec![0.0_f32; channels], vec![0.0_f32; channels]];
    let mut half_shifts = [vec![0.0_f32; channels], vec![0.0_f32; channels], vec![0.0_f32; channels], vec![0.0_f32; channels]];
    let max_quad_len = (h_tok - mid_y) * (w_tok - mid_x);
    let max_half_len = (h_tok * (w_tok - mid_x)).max((h_tok - mid_y) * w_tok);
    let mut q_buf = [
        Vec::with_capacity(max_quad_len),
        Vec::with_capacity(max_quad_len),
        Vec::with_capacity(max_quad_len),
        Vec::with_capacity(max_quad_len),
    ];
    // 0: left, 1: right, 2: top, 3: bottom
    let mut h_buf = [
        Vec::with_capacity(max_half_len),
        Vec::with_capacity(max_half_len),
        Vec::with_capacity(max_half_len),
        Vec::with_capacity(max_half_len),
    ];
    for c in 0..channels {
        let isc = inv_scale[c];
        for b in &mut q_buf {
            b.clear();
        }
        for b in &mut h_buf {
            b.clear();
        }
        for y in 0..h_tok {
            let bottom = usize::from(y >= mid_y);
            let row_base = y * w_tok;
            for x in 0..w_tok {
                let right = usize::from(x >= mid_x);
                let idx = (row_base + x) * channels + c;
                let d = (x0_hat[idx] - z_src[idx]) * isc;
                q_buf[bottom * 2 + right].push(d);
                h_buf[right].push(d);
                h_buf[2 + bottom].push(d);
            }
        }
        for q in 0..4 {
            quad_shifts[q][c] = trimmed_mean_f32_in_place(&mut q_buf[q]);
            half_shifts[q][c] = trimmed_mean_f32_in_place(&mut h_buf[q]);
        }
    }

    let inv_c = 1.0_f64 / (channels as f64);
    let mut max_quadrant_mean_shift = 0.0_f32;
    let mut exceeding_quadrants = 0usize;
    for q_shift in &quad_shifts {
        let mut sq = 0.0_f64;
        let mut max_ch = 0.0_f32;
        for &v in q_shift {
            sq += f64::from(v) * f64::from(v);
            max_ch = max_ch.max(v.abs());
        }
        let rms = (sq * inv_c).sqrt() as f32;
        max_quadrant_mean_shift = max_quadrant_mean_shift.max(rms);
        if rms > cfg.max_quadrant_mean_shift || max_ch > cfg.max_quadrant_channel_mean_shift {
            exceeding_quadrants += 1;
        }
    }

    let mut lr_sq = 0.0_f64;
    let mut tb_sq = 0.0_f64;
    let mut half_contrast_max_ch = 0.0_f32;
    for c in 0..channels {
        let d_lr = (half_shifts[0][c] - half_shifts[1][c]).abs();
        let d_tb = (half_shifts[2][c] - half_shifts[3][c]).abs();
        lr_sq += f64::from(d_lr) * f64::from(d_lr);
        tb_sq += f64::from(d_tb) * f64::from(d_tb);
        half_contrast_max_ch = half_contrast_max_ch.max(d_lr).max(d_tb);
    }
    let half_contrast_rms = ((lr_sq * inv_c).sqrt().max((tb_sq * inv_c).sqrt())) as f32;

    PreMaskDirectionalMetrics {
        max_quadrant_mean_shift,
        exceeding_quadrants,
        half_contrast_rms,
        half_contrast_max_ch,
    }
}

/// Frozen-token 4-quadrant (2×2) per-channel mean shift, inter-quadrant contrast, and
/// inner-vs-outer radial contrast. Shared by Pass 5 of [`select_regione_partition`] AND
/// [`check_regione_refresh_drift`] so probe-time and refresh-time directional lighting + vignette
/// detection enforce the exact same invariant.
#[derive(Clone, Copy, Default)]
struct FrozenDirectionalMetrics {
    max_quadrant_mean_shift: f32,
    max_quadrant_channel_shift: f32,
    quadrant_contrast_rms: f32,
    quadrant_contrast_max_ch: f32,
    radial_contrast_rms: f32,
    radial_contrast_max_ch: f32,
}

impl FrozenDirectionalMetrics {
    #[inline]
    fn exceeds(&self, cfg: &RegionePruneConfig) -> bool {
        self.max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
            || self.max_quadrant_channel_shift > cfg.max_quadrant_channel_mean_shift
            || self.quadrant_contrast_rms > cfg.max_quadrant_contrast
            || self.quadrant_contrast_max_ch > cfg.max_quadrant_channel_contrast
            || self.radial_contrast_rms > cfg.max_quadrant_contrast
            || self.radial_contrast_max_ch > cfg.max_quadrant_channel_contrast
    }
}

fn compute_frozen_directional_metrics(
    x0_hat: &[f32],
    z_src: &[f32],
    inv_scale: &[f32],
    is_frozen: &[bool],
    h_tok: usize,
    w_tok: usize,
    channels: usize,
) -> FrozenDirectionalMetrics {
    if h_tok < 2 || w_tok < 2 {
        return FrozenDirectionalMetrics::default();
    }
    let mid_y = h_tok / 2;
    let mid_x = w_tok / 2;
    let inner_y_lo = h_tok / 4;
    let inner_y_hi = h_tok - inner_y_lo;
    let inner_x_lo = w_tok / 4;
    let inner_x_hi = w_tok - inner_x_lo;

    let mut q_sums = [
        vec![0.0_f64; channels],
        vec![0.0_f64; channels],
        vec![0.0_f64; channels],
        vec![0.0_f64; channels],
    ];
    let mut q_counts = [0usize; 4];
    let mut q_totals = [0usize; 4];
    let mut inner_sums = vec![0.0_f64; channels];
    let mut outer_sums = vec![0.0_f64; channels];
    let mut inner_count = 0usize;
    let mut outer_count = 0usize;

    for y in 0..h_tok {
        let qy = usize::from(y >= mid_y);
        let in_y = y >= inner_y_lo && y < inner_y_hi;
        let row_base = y * w_tok;
        for x in 0..w_tok {
            let qx = usize::from(x >= mid_x);
            let q = qy * 2 + qx;
            q_totals[q] += 1;
            let idx = row_base + x;
            if !is_frozen[idx] {
                continue;
            }
            let in_center = in_y && x >= inner_x_lo && x < inner_x_hi;
            q_counts[q] += 1;
            if in_center {
                inner_count += 1;
            } else {
                outer_count += 1;
            }
            let off = idx * channels;
            let s_row = &z_src[off..off + channels];
            let o_row = &x0_hat[off..off + channels];
            let q_acc = &mut q_sums[q];
            let r_acc = if in_center {
                &mut inner_sums
            } else {
                &mut outer_sums
            };
            for c in 0..channels {
                let d = f64::from((o_row[c] - s_row[c]) * inv_scale[c]);
                q_acc[c] += d;
                r_acc[c] += d;
            }
        }
    }

    let inv_c = 1.0_f64 / (channels as f64);
    let mut valid_quads = [false; 4];
    let mut valid_quad_count = 0usize;
    let mut max_quadrant_mean_shift = 0.0_f32;
    let mut max_quadrant_channel_shift = 0.0_f32;
    for q in 0..4 {
        let min_needed = (q_totals[q] / 8).max(4);
        if q_counts[q] < min_needed {
            continue;
        }
        valid_quads[q] = true;
        valid_quad_count += 1;
        let inv_q = 1.0_f64 / (q_counts[q] as f64);
        let mut sq = 0.0_f64;
        for v in &mut q_sums[q] {
            *v *= inv_q;
            sq += (*v) * (*v);
            max_quadrant_channel_shift = max_quadrant_channel_shift.max(v.abs() as f32);
        }
        let rms = (sq * inv_c).sqrt() as f32;
        max_quadrant_mean_shift = max_quadrant_mean_shift.max(rms);
    }

    let mut quadrant_contrast_rms = 0.0_f32;
    let mut quadrant_contrast_max_ch = 0.0_f32;
    if valid_quad_count >= 2 {
        let mut spread_sq = 0.0_f64;
        for c in 0..channels {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for q in 0..4 {
                if valid_quads[q] {
                    let v = q_sums[q][c];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            let diff = hi - lo;
            spread_sq += diff * diff;
            quadrant_contrast_max_ch = quadrant_contrast_max_ch.max(diff as f32);
        }
        quadrant_contrast_rms = (spread_sq * inv_c).sqrt() as f32;
    }

    let mut radial_contrast_rms = 0.0_f32;
    let mut radial_contrast_max_ch = 0.0_f32;
    let total_tokens = h_tok * w_tok;
    let min_radial = (total_tokens / 16).max(4);
    if inner_count >= min_radial && outer_count >= min_radial {
        let inv_in = 1.0_f64 / (inner_count as f64);
        let inv_out = 1.0_f64 / (outer_count as f64);
        let mut rad_sq = 0.0_f64;
        for c in 0..channels {
            let diff = (inner_sums[c] * inv_in - outer_sums[c] * inv_out).abs();
            rad_sq += diff * diff;
            radial_contrast_max_ch = radial_contrast_max_ch.max(diff as f32);
        }
        radial_contrast_rms = (rad_sq * inv_c).sqrt() as f32;
    }

    FrozenDirectionalMetrics {
        max_quadrant_mean_shift,
        max_quadrant_channel_shift,
        quadrant_contrast_rms,
        quadrant_contrast_max_ch,
        radial_contrast_rms,
        radial_contrast_max_ch,
    }
}

/// Partition packed `[h_tok * w_tok, channels]` probe clean estimate `x0_hat` vs same-grid source
/// latent `z_src` into a CUDA-Graph-friendly real-border-padded coarse bucket (`25%` or `50%`) or
/// return a strict auto-bypass decision.
pub fn select_regione_partition(
    x0_hat: &[f32],
    z_src: &[f32],
    h_tok: usize,
    w_tok: usize,
    channels: usize,
    cfg: &RegionePruneConfig,
) -> Result<RegioneDecision> {
    cfg.validate()?;
    let total_tokens = h_tok
        .checked_mul(w_tok)
        .ok_or_else(|| Error::Config("token grid overflow".into()))?;
    if total_tokens == 0 || channels == 0 {
        return Err(Error::Config(format!(
            "select_regione_partition requires non-empty grid ({h_tok}x{w_tok}x{channels})"
        )));
    }
    let expected = total_tokens
        .checked_mul(channels)
        .ok_or_else(|| Error::Config("latent element count overflow".into()))?;
    if x0_hat.len() != expected || z_src.len() != expected {
        return Err(Error::Config(format!(
            "select_regione_partition len mismatch: x0_hat={}, z_src={}, expected={expected}",
            x0_hat.len(),
            z_src.len()
        )));
    }

    let long_dim = h_tok.max(w_tok);
    let halo_tokens = ((long_dim as f64) * cfg.halo_side_fraction)
        .ceil()
        .max(0.0) as usize;
    let halo_tokens = halo_tokens.max(cfg.min_halo_tokens);

    let make_stats = |raw_active_tokens,
                      hysteresis_active_tokens,
                      dilated_active_tokens,
                      bucket_tokens,
                      global_mean_shift,
                      max_channel_mean_shift,
                      max_quadrant_mean_shift,
                      quadrant_contrast_shift,
                      radial_contrast_shift,
                      ring_p50_energy,
                      inactive_mean_energy,
                      p25_energy,
                      p50_energy,
                      p90_energy,
                      max_cell_energy| {
        RegioneSelectionStats {
            total_tokens,
            raw_active_tokens,
            hysteresis_active_tokens,
            dilated_active_tokens,
            bucket_tokens,
            frozen_tokens: total_tokens.saturating_sub(bucket_tokens),
            halo_tokens,
            probe_sigma: 0.0,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            quadrant_contrast_shift,
            radial_contrast_shift,
            ring_p50_energy,
            inactive_mean_energy,
            p25_energy,
            p50_energy,
            p90_energy,
            max_cell_energy,
        }
    };

    // Early check: ensure at least the 25% bucket fits strictly below `total_tokens`.
    if choose_coarse_bucket(1, total_tokens, cfg).is_none() {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::TooFewTokens,
            stats: make_stats(
                0, 0, 0, total_tokens, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ),
        });
    }

    // Pass 1: Finiteness guard + per-channel source scale & whole-frame mean shift.
    let Some(global_stats) = compute_global_channel_stats(x0_hat, z_src, total_tokens, channels)
    else {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::NonFiniteLatent,
            stats: make_stats(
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
                f32::NAN,
                f32::NAN,
            ),
        });
    };
    let GlobalChannelStats {
        inv_scale,
        global_mean_shift,
        max_channel_mean_shift,
    } = global_stats;

    // Pass 2a: Per-channel 25%-trimmed interquartile mean (IQM) DC-centered per-token RMS L2 diff
    // energy + energy percentiles (`p25/p50/p90/max`).
    let mut dc_bias = vec![0.0_f32; channels];
    let mut diff_scratch = vec![0.0_f32; total_tokens];
    for c in 0..channels {
        for t in 0..total_tokens {
            let idx = t * channels + c;
            diff_scratch[t] = x0_hat[idx] - z_src[idx];
        }
        dc_bias[c] = trimmed_mean_f32_in_place(&mut diff_scratch);
    }

    let inv_c = 1.0_f32 / (channels as f32);
    let mut energy = vec![0.0_f32; total_tokens];
    let mut max_cell_energy = 0.0_f32;
    for t in 0..total_tokens {
        let off = t * channels;
        let s_row = &z_src[off..off + channels];
        let o_row = &x0_hat[off..off + channels];
        let mut sq = 0.0_f32;
        for c in 0..channels {
            let d = (o_row[c] - s_row[c] - dc_bias[c]) * inv_scale[c];
            sq += d * d;
        }
        let e = (sq * inv_c).sqrt();
        energy[t] = e;
        if e > max_cell_energy {
            max_cell_energy = e;
        }
    }
    let (p25_energy, p50_energy, p90_energy) = energy_percentiles_f32(&energy);

    let bg_floor = p50_energy.min(cfg.max_inactive_mean_energy);
    let eff_core_threshold = cfg
        .cell_energy_threshold
        .max(bg_floor + cfg.bg_core_margin)
        .max(bg_floor * DEFAULT_REGIONE_BG_CORE_MULTIPLIER);
    let eff_subtle_threshold = cfg
        .subtle_cell_energy_threshold
        .max(bg_floor + cfg.bg_subtle_margin)
        .max(bg_floor * DEFAULT_REGIONE_BG_SUBTLE_MULTIPLIER)
        .min(eff_core_threshold);

    let mut raw_active = vec![false; total_tokens];
    let mut raw_active_tokens = 0usize;
    let mut base_core_tokens = 0usize;
    for (t, &e) in energy.iter().enumerate() {
        if e > cfg.cell_energy_threshold {
            base_core_tokens += 1;
        }
        if e > eff_core_threshold {
            raw_active[t] = true;
            raw_active_tokens += 1;
        }
    }

    // Pass 2b: Whole-frame AND 4-quadrant / half-frame directional lighting guards.
    let pre_dir = compute_pre_mask_directional_metrics(
        x0_hat, z_src, &inv_scale, h_tok, w_tok, channels, cfg,
    );

    if global_mean_shift > cfg.max_global_mean_shift
        || max_channel_mean_shift > cfg.max_channel_mean_shift
    {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::GlobalMeanShift,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if pre_dir.half_contrast_rms > cfg.max_quadrant_contrast
        || pre_dir.half_contrast_max_ch > cfg.max_quadrant_channel_contrast
        || pre_dir.exceeding_quadrants >= 2
    {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::DirectionalMeanShift,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if p50_energy > cfg.max_inactive_mean_energy {
        let inv_n = 1.0_f64 / (total_tokens as f64);
        let mean_all = (energy.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_n) as f32;
        let reason = if p25_energy <= cfg.max_inactive_mean_energy
            && (base_core_tokens as f64 / total_tokens as f64) > cfg.max_active_fraction
        {
            RegioneBypassReason::ActiveFractionExceeded
        } else {
            RegioneBypassReason::BackgroundEnergyExceeded
        };
        return Ok(RegioneDecision::Bypass {
            reason,
            stats: make_stats(
                base_core_tokens,
                0,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                mean_all,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if (raw_active_tokens as f64 / total_tokens as f64) > cfg.max_active_fraction {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::ActiveFractionExceeded,
            stats: make_stats(
                raw_active_tokens,
                0,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    if raw_active_tokens == 0 {
        let reason = if max_cell_energy > cfg.identity_energy_epsilon
            || global_mean_shift > cfg.identity_energy_epsilon
        {
            RegioneBypassReason::SubtleBelowThreshold
        } else {
            RegioneBypassReason::NoActiveCore
        };
        return Ok(RegioneDecision::Bypass {
            reason,
            stats: make_stats(
                0,
                0,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    // Pass 3a: 3×3 speck despeckle + 8-connected hysteresis expansion into cast-shadow tails.
    let strong_singleton = eff_core_threshold + DEFAULT_REGIONE_STRONG_SINGLETON_MARGIN;
    let (despeckled, despeckled_tokens) =
        despeckle_bool_mask_2d(&raw_active, &energy, h_tok, w_tok, strong_singleton);
    if despeckled_tokens == 0 {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::SubtleBelowThreshold,
            stats: make_stats(
                0,
                0,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }
    let (hysteresis_active, hysteresis_active_tokens) =
        hysteresis_expand_2d(&despeckled, &energy, h_tok, w_tok, eff_subtle_threshold);
    if (hysteresis_active_tokens as f64 / total_tokens as f64) > cfg.max_active_fraction {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::ActiveFractionExceeded,
            stats: make_stats(
                raw_active_tokens,
                hysteresis_active_tokens,
                0,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    }

    // Pass 3b: Generous spatial dilation halo around the hysteresis-expanded ROI.
    let mut active = dilate_bool_mask_2d(&hysteresis_active, h_tok, w_tok, halo_tokens);
    let dilated_active_tokens = active.iter().filter(|&&v| v).count();
    let dist_from_dilated = bfs_ring_distance_2d(&active, h_tok, w_tok);

    let Some(bucket_tokens) = choose_coarse_bucket(dilated_active_tokens, total_tokens, cfg) else {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::ActiveFractionExceeded,
            stats: make_stats(
                raw_active_tokens,
                hysteresis_active_tokens,
                dilated_active_tokens,
                total_tokens,
                global_mean_shift,
                max_channel_mean_shift,
                pre_dir.max_quadrant_mean_shift,
                pre_dir.half_contrast_rms,
                0.0,
                p50_energy,
                p50_energy,
                p25_energy,
                p50_energy,
                p90_energy,
                max_cell_energy,
            ),
        });
    };

    // Pass 4: Fill `bucket_tokens - dilated_active_tokens` slack with highest-energy real
    // border/halo tokens around the dilated ROI (zero dummy tokens, deterministic tie-break).
    let slack = bucket_tokens.saturating_sub(dilated_active_tokens);
    if slack > 0 {
        let band_width = (halo_tokens.max(4)) as u32;
        let mut candidates: Vec<(u32, f32, u32, usize)> =
            Vec::with_capacity(total_tokens.saturating_sub(dilated_active_tokens));
        for (idx, &is_act) in active.iter().enumerate() {
            if !is_act {
                let d = dist_from_dilated[idx];
                let band = d.saturating_sub(1) / band_width;
                candidates.push((band, energy[idx], d, idx));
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

    // Pass 5: Strict frozen-background guards (never looser than Pixel-Snapback #6301):
    //   5a. Frozen mean energy & subtle-tail fraction (<= 10%).
    //   5b. Beside-the-edit fade ring check (change must END outside the ROI, not fade across).
    //   5c. Frozen 4-quadrant (2×2) per-channel mean-shift, inter-quadrant contrast, and
    //       inner-vs-outer radial contrast (catches side-lighting and symmetric vignettes).
    let mut is_frozen = vec![false; total_tokens];
    let (mut frozen_count, mut frozen_subtle_count, mut frozen_energy_sum) =
        (0usize, 0usize, 0.0_f64);
    let mut min_frozen_dist = u32::MAX;
    for (idx, &is_act) in active.iter().enumerate() {
        if !is_act {
            is_frozen[idx] = true;
            let e = energy[idx];
            frozen_count += 1;
            frozen_energy_sum += f64::from(e);
            if e > eff_subtle_threshold {
                frozen_subtle_count += 1;
            }
            min_frozen_dist = min_frozen_dist.min(dist_from_dilated[idx]);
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

    let ring_width = halo_tokens.max(4) as u32;
    let ring_hi = min_frozen_dist.saturating_add(ring_width.saturating_sub(1));
    let mut ring_energies = Vec::new();
    for (idx, &froz) in is_frozen.iter().enumerate() {
        if froz && dist_from_dilated[idx] <= ring_hi {
            ring_energies.push(energy[idx]);
        }
    }
    let ring_p50_energy = if ring_energies.is_empty() {
        0.0
    } else {
        let mid = ring_energies.len() / 2;
        *ring_energies.select_nth_unstable_by(mid, f32::total_cmp).1
    };

    let frozen_dir = compute_frozen_directional_metrics(
        x0_hat, z_src, &inv_scale, &is_frozen, h_tok, w_tok, channels,
    );
    let max_quadrant_mean_shift = pre_dir
        .max_quadrant_mean_shift
        .max(frozen_dir.max_quadrant_mean_shift);
    let quadrant_contrast_shift = pre_dir
        .half_contrast_rms
        .max(frozen_dir.quadrant_contrast_rms);

    let stats = make_stats(
        raw_active_tokens,
        hysteresis_active_tokens,
        dilated_active_tokens,
        bucket_tokens,
        global_mean_shift,
        max_channel_mean_shift,
        max_quadrant_mean_shift,
        quadrant_contrast_shift,
        frozen_dir.radial_contrast_rms,
        ring_p50_energy,
        inactive_mean_energy,
        p25_energy,
        p50_energy,
        p90_energy,
        max_cell_energy,
    );

    if frozen_dir.exceeds(cfg) {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::DirectionalMeanShift,
            stats,
        });
    }

    if inactive_mean_energy > cfg.max_inactive_mean_energy
        || inactive_subtle_frac > cfg.max_inactive_subtle_fraction
        || ring_p50_energy > eff_subtle_threshold
    {
        return Ok(RegioneDecision::Bypass {
            reason: RegioneBypassReason::BackgroundEnergyExceeded,
            stats,
        });
    }

    // Pass 6: Emit strictly ascending disjoint `active_indices`, `frozen_indices`, and exact
    // length-`N` inverse gather permutation `scatter_inv_perm`.
    let mut active_indices = Vec::with_capacity(bucket_tokens);
    let mut frozen_indices = Vec::with_capacity(total_tokens - bucket_tokens);
    let mut scatter_inv_perm = vec![0i32; total_tokens];
    for (idx, &is_act) in active.iter().enumerate() {
        let idx_i32 = i32::try_from(idx)
            .map_err(|_| Error::Config(format!("token index {idx} overflows i32")))?;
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
    debug_assert_eq!(active_indices.len(), bucket_tokens);
    debug_assert_eq!(frozen_indices.len(), total_tokens - bucket_tokens);

    Ok(RegioneDecision::Prune(RegionePartition {
        active_indices,
        frozen_indices,
        scatter_inv_perm,
        stats,
    }))
}

/// Re-evaluate `x0_hat` vs. `z_src` on the previously frozen background tokens at the mid-schedule
/// full-canvas refresh step.
///
/// Unfreezes back to 100% full canvas whenever:
/// - non-finite latents appear,
/// - whole-frame or directional (4-quadrant / inner-vs-outer radial) shift exceeds limits,
/// - frozen-region mean energy or subtle-tail fraction exceeds limits, or
/// - any despeckled late-emerging core cluster (`>= 2` active 8-neighbors or strong spike)
///   appears inside the previously frozen region.
pub fn check_regione_refresh_drift(
    x0_hat: &[f32],
    z_src: &[f32],
    partition: &RegionePartition,
    h_tok: usize,
    w_tok: usize,
    channels: usize,
    cfg: &RegionePruneConfig,
) -> Result<RegioneRefreshVerdict> {
    cfg.validate()?;
    let total_tokens = h_tok
        .checked_mul(w_tok)
        .ok_or_else(|| Error::Config("token grid overflow".into()))?;
    let expected = total_tokens
        .checked_mul(channels)
        .ok_or_else(|| Error::Config("latent element count overflow".into()))?;
    if total_tokens == 0
        || channels == 0
        || x0_hat.len() != expected
        || z_src.len() != expected
        || partition.active_indices.len() + partition.frozen_indices.len() != total_tokens
    {
        return Err(Error::Config(format!(
            "check_regione_refresh_drift shape mismatch ({h_tok}x{w_tok}x{channels}, x0={}, z_src={}, part={})",
            x0_hat.len(),
            z_src.len(),
            partition.active_indices.len() + partition.frozen_indices.len()
        )));
    }
    if partition.frozen_indices.is_empty() {
        return Ok(RegioneRefreshVerdict::StayPruned {
            frozen_mean_energy: 0.0,
            frozen_subtle_fraction: 0.0,
            max_quadrant_mean_shift: 0.0,
            quadrant_contrast_shift: 0.0,
        });
    }

    let Some(global_stats) = compute_global_channel_stats(x0_hat, z_src, total_tokens, channels)
    else {
        return Ok(RegioneRefreshVerdict::Unfreeze {
            reason: RegioneBypassReason::NonFiniteLatent,
            frozen_mean_energy: f32::NAN,
            frozen_subtle_fraction: 1.0,
            late_core_tokens: partition.frozen_indices.len(),
            max_quadrant_mean_shift: f32::NAN,
            quadrant_contrast_shift: f32::NAN,
        });
    };
    let GlobalChannelStats {
        inv_scale,
        global_mean_shift,
        max_channel_mean_shift,
    } = global_stats;

    let mut is_frozen = vec![false; total_tokens];
    for &fi in &partition.frozen_indices {
        let u = usize::try_from(fi).map_err(|_| {
            Error::Config(format!("check_regione_refresh_drift invalid frozen index {fi}"))
        })?;
        if u >= total_tokens {
            return Err(Error::Config(format!(
                "check_regione_refresh_drift frozen index {u} >= {total_tokens}"
            )));
        }
        is_frozen[u] = true;
    }

    let frozen_dir = compute_frozen_directional_metrics(
        x0_hat, z_src, &inv_scale, &is_frozen, h_tok, w_tok, channels,
    );

    // Per-channel 25%-trimmed IQM DC bias computed strictly over frozen tokens.
    let n_frozen = partition.frozen_indices.len();
    let mut dc_frozen = vec![0.0_f32; channels];
    let mut diff_scratch = vec![0.0_f32; n_frozen];
    for c in 0..channels {
        for (k, &fi) in partition.frozen_indices.iter().enumerate() {
            let idx = (fi as usize) * channels + c;
            diff_scratch[k] = x0_hat[idx] - z_src[idx];
        }
        dc_frozen[c] = trimmed_mean_f32_in_place(&mut diff_scratch);
    }

    let inv_c = 1.0_f32 / (channels as f32);
    let mut full_energy = vec![0.0_f32; total_tokens];
    let mut frozen_energies = Vec::with_capacity(n_frozen);
    let mut energy_sum = 0.0_f64;
    for &fi in &partition.frozen_indices {
        let t = fi as usize;
        let off = t * channels;
        let s_row = &z_src[off..off + channels];
        let o_row = &x0_hat[off..off + channels];
        let mut sq = 0.0_f32;
        for c in 0..channels {
            let d = (o_row[c] - s_row[c] - dc_frozen[c]) * inv_scale[c];
            sq += d * d;
        }
        let e = (sq * inv_c).sqrt();
        full_energy[t] = e;
        frozen_energies.push(e);
        energy_sum += f64::from(e);
    }
    let frozen_mean_energy = (energy_sum / (n_frozen as f64)) as f32;
    let (_, p50_frozen, _) = energy_percentiles_f32(&frozen_energies);
    let bg_floor = p50_frozen.min(cfg.max_inactive_mean_energy);
    let eff_core_threshold = cfg
        .cell_energy_threshold
        .max(bg_floor + cfg.bg_core_margin)
        .max(bg_floor * DEFAULT_REGIONE_BG_CORE_MULTIPLIER);
    let eff_subtle_threshold = cfg
        .subtle_cell_energy_threshold
        .max(bg_floor + cfg.bg_subtle_margin)
        .max(bg_floor * DEFAULT_REGIONE_BG_SUBTLE_MULTIPLIER)
        .min(eff_core_threshold);

    let mut raw_late = vec![false; total_tokens];
    let mut frozen_subtle_count = 0usize;
    for &fi in &partition.frozen_indices {
        let t = fi as usize;
        let e = full_energy[t];
        if e > eff_subtle_threshold {
            frozen_subtle_count += 1;
        }
        if e > eff_core_threshold {
            raw_late[t] = true;
        }
    }
    let frozen_subtle_fraction = frozen_subtle_count as f64 / (n_frozen as f64);
    let strong_singleton = eff_core_threshold + DEFAULT_REGIONE_STRONG_SINGLETON_MARGIN;
    let (_, late_core_tokens) =
        despeckle_bool_mask_2d(&raw_late, &full_energy, h_tok, w_tok, strong_singleton);

    if global_mean_shift > cfg.max_global_mean_shift
        || max_channel_mean_shift > cfg.max_channel_mean_shift
    {
        return Ok(RegioneRefreshVerdict::Unfreeze {
            reason: RegioneBypassReason::GlobalMeanShift,
            frozen_mean_energy,
            frozen_subtle_fraction,
            late_core_tokens,
            max_quadrant_mean_shift: frozen_dir.max_quadrant_mean_shift,
            quadrant_contrast_shift: frozen_dir.quadrant_contrast_rms,
        });
    }
    if frozen_dir.exceeds(cfg) {
        return Ok(RegioneRefreshVerdict::Unfreeze {
            reason: RegioneBypassReason::DirectionalMeanShift,
            frozen_mean_energy,
            frozen_subtle_fraction,
            late_core_tokens,
            max_quadrant_mean_shift: frozen_dir.max_quadrant_mean_shift,
            quadrant_contrast_shift: frozen_dir.quadrant_contrast_rms,
        });
    }
    if late_core_tokens > 0
        || frozen_mean_energy > cfg.max_inactive_mean_energy
        || frozen_subtle_fraction > cfg.max_inactive_subtle_fraction
    {
        return Ok(RegioneRefreshVerdict::Unfreeze {
            reason: RegioneBypassReason::RefreshDriftDetected,
            frozen_mean_energy,
            frozen_subtle_fraction,
            late_core_tokens,
            max_quadrant_mean_shift: frozen_dir.max_quadrant_mean_shift,
            quadrant_contrast_shift: frozen_dir.quadrant_contrast_rms,
        });
    }

    Ok(RegioneRefreshVerdict::StayPruned {
        frozen_mean_energy,
        frozen_subtle_fraction,
        max_quadrant_mean_shift: frozen_dir.max_quadrant_mean_shift,
        quadrant_contrast_shift: frozen_dir.quadrant_contrast_rms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_z_src(h: usize, w: usize, c: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; h * w * c];
        for t in 0..(h * w) {
            for ch in 0..c {
                let phase = ((t * 17 + ch * 31) % 97) as f32 / 97.0;
                out[t * c + ch] = (phase * std::f32::consts::TAU).sin() * 1.25;
            }
        }
        out
    }

    fn flow_match_shifted_sigmas(steps: usize, shift: f64) -> Vec<f64> {
        (0..=steps)
            .map(|i| {
                let t = 1.0 - (i as f64) / (steps as f64);
                if t <= 0.0 {
                    0.0
                } else {
                    (shift * t) / (1.0 + (shift - 1.0) * t)
                }
            })
            .collect()
    }

    fn verify_partition_invariants(p: &RegionePartition, total: usize, align: usize) {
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
            seen[u] = true;
        }
        for &f in &p.frozen_indices {
            let u = f as usize;
            assert!(!seen[u], "overlap or duplicate frozen index {u}");
            seen[u] = true;
        }
        assert!(seen.into_iter().all(|v| v), "partition must cover 0..N");

        let mut merged = Vec::with_capacity(total);
        merged.extend_from_slice(&p.active_indices);
        merged.extend_from_slice(&p.frozen_indices);
        for orig in 0..total {
            assert_eq!(merged[p.scatter_inv_perm[orig] as usize], orig as i32);
        }

        // Active-mask round-trip must reconstruct bit-identical indices & scatter permutation!
        let rebuilt = RegionePartition::from_active_mask(&p.active_mask(), p.stats).unwrap();
        assert_eq!(rebuilt, *p);
    }

    #[test]
    fn x0_hat_from_euler_step_and_analytical_bg_trajectory_are_exact() {
        let sigmas = flow_match_shifted_sigmas(16, 16.0);
        let sigma = sigmas[4];
        let sigma_next = sigmas[5];
        let dt = (sigma_next - sigma) as f32;

        let x0_true: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).cos() * 1.8).collect();
        let eps: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.29 + 0.7).sin() * 1.1).collect();
        let x_before: Vec<f32> = x0_true
            .iter()
            .zip(&eps)
            .map(|(&z, &e)| ((1.0 - sigma) * f64::from(z) + sigma * f64::from(e)) as f32)
            .collect();
        let v_true: Vec<f32> = eps.iter().zip(&x0_true).map(|(&e, &z)| e - z).collect();
        let x_after: Vec<f32> = x_before
            .iter()
            .zip(&v_true)
            .map(|(&xb, &v)| xb + dt * v)
            .collect();

        let x0_direct = estimate_x0_from_velocity_f32(&x_before, &v_true, sigma).unwrap();
        let x0_euler =
            estimate_x0_from_euler_step_f32(&x_before, &x_after, sigma, sigma_next).unwrap();
        for i in 0..x0_true.len() {
            assert!((x0_direct[i] - x0_true[i]).abs() < 1e-5);
            assert!((x0_euler[i] - x0_true[i]).abs() < 2e-3);
        }

        // Exact analytical trajectory hits x_anchor at sigma_anchor and exact z_src at sigma = 0.
        let anchor_step = 6usize;
        let sigma_anchor = sigmas[anchor_step];
        let z_src = vec![0.4_f32, -1.2, 2.5, -0.75, 0.0, 1.1, -0.3, 0.9];
        let x_anchor = vec![-0.8_f32, 0.5, -1.1, 1.4, 0.6, -0.9, 1.3, -0.2];
        assert_eq!(
            interpolate_bg_latent_f32(&z_src, &x_anchor, 0.0, sigma_anchor).unwrap(),
            z_src
        );
        assert_eq!(
            interpolate_bg_latent_f32(&z_src, &x_anchor, sigma_anchor, sigma_anchor).unwrap(),
            x_anchor
        );
    }

    #[test]
    fn coarse_buckets_border_padding_and_directional_vignette_fade_auto_bypass() {
        let cfg = RegionePruneConfig::default();
        let (h, w, c) = (64, 64, 64);
        let z_src = synthetic_z_src(h, w, c);

        // 1. Genuine localized 10×10 edit + right-side subtle reflection prunes into 25% bucket.
        let mut x0_local = z_src.clone();
        for y in 26..36 {
            for x in 26..36 {
                let off = (y * w + x) * c;
                for ch in 0..c {
                    x0_local[off + ch] += if (y + x + ch) % 2 == 0 { 1.2 } else { -1.2 };
                }
            }
        }
        for y in 26..36 {
            for x in 40..44 {
                let off = (y * w + x) * c;
                for ch in 0..c {
                    x0_local[off + ch] += if (y + x + ch) % 2 == 0 { 0.09 } else { -0.09 };
                }
            }
        }
        let dec = select_regione_partition(&x0_local, &z_src, h, w, c, &cfg).unwrap();
        let RegioneDecision::Prune(part) = dec else {
            panic!("expected localized 10x10 edit to prune into 25% bucket, got {dec:?}");
        };
        verify_partition_invariants(&part, h * w, 128);
        assert_eq!(part.stats.bucket_tokens, 1024);
        for x in 40..44 {
            assert!(part.active_indices.binary_search(&((30 * w + x) as i32)).is_ok());
        }

        // 2. Zero-mean directional side-lighting (left half +0.40, right half -0.40):
        //    whole-frame global_mean_shift == 0.0, MUST strictly bypass as DirectionalMeanShift!
        let mut side_light = x0_local.clone();
        for y in 0..h {
            for x in 0..w {
                let delta = if x < w / 2 { 0.40 } else { -0.40 };
                let off = (y * w + x) * c;
                for ch in 0..c {
                    side_light[off + ch] += delta;
                }
            }
        }
        let side_dec = select_regione_partition(&side_light, &z_src, h, w, c, &cfg).unwrap();
        assert_eq!(
            side_dec.bypass_reason(),
            Some(RegioneBypassReason::DirectionalMeanShift),
            "zero-mean directional side-lighting must never sneak past: {side_dec:?}"
        );
        assert!(side_dec.stats().global_mean_shift < 0.05);

        // 3. Asymmetric left-only golden sunlight (+0.45 left, 0.0 right, whole-frame shift 0.225):
        //    MUST strictly bypass as DirectionalMeanShift!
        let mut left_sun = x0_local.clone();
        for y in 0..h {
            for x in 0..(w / 2) {
                let off = (y * w + x) * c;
                for ch in 0..c {
                    left_sun[off + ch] += 0.45;
                }
            }
        }
        assert_eq!(
            select_regione_partition(&left_sun, &z_src, h, w, c, &cfg)
                .unwrap()
                .bypass_reason(),
            Some(RegioneBypassReason::DirectionalMeanShift)
        );

        // 4. Symmetric radial vignette (center +0.30, outer perimeter -0.30; 0 global shift AND
        //    0 quadrant mean shift!): MUST strictly bypass via inner-vs-outer radial guard!
        let mut vignette = x0_local.clone();
        for y in 0..h {
            for x in 0..w {
                let inner = y >= h / 4 && y < (3 * h) / 4 && x >= w / 4 && x < (3 * w) / 4;
                let delta = if inner { 0.30 } else { -0.30 };
                let off = (y * w + x) * c;
                for ch in 0..c {
                    vignette[off + ch] += delta;
                }
            }
        }
        assert_eq!(
            select_regione_partition(&vignette, &z_src, h, w, c, &cfg)
                .unwrap()
                .bypass_reason(),
            Some(RegioneBypassReason::DirectionalMeanShift)
        );

        // 5. Global relight (0.71 RMS mean shift & 0.613 median energy): caught by GlobalMeanShift.
        let mut global_relight = z_src.clone();
        for t in 0..(h * w) {
            let off = t * c;
            for ch in 0..c {
                let dc = if ch < 2 { 1.75 } else { 0.65 };
                let spatial = if (t + ch) % 2 == 0 { 0.30 } else { -0.30 };
                global_relight[off + ch] += dc + spatial;
            }
        }
        assert_eq!(
            select_regione_partition(&global_relight, &z_src, h, w, c, &cfg)
                .unwrap()
                .bypass_reason(),
            Some(RegioneBypassReason::GlobalMeanShift)
        );

        // 6. Zero-mean relight at 0.613 median energy (above tightened 0.55 cap!): caught!
        let mut zero_mean_relight = z_src.clone();
        for t in 0..(h * w) {
            let off = t * c;
            for ch in 0..c {
                zero_mean_relight[off + ch] += if (t + ch) % 2 == 0 { 0.55 } else { -0.55 };
            }
        }
        assert_eq!(
            select_regione_partition(&zero_mean_relight, &z_src, h, w, c, &cfg)
                .unwrap()
                .bypass_reason(),
            Some(RegioneBypassReason::BackgroundEnergyExceeded)
        );
    }

    #[test]
    fn mid_schedule_refresh_drift_check_unfreezes_late_emerging_edits_and_keeps_clean_bg() {
        let cfg = RegionePruneConfig::default();
        let (h, w, c) = (64, 64, 64);
        let z_src = synthetic_z_src(h, w, c);

        // Probe step sees only a localized center edit -> prunes into 25% bucket.
        let mut x0_probe = z_src.clone();
        for y in 26..36 {
            for x in 26..36 {
                let off = (y * w + x) * c;
                for ch in 0..c {
                    x0_probe[off + ch] += if (y + x + ch) % 2 == 0 { 1.4 } else { -1.4 };
                }
            }
        }
        let RegioneDecision::Prune(part) =
            select_regione_partition(&x0_probe, &z_src, h, w, c, &cfg).unwrap()
        else {
            panic!("expected center edit to prune");
        };

        // Case A: Refresh step shows clean frozen background (tiny 0.12 residual) -> StayPruned!
        let mut x0_clean_refresh = x0_probe.clone();
        for &fi in &part.frozen_indices {
            let off = (fi as usize) * c;
            for ch in 0..c {
                x0_clean_refresh[off + ch] += if ((fi as usize) + ch) % 2 == 0 { 0.10 } else { -0.10 };
            }
        }
        assert!(
            !check_regione_refresh_drift(&x0_clean_refresh, &z_src, &part, h, w, c, &cfg)
                .unwrap()
                .should_unfreeze()
        );

        // Case B: Late-emerging 4×4 object appears in frozen top-left corner -> MUST Unfreeze!
        let mut x0_late_obj = x0_clean_refresh.clone();
        for y in 4..8 {
            for x in 4..8 {
                let off = (y * w + x) * c;
                for ch in 0..c {
                    x0_late_obj[off + ch] += if (y + x + ch) % 2 == 0 { 1.1 } else { -1.1 };
                }
            }
        }
        let late_verdict =
            check_regione_refresh_drift(&x0_late_obj, &z_src, &part, h, w, c, &cfg).unwrap();
        assert!(
            matches!(
                late_verdict,
                RegioneRefreshVerdict::Unfreeze {
                    reason: RegioneBypassReason::RefreshDriftDetected,
                    late_core_tokens,
                    ..
                } if late_core_tokens >= 16
            ),
            "late-emerging frozen corner change must unfreeze: {late_verdict:?}"
        );

        // Case C: Late-emerging directional side-lighting on frozen background -> MUST Unfreeze!
        let mut x0_late_light = x0_clean_refresh.clone();
        for &fi in &part.frozen_indices {
            let t = fi as usize;
            let x = t % w;
            let delta = if x < w / 2 { 0.35 } else { -0.35 };
            let off = t * c;
            for ch in 0..c {
                x0_late_light[off + ch] += delta;
            }
        }
        let light_verdict =
            check_regione_refresh_drift(&x0_late_light, &z_src, &part, h, w, c, &cfg).unwrap();
        assert!(
            matches!(
                light_verdict,
                RegioneRefreshVerdict::Unfreeze {
                    reason: RegioneBypassReason::DirectionalMeanShift,
                    ..
                }
            ),
            "late-emerging side-light must unfreeze: {light_verdict:?}"
        );
    }

    #[test]
    fn schedule_plan_covers_klein_16_step_turbo_and_skips_4_step_turbo() {
        let cfg = RegionePruneConfig::default();
        assert!(RegioneSchedule::plan(&flow_match_shifted_sigmas(4, 16.0), &cfg).is_none());
        assert!(RegioneSchedule::plan(&flow_match_shifted_sigmas(9, 16.0), &cfg).is_none());

        // Klein 16-step Turbo default (`shift = 16.0`): probe_steps = 5, transition = 5,
        // refresh = Some(11), 9 pruned steps (56.25% of schedule!).
        let klein16 = flow_match_shifted_sigmas(16, 16.0);
        let s16 = RegioneSchedule::plan(&klein16, &cfg).unwrap();
        assert_eq!((s16.probe_steps, s16.transition_step, s16.refresh_step), (5, 5, Some(11)));
        assert_eq!(s16.pruned_step_count(), 9);
        assert_eq!(s16.pruned_steps_before_refresh(), 5);
    }
}
