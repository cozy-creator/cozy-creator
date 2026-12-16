//! Blind A/B Pairwise Arena with Position-Swap De-Biasing and Deterministic Bradley-Terry Elo.
//!
//! Compares 2+ models or training checkpoints on the exact same benchmark suite without ever
//! exposing model names to the multimodal judge:
//! - Labels candidates strictly as `"Image 1"` / `"Image 2"` (or `"Video 1"` / `"Video 2"`).
//! - **Position-swap de-biasing (default ON):** evaluates both `(A, B)` and `(B, A)`:
//!   - Consistent win (`1` wins forward AND `2` wins swapped) -> full win (`1.0`).
//!   - Position-inconsistent (`1` wins both OR `2` wins both, or directional mismatch) ->
//!     `PositionBiasTie` (`0.5`, transparently tracked in `position_bias_rate`).
//!   - Explicit tie -> `Tie` (`0.5`).
//! - Pure-Rust iterative MLE **Bradley-Terry / Elo** solver anchored at `1000.0` (exact mean
//!   `1000.0`, 100% deterministic, finite even on undefeated/zero-win models).
//! - Emits `arena.json`, `arena.md`, and optional blind side-by-side PNG comparison strips.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use strassen_media::{
    RgbImage, RoundingMode, decode_image_file_rgb, resize_lanczos3_rgb8, write_image_rgb,
};

use crate::manifest::{EvalItem, EvalTrack};
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, extract_video_data, render_filmstrip,
};
use crate::metrics::vlm_judge::{
    DEFAULT_VLM_MAX_SIDE, DEFAULT_VLM_MAX_TOKENS, PairwiseChoice, VlmImage, VlmJudgeBackend,
    VlmRequest, VlmRubricPreset, build_pairwise_prompt_with_refs, normalize_pair_for_arena,
    parse_pairwise_verdict, resize_for_vlm,
};
use crate::runner::{is_valid_video_file, validate_target_label};
use crate::{EvalError, Result};

/// Anchor rating for Bradley-Terry Elo (mean rating across all models is exactly `1000.0`).
pub const ARENA_ELO_ANCHOR: f64 = 1000.0;

/// Small symmetric regularization pseudo-draw prior per model pair so undefeated or zero-win
/// models always converge to finite, deterministic Bradley-Terry ratings.
const BT_SYMMETRIC_PRIOR: f64 = 1e-3;

const BT_MAX_ITERS: usize = 500;
const BT_TOL: f64 = 1e-10;

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Outcome of one `(model_a, model_b)` comparison on a single item after position-swap resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArenaOutcome {
    /// `model_a` won consistently (forward `1` and swapped `2`, or `1` with `--no-swap`).
    WinA,
    /// `model_b` won consistently (forward `2` and swapped `1`, or `2` with `--no-swap`).
    WinB,
    /// Explicit tie (`tie` both ways, or `tie` with `--no-swap`).
    Tie,
    /// Position-inconsistent verdict across `(A, B)` and `(B, A)` -> scored as `0.5` tie and
    /// counted in `position_bias_rate`.
    PositionBiasTie,
}

impl ArenaOutcome {
    /// Numeric match credit awarded to `(model_a, model_b)`.
    pub fn scores(self) -> (f64, f64) {
        match self {
            Self::WinA => (1.0, 0.0),
            Self::WinB => (0.0, 1.0),
            Self::Tie | Self::PositionBiasTie => (0.5, 0.5),
        }
    }
}

/// Resolve a forward `(A, B)` choice and swapped `(B, A)` choice into a de-biased [`ArenaOutcome`].
pub fn resolve_swapped_outcome(forward: PairwiseChoice, swapped: PairwiseChoice) -> ArenaOutcome {
    match (forward, swapped) {
        (PairwiseChoice::First, PairwiseChoice::Second) => ArenaOutcome::WinA,
        (PairwiseChoice::Second, PairwiseChoice::First) => ArenaOutcome::WinB,
        (PairwiseChoice::Tie, PairwiseChoice::Tie) => ArenaOutcome::Tie,
        // Any position-inconsistent pair (`First/First`, `Second/Second`, or one-sided tie)
        // resolves to a transparent position-bias tie (0.5 each).
        _ => ArenaOutcome::PositionBiasTie,
    }
}

/// Resolve a single unswapped `(A, B)` choice when `--no-swap` is explicitly requested.
pub fn resolve_single_outcome(forward: PairwiseChoice) -> ArenaOutcome {
    match forward {
        PairwiseChoice::First => ArenaOutcome::WinA,
        PairwiseChoice::Second => ArenaOutcome::WinB,
        PairwiseChoice::Tie => ArenaOutcome::Tie,
    }
}

/// Record of one pairwise blind comparison on one benchmark item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaMatchRecord {
    pub item_id: String,
    pub track: EvalTrack,
    pub model_a: String,
    pub model_b: String,
    pub forward_choice: PairwiseChoice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swapped_choice: Option<PairwiseChoice>,
    pub outcome: ArenaOutcome,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub forward_rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub swapped_rationale: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strip_path: Option<String>,
}

/// Default number of deterministic bootstrap resamples for 95% Elo and win-rate CIs.
pub const DEFAULT_BOOTSTRAP_RESAMPLES: usize = 1000;

/// Deterministic PRNG seed for reproducible bootstrap confidence intervals.
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 0xC027_E7A1_B007_574A;

/// Directed pairwise head-to-head statistics for `row_model` against `col_model`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PairwiseStats {
    pub wins: usize,
    pub losses: usize,
    pub ties: usize,
    pub position_bias_ties: usize,
    pub total: usize,
    /// Effective win rate `(wins + 0.5 * (ties + position_bias_ties)) / total` in `[0.0, 1.0]`.
    pub win_rate: f64,
    /// Lower bound of the deterministic 95% bootstrap confidence interval for `win_rate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_rate_ci_low: Option<f64>,
    /// Upper bound of the deterministic 95% bootstrap confidence interval for `win_rate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_rate_ci_high: Option<f64>,
    /// Exact two-sided binomial sign-test p-value over decisive matches (`wins` vs `losses`, H0: p=0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_value: Option<f64>,
}

/// Aggregated leaderboard entry for one model in an [`ArenaReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaModelRating {
    pub rank: usize,
    pub model: String,
    /// Deterministic Bradley-Terry Elo rating anchored so the mean across all models is `1000.0`.
    pub elo: f64,
    /// Lower bound of the deterministic 95% bootstrap confidence interval for `elo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elo_ci_low: Option<f64>,
    /// Upper bound of the deterministic 95% bootstrap confidence interval for `elo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elo_ci_high: Option<f64>,
    pub wins: usize,
    pub losses: usize,
    pub ties: usize,
    pub position_bias_ties: usize,
    pub total_matches: usize,
    pub win_rate: f64,
}

/// Swap-agreement and directional position-bias diagnostics over pairwise Arena matches.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ArenaBiasDiagnostics {
    /// Number of matches evaluated in both `(A, B)` and `(B, A)` orders.
    pub swap_evaluated_matches: usize,
    /// Number of swap-evaluated matches where forward and swapped choices agreed (win or tie).
    pub swap_agreed_matches: usize,
    /// Fraction of swap-evaluated matches where forward and swapped verdicts agreed (`0.0..=1.0`).
    pub swap_agreement_rate: f64,
    /// Swap-evaluated matches where the judge chose Candidate A (position 1) in BOTH orders.
    pub pos1_bias_count: usize,
    /// Swap-evaluated matches where the judge chose Candidate B (position 2) in BOTH orders.
    pub pos2_bias_count: usize,
    /// Swap-evaluated matches with a one-sided tie (e.g. `First` forward, `Tie` swapped).
    pub one_sided_tie_count: usize,
}

/// Compute swap-agreement and directional position-1 / position-2 bias diagnostics from match records.
pub fn compute_arena_bias_diagnostics(matches: &[ArenaMatchRecord]) -> ArenaBiasDiagnostics {
    let mut diag = ArenaBiasDiagnostics::default();
    for rec in matches {
        let Some(swapped) = rec.swapped_choice else {
            continue;
        };
        diag.swap_evaluated_matches += 1;
        match (rec.forward_choice, swapped) {
            (PairwiseChoice::First, PairwiseChoice::Second)
            | (PairwiseChoice::Second, PairwiseChoice::First)
            | (PairwiseChoice::Tie, PairwiseChoice::Tie) => {
                diag.swap_agreed_matches += 1;
            }
            (PairwiseChoice::First, PairwiseChoice::First) => {
                diag.pos1_bias_count += 1;
            }
            (PairwiseChoice::Second, PairwiseChoice::Second) => {
                diag.pos2_bias_count += 1;
            }
            _ => {
                diag.one_sided_tie_count += 1;
            }
        }
    }
    if diag.swap_evaluated_matches > 0 {
        diag.swap_agreement_rate = round4(
            (diag.swap_agreed_matches as f64) / (diag.swap_evaluated_matches as f64),
        );
    }
    diag
}

/// Complete Arena tournament report written to `arena.json` and rendered to `arena.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaReport {
    pub suite_name: String,
    pub timestamp_utc: String,
    pub vlm_judge: String,
    pub vlm_preset: VlmRubricPreset,
    pub swap_debiasing: bool,
    pub models: Vec<String>,
    pub total_matches: usize,
    pub decisive_matches: usize,
    pub explicit_ties: usize,
    pub position_bias_ties: usize,
    /// Fraction of matches that resolved to `PositionBiasTie` (`0.0` when `total_matches == 0`).
    pub position_bias_rate: f64,
    #[serde(default)]
    pub bias_diagnostics: ArenaBiasDiagnostics,
    pub ratings: Vec<ArenaModelRating>,
    pub pairwise_matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>>,
    pub matches: Vec<ArenaMatchRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strips: Vec<String>,
}

/// Configuration for executing [`run_arena`].
#[derive(Debug, Clone)]
pub struct ArenaConfig {
    pub suite_name: String,
    pub preset: VlmRubricPreset,
    pub swap_debiasing: bool,
    pub max_side: usize,
    pub max_tokens: u32,
    pub batch_size: usize,
    pub render_strips: bool,
    pub strip_tile_size: usize,
    pub video_cfg: VideoEvalConfig,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            suite_name: "cozy-eval".to_owned(),
            preset: VlmRubricPreset::VieScore,
            swap_debiasing: true,
            max_side: DEFAULT_VLM_MAX_SIDE,
            max_tokens: DEFAULT_VLM_MAX_TOKENS,
            batch_size: 8,
            render_strips: false,
            strip_tile_size: 320,
            video_cfg: VideoEvalConfig::default(),
        }
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn solve_bt_elo_from_matrices(n: usize, wins: &[Vec<f64>], totals: &[Vec<f64>]) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![ARENA_ELO_ANCHOR];
    }
    let mut p = vec![1.0_f64; n];
    let mut next_p = vec![1.0_f64; n];

    for _ in 0..BT_MAX_ITERS {
        let mut max_log_diff = 0.0_f64;
        for i in 0..n {
            let mut w_i = 0.0_f64;
            let mut denom = 0.0_f64;
            for j in 0..n {
                if i == j {
                    continue;
                }
                w_i += wins[i][j] + BT_SYMMETRIC_PRIOR;
                denom += (totals[i][j] + 2.0 * BT_SYMMETRIC_PRIOR) / (p[i] + p[j]);
            }
            next_p[i] = if denom > 0.0 {
                (w_i / denom).max(1e-12)
            } else {
                1.0
            };
        }
        let mean_log: f64 = next_p.iter().map(|x| x.ln()).sum::<f64>() / (n as f64);
        let norm_factor = (-mean_log).exp();
        for i in 0..n {
            next_p[i] *= norm_factor;
            let diff = (next_p[i].ln() - p[i].ln()).abs();
            if diff > max_log_diff {
                max_log_diff = diff;
            }
        }
        p.copy_from_slice(&next_p);
        if max_log_diff < BT_TOL {
            break;
        }
    }

    let scale = 400.0 / 10.0_f64.ln();
    let raw_elos: Vec<f64> = p
        .iter()
        .map(|&pi| ARENA_ELO_ANCHOR + scale * pi.ln())
        .collect();
    let actual_mean = raw_elos.iter().sum::<f64>() / (n as f64);
    raw_elos
        .into_iter()
        .map(|e| round2(e - (actual_mean - ARENA_ELO_ANCHOR)))
        .collect()
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Exact two-sided binomial sign-test p-value over decisive wins vs losses (`H0: p = 0.5`).
///
/// Computed in log-space (overflow-safe for arbitrary `n`). Returns `None` when `wins + losses == 0`.
pub fn binomial_two_sided_p_value(wins: usize, losses: usize) -> Option<f64> {
    let n = wins.checked_add(losses)?;
    if n == 0 {
        return None;
    }
    let k = wins.min(losses);
    let mut ln_fact = Vec::with_capacity(n + 1);
    ln_fact.push(0.0_f64);
    for i in 1..=n {
        ln_fact.push(ln_fact[i - 1] + (i as f64).ln());
    }
    let n_ln2 = (n as f64) * 2.0_f64.ln();
    let mut tail = 0.0_f64;
    for i in 0..=k {
        let log_prob = ln_fact[n] - ln_fact[i] - ln_fact[n - i] - n_ln2;
        tail += log_prob.exp();
    }
    Some(round4((2.0 * tail).clamp(0.0, 1.0)))
}

/// Compute deterministic 95% percentile bootstrap confidence intervals `[low, high]` for a
/// pairwise effective win rate (`(wins + 0.5 * ties) / total`).
///
/// Returns `None` when `wins + losses + ties == 0` or `num_samples == 0`.
pub fn bootstrap_pairwise_win_rate_ci(
    wins: usize,
    losses: usize,
    ties: usize,
    num_samples: usize,
    seed: u64,
) -> Option<(f64, f64)> {
    let total = wins + losses + ties;
    if total == 0 || num_samples == 0 {
        return None;
    }
    let mut rng = seed;
    let mut draws = Vec::with_capacity(num_samples);
    let w_end = wins as u64;
    let t_end = (wins + ties) as u64;
    let total_u64 = total as u64;
    for _ in 0..num_samples {
        let mut score_sum = 0.0_f64;
        for _ in 0..total {
            let pick = splitmix64_next(&mut rng) % total_u64;
            if pick < w_end {
                score_sum += 1.0;
            } else if pick < t_end {
                score_sum += 0.5;
            }
        }
        draws.push(score_sum / (total as f64));
    }
    draws.sort_by(f64::total_cmp);
    Some((
        round4(percentile_sorted(&draws, 0.025).clamp(0.0, 1.0)),
        round4(percentile_sorted(&draws, 0.975).clamp(0.0, 1.0)),
    ))
}

/// Compute deterministic 95% percentile bootstrap confidence intervals `[low, high]` for
/// Bradley-Terry Elo ratings by resampling `matches` with replacement.
pub fn bootstrap_bradley_terry_elo_ci(
    models: &[String],
    matches: &[ArenaMatchRecord],
    num_samples: usize,
    seed: u64,
) -> Result<BTreeMap<String, (f64, f64)>> {
    if models.is_empty() || matches.is_empty() || num_samples == 0 {
        return Ok(BTreeMap::new());
    }
    let mut unique_models = Vec::with_capacity(models.len());
    for m in models {
        validate_target_label(m)?;
        if !unique_models.contains(m) {
            unique_models.push(m.clone());
        }
    }
    let n = unique_models.len();
    if n < 2 {
        return Ok(BTreeMap::new());
    }
    let idx_by_model: BTreeMap<&str, usize> = unique_models
        .iter()
        .enumerate()
        .map(|(i, m)| (m.as_str(), i))
        .collect();
    let encoded: Vec<(usize, usize, f64, f64)> = matches
        .iter()
        .filter_map(|rec| {
            let ia = *idx_by_model.get(rec.model_a.as_str())?;
            let ib = *idx_by_model.get(rec.model_b.as_str())?;
            if ia == ib {
                return None;
            }
            let (sa, sb) = rec.outcome.scores();
            Some((ia, ib, sa, sb))
        })
        .collect();
    if encoded.is_empty() {
        return Ok(BTreeMap::new());
    }

    let m = encoded.len();
    let m_u64 = m as u64;
    let mut rng = seed;
    let mut per_model_samples: Vec<Vec<f64>> = vec![Vec::with_capacity(num_samples); n];
    let mut wins = vec![vec![0.0_f64; n]; n];
    let mut totals = vec![vec![0.0_f64; n]; n];

    for _ in 0..num_samples {
        for row in &mut wins {
            row.fill(0.0);
        }
        for row in &mut totals {
            row.fill(0.0);
        }
        for _ in 0..m {
            let idx = (splitmix64_next(&mut rng) % m_u64) as usize;
            let (ia, ib, sa, sb) = encoded[idx];
            wins[ia][ib] += sa;
            wins[ib][ia] += sb;
            totals[ia][ib] += 1.0;
            totals[ib][ia] += 1.0;
        }
        let sample_elos = solve_bt_elo_from_matrices(n, &wins, &totals);
        for (i, e) in sample_elos.into_iter().enumerate() {
            per_model_samples[i].push(e);
        }
    }

    let mut out = BTreeMap::new();
    for (i, model) in unique_models.iter().enumerate() {
        per_model_samples[i].sort_by(f64::total_cmp);
        let lo = round2(percentile_sorted(&per_model_samples[i], 0.025));
        let hi = round2(percentile_sorted(&per_model_samples[i], 0.975));
        out.insert(model.clone(), (lo, hi));
    }
    Ok(out)
}

/// Compute deterministic Bradley-Terry MLE Elo ratings anchored at [`ARENA_ELO_ANCHOR`] (`1000.0`).
///
/// Uses Hunter's (2004) Minorization-Maximization (MM) fixed-point iteration with a small
/// symmetric regularization prior (`BT_SYMMETRIC_PRIOR = 1e-3`) so undefeated/zero-win models
/// converge cleanly and deterministically while maintaining exact mean Elo = `1000.0`.
pub fn compute_bradley_terry_elo(
    models: &[String],
    matches: &[ArenaMatchRecord],
) -> Result<BTreeMap<String, f64>> {
    if models.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut unique_models = Vec::with_capacity(models.len());
    for m in models {
        validate_target_label(m)?;
        if !unique_models.contains(m) {
            unique_models.push(m.clone());
        }
    }

    let n = unique_models.len();
    if n == 1 {
        let mut out = BTreeMap::new();
        out.insert(unique_models[0].clone(), ARENA_ELO_ANCHOR);
        return Ok(out);
    }

    let idx_by_model: BTreeMap<&str, usize> = unique_models
        .iter()
        .enumerate()
        .map(|(i, m)| (m.as_str(), i))
        .collect();

    // Effective win matrix w[i][j] and match count matrix total[i][j].
    let mut wins = vec![vec![0.0_f64; n]; n];
    let mut totals = vec![vec![0.0_f64; n]; n];
    for rec in matches {
        if let (Some(&ia), Some(&ib)) = (
            idx_by_model.get(rec.model_a.as_str()),
            idx_by_model.get(rec.model_b.as_str()),
        ) && ia != ib
        {
            let (sa, sb) = rec.outcome.scores();
            wins[ia][ib] += sa;
            wins[ib][ia] += sb;
            totals[ia][ib] += 1.0;
            totals[ib][ia] += 1.0;
        }
    }

    let solved = solve_bt_elo_from_matrices(n, &wins, &totals);
    let mut out = BTreeMap::new();
    for (i, m) in unique_models.iter().enumerate() {
        out.insert(m.clone(), solved[i]);
    }
    Ok(out)
}

/// Assemble an [`ArenaReport`] (pairwise matrix, Bradley-Terry Elo, position-bias stats) from
/// validated model labels and match records.
pub fn build_arena_report(
    suite_name: impl Into<String>,
    vlm_judge: impl Into<String>,
    vlm_preset: VlmRubricPreset,
    swap_debiasing: bool,
    models: &[String],
    matches: Vec<ArenaMatchRecord>,
    strips: Vec<String>,
) -> Result<ArenaReport> {
    if models.len() < 2 {
        return Err(EvalError::Config(
            "arena requires at least 2 models to compare".into(),
        ));
    }
    let mut unique_models = Vec::with_capacity(models.len());
    for m in models {
        validate_target_label(m)?;
        if !unique_models.contains(m) {
            unique_models.push(m.clone());
        }
    }
    if unique_models.len() < 2 {
        return Err(EvalError::Config(
            "arena requires at least 2 distinct models".into(),
        ));
    }

    let mut matrix: BTreeMap<String, BTreeMap<String, PairwiseStats>> = BTreeMap::new();
    for a in &unique_models {
        let mut row = BTreeMap::new();
        for b in &unique_models {
            if a != b {
                row.insert(b.clone(), PairwiseStats::default());
            }
        }
        matrix.insert(a.clone(), row);
    }

    // Filter to valid head-to-head matches between distinct models present in `unique_models`
    // before updating counters or computing Elo so malformed/self/out-of-roster records cannot
    // skew win rates, total_matches, or position_bias_rate.
    let valid_matches: Vec<ArenaMatchRecord> = matches
        .into_iter()
        .filter(|rec| {
            rec.model_a != rec.model_b
                && matrix.contains_key(&rec.model_a)
                && matrix.contains_key(&rec.model_b)
        })
        .collect();

    let mut decisive_matches = 0usize;
    let mut explicit_ties = 0usize;
    let mut position_bias_ties = 0usize;

    for rec in &valid_matches {
        match rec.outcome {
            ArenaOutcome::WinA => {
                decisive_matches += 1;
                if let Some(ab) = matrix.get_mut(&rec.model_a).and_then(|r| r.get_mut(&rec.model_b))
                {
                    ab.wins += 1;
                    ab.total += 1;
                }
                if let Some(ba) = matrix.get_mut(&rec.model_b).and_then(|r| r.get_mut(&rec.model_a))
                {
                    ba.losses += 1;
                    ba.total += 1;
                }
            }
            ArenaOutcome::WinB => {
                decisive_matches += 1;
                if let Some(ab) = matrix.get_mut(&rec.model_a).and_then(|r| r.get_mut(&rec.model_b))
                {
                    ab.losses += 1;
                    ab.total += 1;
                }
                if let Some(ba) = matrix.get_mut(&rec.model_b).and_then(|r| r.get_mut(&rec.model_a))
                {
                    ba.wins += 1;
                    ba.total += 1;
                }
            }
            ArenaOutcome::Tie => {
                explicit_ties += 1;
                for (x, y) in [(&rec.model_a, &rec.model_b), (&rec.model_b, &rec.model_a)] {
                    if let Some(st) = matrix.get_mut(x).and_then(|r| r.get_mut(y)) {
                        st.ties += 1;
                        st.total += 1;
                    }
                }
            }
            ArenaOutcome::PositionBiasTie => {
                position_bias_ties += 1;
                for (x, y) in [(&rec.model_a, &rec.model_b), (&rec.model_b, &rec.model_a)] {
                    if let Some(st) = matrix.get_mut(x).and_then(|r| r.get_mut(y)) {
                        st.position_bias_ties += 1;
                        st.total += 1;
                    }
                }
            }
        }
    }

    let mut pair_seed = DEFAULT_BOOTSTRAP_SEED;
    for row in matrix.values_mut() {
        for st in row.values_mut() {
            st.win_rate = if st.total > 0 {
                round4(
                    (st.wins as f64 + 0.5 * ((st.ties + st.position_bias_ties) as f64))
                        / (st.total as f64),
                )
            } else {
                0.0
            };
            pair_seed = pair_seed.wrapping_add(1);
            if let Some((lo, hi)) = bootstrap_pairwise_win_rate_ci(
                st.wins,
                st.losses,
                st.ties + st.position_bias_ties,
                DEFAULT_BOOTSTRAP_RESAMPLES,
                pair_seed,
            ) {
                st.win_rate_ci_low = Some(lo);
                st.win_rate_ci_high = Some(hi);
            }
            st.p_value = binomial_two_sided_p_value(st.wins, st.losses);
        }
    }

    let elos = compute_bradley_terry_elo(&unique_models, &valid_matches)?;
    let elo_cis = bootstrap_bradley_terry_elo_ci(
        &unique_models,
        &valid_matches,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        DEFAULT_BOOTSTRAP_SEED,
    )?;

    let mut ratings: Vec<ArenaModelRating> = unique_models
        .iter()
        .map(|m| {
            let mut wins = 0usize;
            let mut losses = 0usize;
            let mut ties = 0usize;
            let mut bias_ties = 0usize;
            let mut total = 0usize;
            if let Some(row) = matrix.get(m) {
                for st in row.values() {
                    wins += st.wins;
                    losses += st.losses;
                    ties += st.ties;
                    bias_ties += st.position_bias_ties;
                    total += st.total;
                }
            }
            let win_rate = if total > 0 {
                round4((wins as f64 + 0.5 * ((ties + bias_ties) as f64)) / (total as f64))
            } else {
                0.0
            };
            let (elo_ci_low, elo_ci_high) = elo_cis
                .get(m)
                .map_or((None, None), |&(lo, hi)| (Some(lo), Some(hi)));
            ArenaModelRating {
                rank: 0,
                model: m.clone(),
                elo: elos.get(m).copied().unwrap_or(ARENA_ELO_ANCHOR),
                elo_ci_low,
                elo_ci_high,
                wins,
                losses,
                ties,
                position_bias_ties: bias_ties,
                total_matches: total,
                win_rate,
            }
        })
        .collect();

    ratings.sort_by(|a, b| {
        b.elo
            .total_cmp(&a.elo)
            .then_with(|| b.win_rate.total_cmp(&a.win_rate))
            .then_with(|| a.model.cmp(&b.model))
    });
    for (i, r) in ratings.iter_mut().enumerate() {
        r.rank = i + 1;
    }

    let total_matches = valid_matches.len();
    let position_bias_rate = if total_matches > 0 {
        round4((position_bias_ties as f64) / (total_matches as f64))
    } else {
        0.0
    };
    let bias_diagnostics = compute_arena_bias_diagnostics(&valid_matches);

    Ok(ArenaReport {
        suite_name: suite_name.into(),
        timestamp_utc: Timestamp::now().to_string(),
        vlm_judge: vlm_judge.into(),
        vlm_preset,
        swap_debiasing,
        models: unique_models,
        total_matches,
        decisive_matches,
        explicit_ties,
        position_bias_ties,
        position_bias_rate,
        bias_diagnostics,
        ratings,
        pairwise_matrix: matrix,
        matches: valid_matches,
        strips,
    })
}

enum LoadedCandidateMedia {
    Image(RgbImage),
    VideoFile {
        path: PathBuf,
        filmstrip: Option<RgbImage>,
    },
}

fn load_candidate_media(
    results_dir: &Path,
    model: &str,
    item: &EvalItem,
    supports_native_video: bool,
    video_cfg: &VideoEvalConfig,
) -> Result<Option<LoadedCandidateMedia>> {
    validate_target_label(model)?;
    validate_target_label(&item.id)?;
    let item_dir = results_dir.join(model).join(item.track.as_str());
    if item.track == EvalTrack::VideoGeneration {
        let mp4 = item_dir.join(format!("{}.mp4", item.id));
        if !is_valid_video_file(&mp4) {
            return Ok(None);
        }
        let strip_path = item_dir.join(format!("{}.filmstrip.png", item.id));
        let filmstrip = if strip_path.is_file() {
            decode_image_file_rgb(&strip_path)
                .ok()
                .and_then(|(w, h, data)| RgbImage::new(w as usize, h as usize, data).ok())
        } else if !supports_native_video {
            match extract_video_data(&mp4, video_cfg)? {
                VideoExtractionOutcome::Extracted(data) if !data.keyframes.is_empty() => {
                    Some(render_filmstrip(&data.keyframes, 192, 0, 4)?)
                }
                _ => None,
            }
        } else {
            None
        };
        if !supports_native_video && filmstrip.is_none() {
            return Ok(None);
        }
        Ok(Some(LoadedCandidateMedia::VideoFile {
            path: mp4,
            filmstrip,
        }))
    } else {
        let png = item_dir.join(format!("{}.png", item.id));
        if !png.is_file() {
            return Ok(None);
        }
        let (w, h, data) = decode_image_file_rgb(&png)?;
        Ok(Some(LoadedCandidateMedia::Image(RgbImage::new(
            w as usize, h as usize, data,
        )?)))
    }
}

/// Stage a video file into `anon_dir` under an anonymous filename (`req_{seq:04}_{slot_id}.{ext}`)
/// using a hard link (falling back to file copy) so neither `VlmRequest::videos` nor downstream
/// `request.json` paths ever reveal the originating `<results_dir>/<model>/...` path.
fn stage_anonymous_video(
    src: &Path,
    anon_dir: &Path,
    req_seq: usize,
    slot_id: &str,
) -> Result<PathBuf> {
    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("mp4");
    let dst = anon_dir.join(format!("req_{req_seq:04}_{slot_id}.{ext}"));
    if fs::hard_link(src, &dst).is_err() {
        fs::copy(src, &dst)?;
    }
    Ok(dst.canonicalize().unwrap_or(dst))
}

#[allow(clippy::too_many_arguments)]
fn build_pair_vlm_request(
    item: &EvalItem,
    references: &[RgbImage],
    first: &LoadedCandidateMedia,
    second: &LoadedCandidateMedia,
    supports_native_video: bool,
    anon_video_dir: &mut Option<tempfile::TempDir>,
    req_seq: usize,
    cfg: &ArenaConfig,
) -> Result<VlmRequest> {
    let is_video = item.track == EvalTrack::VideoGeneration;
    let prompt = build_pairwise_prompt_with_refs(item, cfg.preset, references.len(), is_video);

    let mut images = Vec::new();
    let mut videos = Vec::new();

    for (idx, ref_img) in references.iter().enumerate() {
        let id = if references.len() == 1 {
            "ref".to_owned()
        } else {
            format!("ref_{}", idx + 1)
        };
        images.push(VlmImage {
            id,
            image: resize_for_vlm(ref_img, cfg.max_side)?,
        });
    }

    if let (LoadedCandidateMedia::Image(img_a), LoadedCandidateMedia::Image(img_b)) =
        (first, second)
    {
        let (norm_a, norm_b) = normalize_pair_for_arena(img_a, img_b, cfg.max_side)?;
        images.push(VlmImage {
            id: "cand_1".to_owned(),
            image: norm_a,
        });
        images.push(VlmImage {
            id: "cand_2".to_owned(),
            image: norm_b,
        });
    } else {
        let mut push_candidate = |slot_id: &str,
                                  media: &LoadedCandidateMedia,
                                  images: &mut Vec<VlmImage>,
                                  videos: &mut Vec<PathBuf>|
         -> Result<()> {
            match media {
                LoadedCandidateMedia::Image(img) => {
                    images.push(VlmImage {
                        id: slot_id.to_owned(),
                        image: resize_for_vlm(img, cfg.max_side)?,
                    });
                }
                LoadedCandidateMedia::VideoFile { path, filmstrip } => {
                    if supports_native_video {
                        let dir = match anon_video_dir {
                            Some(d) => d,
                            None => anon_video_dir.insert(
                                tempfile::Builder::new()
                                    .prefix("cozy_eval_arena_vid_")
                                    .tempdir()?,
                            ),
                        };
                        let anon_path = stage_anonymous_video(path, dir.path(), req_seq, slot_id)?;
                        videos.push(anon_path);
                    } else if let Some(strip) = filmstrip {
                        images.push(VlmImage {
                            id: slot_id.to_owned(),
                            image: resize_for_vlm(strip, cfg.max_side.max(1536))?,
                        });
                    } else {
                        return Err(EvalError::Judge(format!(
                            "missing filmstrip fallback for video `{}`",
                            path.display()
                        )));
                    }
                }
            }
            Ok(())
        };

        push_candidate("cand_1", first, &mut images, &mut videos)?;
        push_candidate("cand_2", second, &mut images, &mut videos)?;
    }

    Ok(VlmRequest {
        prompt,
        images,
        videos,
        max_tokens: cfg.max_tokens,
        temperature: 0.0,
        seed: 0,
    })
}

/// Render a blind side-by-side comparison PNG `[REF (optional) | Candidate 1 | Candidate 2]`
/// without exposing model names on the image itself.
pub fn render_blind_comparison_strip(
    reference: Option<&RgbImage>,
    cand_1: &RgbImage,
    cand_2: &RgbImage,
    tile_size: usize,
    out_path: &Path,
) -> Result<()> {
    let tile = tile_size.max(64);
    let pad = 12usize;
    let mut tiles: Vec<&RgbImage> = Vec::with_capacity(3);
    if let Some(r) = reference {
        tiles.push(r);
    }
    tiles.push(cand_1);
    tiles.push(cand_2);

    let canvas_w = pad + tiles.len() * (tile + pad);
    let canvas_h = tile + 2 * pad;
    let mut canvas = vec![20u8; canvas_w * canvas_h * 3];

    for (idx, src) in tiles.iter().enumerate() {
        src.validate()?;
        let scale = (tile as f64) / (src.width.max(src.height) as f64);
        let nw = ((src.width as f64 * scale).round() as usize).clamp(1, tile);
        let nh = ((src.height as f64 * scale).round() as usize).clamp(1, tile);
        let resized = resize_lanczos3_rgb8(
            &src.data,
            src.width,
            src.height,
            nw,
            nh,
            RoundingMode::HalfAwayFromZero,
        )?;
        let ox = pad + idx * (tile + pad) + (tile - nw) / 2;
        let oy = pad + (tile - nh) / 2;
        for y in 0..nh {
            for x in 0..nw {
                let s = (y * nw + x) * 3;
                let d = ((oy + y) * canvas_w + (ox + x)) * 3;
                canvas[d] = resized[s];
                canvas[d + 1] = resized[s + 1];
                canvas[d + 2] = resized[s + 2];
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let rgb = RgbImage::new(canvas_w, canvas_h, canvas)?;
    write_image_rgb(out_path, &rgb.data, rgb.width as u32, rgb.height as u32)?;
    Ok(())
}

/// Run a blind A/B pairwise arena tournament across `models` and `items` using `backend`.
pub fn run_arena<B: VlmJudgeBackend>(
    backend: &B,
    models: &[String],
    items: &[&EvalItem],
    results_dir: &Path,
    datasets_dir: &Path,
    strips_dir: Option<&Path>,
    cfg: &ArenaConfig,
) -> Result<ArenaReport> {
    if models.len() < 2 {
        return Err(EvalError::Config(
            "arena requires at least 2 models to compare".into(),
        ));
    }
    let mut unique_models = Vec::with_capacity(models.len());
    for m in models {
        validate_target_label(m)?;
        if !unique_models.contains(m) {
            unique_models.push(m.clone());
        }
    }
    if unique_models.len() < 2 {
        return Err(EvalError::Config(
            "arena requires at least 2 distinct models".into(),
        ));
    }

    let supports_video = backend.supports_native_video();

    struct PendingPair {
        item_id: String,
        track: EvalTrack,
        model_a: String,
        model_b: String,
        strip_path: Option<String>,
        has_swap: bool,
    }

    let mut pending_pairs = Vec::new();
    let mut requests = Vec::new();
    let mut strips_written = Vec::new();
    // Keeps anonymized video hardlinks/copies alive across `backend.complete_batch(...)`.
    let mut anon_video_dir: Option<tempfile::TempDir> = None;

    for &item in items {
        validate_target_label(&item.id)?;
        let mut ref_imgs = Vec::new();
        for rel in item.all_reference_paths() {
            let p = Path::new(rel);
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else {
                datasets_dir.join(p)
            };
            if full.is_file() {
                let (rw, rh, rdata) = decode_image_file_rgb(&full)?;
                ref_imgs.push(RgbImage::new(rw as usize, rh as usize, rdata)?);
            }
        }

        let mut loaded: BTreeMap<&str, LoadedCandidateMedia> = BTreeMap::new();
        for m in &unique_models {
            if let Some(media) =
                load_candidate_media(results_dir, m, item, supports_video, &cfg.video_cfg)?
            {
                loaded.insert(m.as_str(), media);
            }
        }

        for i in 0..unique_models.len() {
            for j in (i + 1)..unique_models.len() {
                let ma = &unique_models[i];
                let mb = &unique_models[j];
                let (Some(med_a), Some(med_b)) = (loaded.get(ma.as_str()), loaded.get(mb.as_str()))
                else {
                    continue;
                };

                let strip_path = if cfg.render_strips
                    && let Some(sdir) = strips_dir
                    && let (
                        LoadedCandidateMedia::Image(img_a),
                        LoadedCandidateMedia::Image(img_b),
                    ) = (med_a, med_b)
                {
                    let filename = format!("blind_{}_{}_vs_{}.png", item.id, i + 1, j + 1);
                    let out_p = sdir.join(&filename);
                    render_blind_comparison_strip(
                        ref_imgs.first(),
                        img_a,
                        img_b,
                        cfg.strip_tile_size,
                        &out_p,
                    )?;
                    let path_str = out_p.to_string_lossy().into_owned();
                    strips_written.push(path_str.clone());
                    Some(path_str)
                } else {
                    None
                };

                let req_fwd_seq = requests.len();
                let req_fwd = build_pair_vlm_request(
                    item,
                    &ref_imgs,
                    med_a,
                    med_b,
                    supports_video,
                    &mut anon_video_dir,
                    req_fwd_seq,
                    cfg,
                )?;
                requests.push(req_fwd);

                if cfg.swap_debiasing {
                    let req_swap_seq = requests.len();
                    let req_swap = build_pair_vlm_request(
                        item,
                        &ref_imgs,
                        med_b,
                        med_a,
                        supports_video,
                        &mut anon_video_dir,
                        req_swap_seq,
                        cfg,
                    )?;
                    requests.push(req_swap);
                }

                pending_pairs.push(PendingPair {
                    item_id: item.id.clone(),
                    track: item.track,
                    model_a: ma.clone(),
                    model_b: mb.clone(),
                    strip_path,
                    has_swap: cfg.swap_debiasing,
                });
            }
        }
    }

    let chunk_size = cfg.batch_size.max(1);
    let mut raw_outputs = Vec::with_capacity(requests.len());
    for chunk in requests.chunks(chunk_size) {
        let texts = backend.complete_batch(chunk)?;
        if texts.len() != chunk.len() {
            return Err(EvalError::Judge(format!(
                "arena VLM backend `{}` returned {} responses for {} pairwise requests",
                backend.name(),
                texts.len(),
                chunk.len()
            )));
        }
        raw_outputs.extend(texts);
    }

    let mut matches = Vec::with_capacity(pending_pairs.len());
    let mut cursor = 0usize;
    for pair in pending_pairs {
        let fwd_raw = &raw_outputs[cursor];
        cursor += 1;
        let fwd = match parse_pairwise_verdict(fwd_raw) {
            Ok(v) => v,
            Err(err) => {
                eprintln!(
                    "warning: skipping arena pair `{}` ({} vs {}): forward parse failed: {err}",
                    pair.item_id, pair.model_a, pair.model_b
                );
                if pair.has_swap {
                    cursor += 1;
                }
                continue;
            }
        };
        if pair.has_swap {
            let swap_raw = &raw_outputs[cursor];
            cursor += 1;
            let swap = match parse_pairwise_verdict(swap_raw) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!(
                        "warning: skipping arena pair `{}` ({} vs {}): swapped parse failed: {err}",
                        pair.item_id, pair.model_a, pair.model_b
                    );
                    continue;
                }
            };
            let outcome = resolve_swapped_outcome(fwd.winner, swap.winner);
            matches.push(ArenaMatchRecord {
                item_id: pair.item_id,
                track: pair.track,
                model_a: pair.model_a,
                model_b: pair.model_b,
                forward_choice: fwd.winner,
                swapped_choice: Some(swap.winner),
                outcome,
                forward_rationale: fwd.rationale,
                swapped_rationale: swap.rationale,
                strip_path: pair.strip_path,
            });
        } else {
            let outcome = resolve_single_outcome(fwd.winner);
            matches.push(ArenaMatchRecord {
                item_id: pair.item_id,
                track: pair.track,
                model_a: pair.model_a,
                model_b: pair.model_b,
                forward_choice: fwd.winner,
                swapped_choice: None,
                outcome,
                forward_rationale: fwd.rationale,
                swapped_rationale: String::new(),
                strip_path: pair.strip_path,
            });
        }
    }

    build_arena_report(
        cfg.suite_name.clone(),
        backend.name(),
        cfg.preset,
        cfg.swap_debiasing,
        &unique_models,
        matches,
        strips_written,
    )
}

/// Persist an [`ArenaReport`] as formatted JSON.
pub fn save_arena_report(report: &ArenaReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let body = serde_json::to_string_pretty(report)? + "\n";
    fs::write(path, body)?;
    Ok(())
}

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned()
}

/// Render an [`ArenaReport`] as a clean Markdown leaderboard, win-rate matrix, and bias summary.
pub fn render_arena_markdown(report: &ArenaReport) -> String {
    let mut lines = vec![
        "# Cozy Blind Pairwise Arena Leaderboard".to_owned(),
        String::new(),
        format!(
            "- **Suite:** `{}` | **VLM Judge:** `{}` | **Rubric Preset:** `{}`",
            report.suite_name, report.vlm_judge, report.vlm_preset
        ),
        format!(
            "- **Position-Swap De-Biasing:** `{}` | **Total Matches:** `{}` | **Decisive:** `{}` | **Explicit Ties:** `{}` | **Position-Bias Ties:** `{}` (`{:.1}%`)",
            if report.swap_debiasing { "ON" } else { "OFF" },
            report.total_matches,
            report.decisive_matches,
            report.explicit_ties,
            report.position_bias_ties,
            report.position_bias_rate * 100.0
        ),
        format!(
            "- **Swap-Agreement & Bias Diagnostics:** agreement=`{:.1}%` (`{}/{}`) | pos1-bias=`{}` | pos2-bias=`{}` | one-sided-ties=`{}`",
            report.bias_diagnostics.swap_agreement_rate * 100.0,
            report.bias_diagnostics.swap_agreed_matches,
            report.bias_diagnostics.swap_evaluated_matches,
            report.bias_diagnostics.pos1_bias_count,
            report.bias_diagnostics.pos2_bias_count,
            report.bias_diagnostics.one_sided_tie_count,
        ),
        format!("- **Timestamp (UTC):** `{}`", report.timestamp_utc),
        String::new(),
        "## Bradley-Terry Elo Leaderboard (Anchored at 1000.0)".to_owned(),
        String::new(),
        "| Rank | Model | Elo (95% CI) | Win Rate | Wins | Losses | Ties | Pos-Bias Ties | Matches |".to_owned(),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|".to_owned(),
    ];

    for r in &report.ratings {
        let elo_cell = match (r.elo_ci_low, r.elo_ci_high) {
            (Some(lo), Some(hi)) => format!("**{:.2}** [{:.1}, {:.1}]", r.elo, lo, hi),
            _ => format!("**{:.2}**", r.elo),
        };
        lines.push(format!(
            "| {} | `{}` | {} | {:.1}% | {} | {} | {} | {} | {} |",
            r.rank,
            md_cell(&r.model),
            elo_cell,
            r.win_rate * 100.0,
            r.wins,
            r.losses,
            r.ties,
            r.position_bias_ties,
            r.total_matches,
        ));
    }

    lines.push(String::new());
    lines.push("## Pairwise Win-Rate Matrix (Row vs. Column)".to_owned());
    lines.push(String::new());

    let ordered_models: Vec<&str> = report.ratings.iter().map(|r| r.model.as_str()).collect();
    let mut header = "| Model |".to_owned();
    let mut sep = "|---|".to_owned();
    for m in &ordered_models {
        header.push_str(&format!(" `{}` |", md_cell(m)));
        sep.push_str("---:|");
    }
    lines.push(header);
    lines.push(sep);

    for &row_m in &ordered_models {
        let mut row_line = format!("| `{}` |", md_cell(row_m));
        for &col_m in &ordered_models {
            if row_m == col_m {
                row_line.push_str(" — |");
            } else if let Some(st) = report
                .pairwise_matrix
                .get(row_m)
                .and_then(|r| r.get(col_m))
                && st.total > 0
            {
                row_line.push_str(&format!(" {:.1}% ({}/{}) |", st.win_rate * 100.0, st.wins, st.total));
            } else {
                row_line.push_str(" n/a |");
            }
        }
        lines.push(row_line);
    }

    lines.push(String::new());
    lines.join("\n")
}
