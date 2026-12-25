//! Modular post-VAE spatiotemporal conditioning token pruner (`strassen::diffusion::pcrg`, `cr-577`).
//!
//! Pure, model-agnostic PCRG-style static background patch pruning over packed video conditioning
//! latents. Any video or image DiT crate (`minimax-h3`, future Wan / LTX / Flux-Kontext) can prune
//! unchanged background patches while preserving exact RoPE/position IDs via the returned
//! `keep_mask` with zero custom CUDA kernels and zero unmerging.
//!
//! # Key Invariant (Drift Prevention)
//!
//! Each spatial patch `p` at frame `t` is compared against the **last kept latent at `(p)`**
//! (NOT `t - 1`). Slow background drift accumulates relative to the last emitted token and is
//! automatically re-emitted as soon as the cumulative relative L2 delta exceeds
//! [`PcrgPruneConfig::l2_rel_threshold`].

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Minimum L2 norm denominator preventing division-by-zero on all-zero reference patches.
const REL_L2_NORM_EPS: f64 = 1e-6;

/// Configuration for [`prune_static_video_tokens`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcrgPruneConfig {
    /// Retain 100% of spatial patches on every frame `t` where `t % anchor_every_frames == 0`.
    /// Set to `0` to disable periodic full-frame anchors past frame `0`.
    pub anchor_every_frames: usize,
    /// Relative L2 delta threshold:
    /// `||x(t, p) - x(last_kept(p), p)||_2 / max(||x(last_kept(p), p)||_2, 1e-6)`.
    /// A patch is kept whenever its relative L2 delta strictly exceeds `l2_rel_threshold`.
    pub l2_rel_threshold: f32,
    /// Minimum fraction of total tokens in `[0.0, 1.0]` that MUST be retained.
    /// If thresholding keeps fewer than `ceil(total_tokens * min_keep_ratio)` tokens, the pruned
    /// patches with the largest relative L2 deltas are promoted (breaking ties deterministically
    /// by ascending token index `(frame * patches_per_frame + patch)`).
    pub min_keep_ratio: f32,
    /// Optional upper bound on retained token fraction in `[0.0, 1.0]` (defaults to `1.0` = no
    /// cap). When real video VAE latents have elevated static-background grain so more than
    /// `ceil(total_tokens * max_keep_ratio)` tokens exceed `l2_rel_threshold`, non-forced tokens
    /// are pruned from lowest relative L2 delta upward while keeping 100% of forced anchor/first/
    /// last/protected tokens and the highest-motion foreground patches.
    #[serde(default = "default_one")]
    pub max_keep_ratio: f32,
    /// Always keep 100% of frame `0` (defaults to `true`). When `false`, frame `0` still
    /// establishes the initial temporal reference baseline for frames `1..num_frames` unless a
    /// later frame is kept, but frame `0` patches themselves may be pruned (unless protected or
    /// preserved via `preserve_last_frame` on a 1-frame clip).
    #[serde(default = "default_true")]
    pub preserve_first_frame: bool,
    /// Always keep 100% of the final frame `num_frames - 1` (defaults to `false`).
    #[serde(default)]
    pub preserve_last_frame: bool,
}

const fn default_true() -> bool {
    true
}

const fn default_one() -> f32 {
    1.0
}

impl Default for PcrgPruneConfig {
    fn default() -> Self {
        Self {
            anchor_every_frames: 8,
            l2_rel_threshold: 0.08,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            preserve_first_frame: true,
            preserve_last_frame: false,
        }
    }
}

/// Output of [`prune_static_video_tokens`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcrgPruneResult {
    /// Row-major mask of length `num_frames * patches_per_frame` (`true` = keep token).
    pub keep_mask: Vec<bool>,
    /// Total input conditioning tokens (`num_frames * patches_per_frame`).
    pub total_tokens: usize,
    /// Number of retained tokens (`keep_mask.iter().filter(|&&k| k).count()`).
    pub kept_tokens: usize,
    /// Number of pruned tokens (`total_tokens - kept_tokens`).
    pub pruned_tokens: usize,
    /// Fraction of tokens kept (`kept_tokens / total_tokens`, or `1.0` when `total_tokens == 0`).
    pub kept_ratio: f32,
}

impl PcrgPruneResult {
    /// Collect retained token indices in strictly ascending row-major order.
    pub fn kept_indices(&self) -> Vec<usize> {
        self.keep_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &keep)| keep.then_some(idx))
            .collect()
    }
}

/// Compute relative L2 distance between `cur` and `reference` in `f64`.
///
/// Any non-finite element returns `f64::INFINITY` so corrupted or extreme tokens are never
/// silently pruned.
#[inline]
fn relative_l2_delta(cur: &[f32], reference: &[f32]) -> f64 {
    debug_assert_eq!(cur.len(), reference.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&c, &r) in cur.iter().zip(reference.iter()) {
        if !c.is_finite() || !r.is_finite() {
            return f64::INFINITY;
        }
        let d = f64::from(c) - f64::from(r);
        let rv = f64::from(r);
        diff_sq += d * d;
        ref_sq += rv * rv;
    }
    if diff_sq == 0.0 {
        return 0.0;
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(REL_L2_NORM_EPS)
}

/// Prune temporally redundant conditioning video latent patches using PCRG-style spatial
/// change detection against each spatial location's **last kept** latent.
///
/// # Layout
/// - `latents_f32`: contiguous `[num_frames, patches_per_frame, patch_dim]` row-major `f32`
///   patch vectors.
/// - `protected_patches`: optional `[num_frames * patches_per_frame]` boolean mask marking
///   foreground or region-of-interest patches that must NEVER be pruned.
///
/// # Invariants
/// 1. Frame `0` is always kept (establishing the temporal reference for every spatial patch `p`).
/// 2. Every periodic anchor frame `t` where `cfg.anchor_every_frames > 0 && t % cfg.anchor_every_frames == 0`
///    is 100% kept.
/// 3. The final frame `num_frames - 1` is 100% kept when `cfg.preserve_last_frame` is `true`.
/// 4. Every patch where `protected_patches[t * patches_per_frame + p] == true` is kept.
/// 5. Every non-forced patch `(t, p)` is compared against `last_kept_frame[p]` (NOT `t - 1`),
///    updating `last_kept_frame[p] = t` whenever `(t, p)` is retained so slow drift cannot
///    accumulate unpruned.
/// 6. If the resulting kept count falls below `ceil(total_tokens * cfg.min_keep_ratio)`, the
///    pruned patches with the highest relative L2 deltas are promoted with deterministic
///    ascending-index tie-breaking.
pub fn prune_static_video_tokens(
    latents_f32: &[f32],
    num_frames: usize,
    patches_per_frame: usize,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Result<PcrgPruneResult> {
    if !cfg.l2_rel_threshold.is_finite() || cfg.l2_rel_threshold < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.l2_rel_threshold must be finite and >= 0.0, got {}",
            cfg.l2_rel_threshold
        )));
    }
    if !cfg.min_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.min_keep_ratio) {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.min_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.min_keep_ratio
        )));
    }
    if !cfg.max_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.max_keep_ratio) {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.max_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.max_keep_ratio
        )));
    }
    if cfg.max_keep_ratio < cfg.min_keep_ratio {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.max_keep_ratio ({}) must be >= min_keep_ratio ({})",
            cfg.max_keep_ratio, cfg.min_keep_ratio
        )));
    }

    if patch_dim == 0 {
        return Err(Error::Config(
            "patch_dim must be >= 1 for prune_static_video_tokens".into(),
        ));
    }
    let total_tokens = num_frames
        .checked_mul(patches_per_frame)
        .ok_or_else(|| Error::Config("num_frames * patches_per_frame overflows usize".into()))?;
    let expected_floats = total_tokens
        .checked_mul(patch_dim)
        .ok_or_else(|| Error::Config("total_tokens * patch_dim overflows usize".into()))?;
    if latents_f32.len() != expected_floats {
        return Err(Error::Config(format!(
            "latents_f32 length {} != expected num_frames({num_frames}) * patches_per_frame({patches_per_frame}) * patch_dim({patch_dim}) = {expected_floats}",
            latents_f32.len()
        )));
    }
    if let Some(prot) = protected_patches
        && prot.len() != total_tokens
    {
        return Err(Error::Config(format!(
            "protected_patches length {} != total_tokens ({total_tokens})",
            prot.len()
        )));
    }

    if total_tokens == 0 {
        return Ok(PcrgPruneResult {
            keep_mask: Vec::new(),
            total_tokens: 0,
            kept_tokens: 0,
            pruned_tokens: 0,
            kept_ratio: 1.0,
        });
    }

    let threshold = f64::from(cfg.l2_rel_threshold);
    let mut keep_mask = vec![false; total_tokens];
    let mut kept_tokens = 0usize;
    // Frame 0 always serves as the initial temporal reference baseline for every spatial patch `p`;
    // whenever a patch `(t, p)` is retained, `last_ref` advances to `t` so slow drift accumulates
    // against the last emitted token rather than `t - 1`.
    let mut last_kept_frame: Vec<usize> = vec![0; patches_per_frame];
    let mut pruned_candidates: Vec<(usize, f64)> = Vec::new();
    let mut optional_kept: Vec<(usize, f64)> = Vec::new();

    for t in 0..num_frames {
        let is_first = t == 0;
        let is_anchor = cfg.anchor_every_frames > 0 && t > 0 && t % cfg.anchor_every_frames == 0;
        let is_last = cfg.preserve_last_frame && t + 1 == num_frames;
        let frame_base = t * patches_per_frame;

        for (p, last_ref) in last_kept_frame.iter_mut().enumerate() {
            let idx = frame_base + p;
            let is_protected = protected_patches.is_some_and(|m| m[idx]);
            let force_keep =
                (is_first && cfg.preserve_first_frame) || is_anchor || is_last || is_protected;

            let keep = if force_keep {
                true
            } else if is_first {
                // `preserve_first_frame == false`: frame 0 establishes the baseline reference for
                // subsequent frames while remaining eligible for pruning (delta = 0.0).
                pruned_candidates.push((idx, 0.0));
                false
            } else {
                let ref_t = *last_ref;
                let cur_off = idx * patch_dim;
                let ref_off = (ref_t * patches_per_frame + p) * patch_dim;
                let delta = relative_l2_delta(
                    &latents_f32[cur_off..cur_off + patch_dim],
                    &latents_f32[ref_off..ref_off + patch_dim],
                );
                if delta > threshold {
                    optional_kept.push((idx, delta));
                    true
                } else {
                    pruned_candidates.push((idx, delta));
                    false
                }
            };

            if keep {
                keep_mask[idx] = true;
                kept_tokens += 1;
                *last_ref = t;
            }
        }
    }

    let ratio_to_count = |ratio: f32| -> usize {
        if ratio <= 0.0 {
            0
        } else if ratio >= 1.0 {
            total_tokens
        } else {
            let raw = (total_tokens as f64) * f64::from(ratio);
            let nearest = raw.round();
            let snapped =
                if raw > nearest && (raw - nearest) <= f64::from(f32::EPSILON) * nearest.max(1.0) {
                    nearest
                } else {
                    raw
                };
            snapped.ceil().clamp(0.0, total_tokens as f64) as usize
        }
    };
    let min_keep = ratio_to_count(cfg.min_keep_ratio);
    let max_keep = ratio_to_count(cfg.max_keep_ratio).max(min_keep);

    if kept_tokens > max_keep && !optional_kept.is_empty() {
        // Drop the lowest-motion optional tokens first (deterministic descending token-index
        // tie-break so earlier frames/patches survive), never dropping forced anchor/protected tokens.
        optional_kept.sort_by(|&(idx_a, delta_a), &(idx_b, delta_b)| {
            delta_a.total_cmp(&delta_b).then_with(|| idx_b.cmp(&idx_a))
        });
        let drop_count = (kept_tokens - max_keep).min(optional_kept.len());
        for &(idx, _) in &optional_kept[..drop_count] {
            keep_mask[idx] = false;
            kept_tokens -= 1;
        }
    }

    if kept_tokens < min_keep && !pruned_candidates.is_empty() {
        // Highest relative L2 delta first; deterministic ascending token-index tie-break.
        pruned_candidates.sort_by(|&(idx_a, delta_a), &(idx_b, delta_b)| {
            delta_b.total_cmp(&delta_a).then_with(|| idx_a.cmp(&idx_b))
        });
        let need = (min_keep - kept_tokens).min(pruned_candidates.len());
        for &(idx, _) in &pruned_candidates[..need] {
            keep_mask[idx] = true;
            kept_tokens += 1;
        }
    }

    let pruned_tokens = total_tokens - kept_tokens;
    let kept_ratio = (kept_tokens as f64 / total_tokens as f64) as f32;

    Ok(PcrgPruneResult {
        keep_mask,
        total_tokens,
        kept_tokens,
        pruned_tokens,
        kept_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_latents(
        num_frames: usize,
        patches_per_frame: usize,
        patch_dim: usize,
        mut f: impl FnMut(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(num_frames * patches_per_frame * patch_dim);
        for t in 0..num_frames {
            for p in 0..patches_per_frame {
                for d in 0..patch_dim {
                    out.push(f(t, p, d));
                }
            }
        }
        out
    }

    #[test]
    fn drift_accumulation_is_prevented_by_comparing_against_last_kept_patch() {
        // Each frame drifts by +0.03 relative to 1.0 (below threshold 0.10 per single frame step!).
        // Comparing against `t - 1` would wrongly prune EVERY frame 1..=9.
        // Comparing against `last_kept_frame[p]` must trigger keeps at t = 4 (+0.12 > 0.10) and
        // t = 8 (+0.12 / 1.12 = 0.107 > 0.10)!
        let num_frames = 10;
        let patches = 2;
        let dim = 4;
        let latents = make_latents(num_frames, patches, dim, |t, _p, d| {
            if d == 0 {
                1.0 + 0.03 * (t as f32)
            } else {
                0.0
            }
        });
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.10,
            min_keep_ratio: 0.0,
            ..Default::default()
        };

        let res = prune_static_video_tokens(&latents, num_frames, patches, dim, None, &cfg)
            .expect("drift test must succeed");

        let kept_frames: Vec<usize> = (0..num_frames)
            .filter(|&t| res.keep_mask[t * patches])
            .collect();
        assert_eq!(
            kept_frames,
            vec![0, 4, 8],
            "must compare against last kept latent at (p), not t - 1"
        );
        assert_eq!(res.kept_tokens, 6);
        assert_eq!(res.pruned_tokens, 14);
    }

    #[test]
    fn all_static_vs_all_moving_videos() {
        let num_frames = 6;
        let patches = 4;
        let dim = 8;

        // Completely static video: only frame 0 is kept when anchors & min_keep are disabled.
        let static_latents = make_latents(num_frames, patches, dim, |_t, p, d| {
            ((p * dim + d) as f32) * 0.1 + 1.0
        });
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.05,
            min_keep_ratio: 0.0,
            ..Default::default()
        };
        let static_res =
            prune_static_video_tokens(&static_latents, num_frames, patches, dim, None, &cfg)
                .unwrap();
        assert_eq!(static_res.total_tokens, 24);
        assert_eq!(static_res.kept_tokens, patches);
        assert_eq!(static_res.pruned_tokens, 20);
        assert_eq!(static_res.kept_indices(), vec![0, 1, 2, 3]);

        // Rapidly moving video: every frame doubles -> 100% kept.
        let moving_latents = make_latents(num_frames, patches, dim, |t, _p, _d| (t + 1) as f32);
        let moving_res =
            prune_static_video_tokens(&moving_latents, num_frames, patches, dim, None, &cfg)
                .unwrap();
        assert_eq!(moving_res.kept_tokens, moving_res.total_tokens);
        assert_eq!(moving_res.pruned_tokens, 0);
        assert!((moving_res.kept_ratio - 1.0).abs() < 1e-6);
    }

    #[test]
    fn anchor_frames_last_frame_and_protected_foreground_mask() {
        let num_frames = 9;
        let patches = 3;
        let dim = 2;
        // Completely static scene so only anchors, last frame, and protected patches are kept.
        let latents = vec![1.0_f32; num_frames * patches * dim];
        let mut protected = vec![false; num_frames * patches];
        // Mark foreground patch p=1 on frames t=2 and t=6.
        protected[2 * patches + 1] = true;
        protected[6 * patches + 1] = true;

        let cfg = PcrgPruneConfig {
            anchor_every_frames: 4, // keeps frames 0, 4, 8
            l2_rel_threshold: 0.1,
            min_keep_ratio: 0.0,
            preserve_last_frame: true, // frame 8 already anchor; let's also test non-anchor last frame below
            ..Default::default()
        };
        let res = prune_static_video_tokens(
            &latents,
            num_frames,
            patches,
            dim,
            Some(&protected),
            &cfg,
        )
        .unwrap();

        // Expected: frames 0, 4, 8 (3*3=9) + protected (2,1) and (6,1) = 11 tokens.
        assert_eq!(res.kept_tokens, 11);
        for t in [0, 4, 8] {
            for p in 0..patches {
                assert!(res.keep_mask[t * patches + p]);
            }
        }
        assert!(res.keep_mask[2 * patches + 1]);
        assert!(res.keep_mask[6 * patches + 1]);
        assert!(!res.keep_mask[2 * patches]);
        assert!(!res.keep_mask[5 * patches + 2]);

        // Verify preserve_last_frame on a non-multiple frame count (num_frames = 7, anchor = 4 -> 0, 4, 6).
        let latents7 = vec![1.0_f32; 7 * patches * dim];
        let res7 = prune_static_video_tokens(&latents7, 7, patches, dim, None, &cfg).unwrap();
        assert_eq!(res7.kept_tokens, 3 * patches);
        for p in 0..patches {
            assert!(res7.keep_mask[6 * patches + p]);
        }
    }

    #[test]
    fn min_keep_ratio_promotes_highest_delta_with_deterministic_tie_break() {
        let num_frames = 4;
        let patches = 2;
        let dim = 1;
        // Frame 0: [10.0, 10.0] (kept -> 2/8 = 0.25)
        // Frame 1: [10.1, 10.4] -> deltas: 0.01, 0.04
        // Frame 2: [10.4, 10.2] -> deltas: 0.04, 0.02 (tie on 0.04 with (1,1)!)
        // Frame 3: [10.3, 10.0] -> deltas: 0.03, 0.00
        let latents = vec![
            10.0, 10.0, // t=0 (idx 0, 1)
            10.1, 10.4, // t=1 (idx 2, 3)
            10.4, 10.2, // t=2 (idx 4, 5)
            10.3, 10.0, // t=3 (idx 6, 7)
        ];
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.50, // threshold prunes everything after t=0
            min_keep_ratio: 0.50,   // requires ceil(8 * 0.5) = 4 kept -> promote top 2!
            ..Default::default()
        };
        let res = prune_static_video_tokens(&latents, num_frames, patches, dim, None, &cfg).unwrap();
        // Top 2 deltas are idx 3 (0.04) and idx 4 (0.04).
        assert_eq!(res.kept_indices(), vec![0, 1, 3, 4]);

        // Now ask for only 1 promotion (min_keep_ratio = 3/8 = 0.375):
        // Tie between idx 3 (delta 0.04) and idx 4 (delta 0.04) MUST deterministically pick idx 3!
        let cfg_tie = PcrgPruneConfig {
            min_keep_ratio: 0.375,
            ..cfg
        };
        let res_tie =
            prune_static_video_tokens(&latents, num_frames, patches, dim, None, &cfg_tie).unwrap();
        assert_eq!(res_tie.kept_indices(), vec![0, 1, 3]);
    }

    #[test]
    fn degenerate_inputs_and_validation() {
        let cfg = PcrgPruneConfig::default();

        // 0 frames
        let r0 = prune_static_video_tokens(&[], 0, 4, 8, None, &cfg).unwrap();
        assert_eq!(r0.total_tokens, 0);
        assert_eq!(r0.kept_tokens, 0);
        assert_eq!(r0.pruned_tokens, 0);
        assert!((r0.kept_ratio - 1.0).abs() < 1e-6);

        // 0 patches
        let rp0 = prune_static_video_tokens(&[], 5, 0, 8, None, &cfg).unwrap();
        assert_eq!(rp0.total_tokens, 0);
        assert!(rp0.keep_mask.is_empty());

        // 1 frame -> 100% kept
        let r1 = prune_static_video_tokens(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, None, &cfg).unwrap();
        assert_eq!(r1.kept_tokens, 2);
        assert_eq!(r1.keep_mask, vec![true, true]);

        // Zero reference followed by non-zero signal must be kept (never divide by zero / NaN).
        let zero_to_sig = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0];
        let rz = prune_static_video_tokens(
            &zero_to_sig,
            2,
            2,
            2,
            None,
            &PcrgPruneConfig {
                anchor_every_frames: 0,
                l2_rel_threshold: 0.1,
                min_keep_ratio: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rz.keep_mask, vec![true, true, false, true]);

        // Non-finite latent values are kept safely rather than silently pruned.
        let nan_latents = vec![1.0, 1.0, f32::NAN, 1.0];
        let rnan = prune_static_video_tokens(
            &nan_latents,
            2,
            1,
            2,
            None,
            &PcrgPruneConfig {
                anchor_every_frames: 0,
                l2_rel_threshold: 100.0,
                min_keep_ratio: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rnan.keep_mask, vec![true, true]);

        // Invalid lengths, patch_dim == 0, & invalid config fail loudly.
        assert!(prune_static_video_tokens(&[], 1, 2, 0, None, &cfg).is_err());
        assert!(prune_static_video_tokens(&[], 0, 0, 0, None, &cfg).is_err());
        assert!(prune_static_video_tokens(&[0.0; 3], 1, 2, 2, None, &cfg).is_err());
        assert!(prune_static_video_tokens(&[0.0; 4], 1, 2, 2, Some(&[true]), &cfg).is_err());
        assert!(
            prune_static_video_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &PcrgPruneConfig {
                    l2_rel_threshold: -0.1,
                    ..cfg.clone()
                }
            )
            .is_err()
        );
        assert!(
            prune_static_video_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &PcrgPruneConfig {
                    min_keep_ratio: 1.5,
                    ..cfg
                }
            )
            .is_err()
        );
    }

    #[test]
    fn min_keep_ratio_avoids_f32_to_f64_ceil_overshoot_and_preserve_first_frame_false_prunes_frame0() {
        // 1. `100 * 0.3_f32` must yield exact `30` (NOT `31` from f32->f64 promotion overshoot).
        let latents = make_latents(10, 10, 2, |_t, _p, d| if d == 0 { 1.0 } else { 0.0 });
        let cfg_exact = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.5,
            min_keep_ratio: 0.3_f32,
            ..Default::default()
        };
        let res_exact = prune_static_video_tokens(&latents, 10, 10, 2, None, &cfg_exact).unwrap();
        assert_eq!(res_exact.total_tokens, 100);
        assert_eq!(res_exact.kept_tokens, 30);

        // 2. `preserve_first_frame = false` allows frame 0 patches to be pruned while still using
        //    frame 0 as the temporal reference baseline for change detection on frames >= 1.
        let mut latents_f0 = make_latents(4, 2, 2, |_t, _p, d| if d == 0 { 1.0 } else { 0.0 });
        // Mutate patch 1 on frame 2 -> only (t=2, p=1) exceeds threshold.
        let off = (2 * 2 + 1) * 2;
        latents_f0[off] = 2.0;
        let cfg_no_first = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.1,
            min_keep_ratio: 0.0,
            preserve_first_frame: false,
            ..Default::default()
        };
        let res_no_first =
            prune_static_video_tokens(&latents_f0, 4, 2, 2, None, &cfg_no_first).unwrap();
        assert_eq!(res_no_first.kept_indices(), vec![2 * 2 + 1, 3 * 2 + 1]);
        assert!(!res_no_first.keep_mask[0]);
        assert!(!res_no_first.keep_mask[1]);
    }

    #[test]
    fn max_keep_ratio_caps_noisy_latents_to_top_motion_while_preserving_anchors() {
        // 4 frames x 2 patches = 8 tokens; all non-first patches exceed threshold=0.05
        // (simulating noisy video VAE background grain), but patch 1 moves much more than patch 0.
        let latents = vec![
            1.0, 1.0, // t=0 (anchor: idx 0, 1)
            1.1, 2.5, // t=1 (deltas: 0.1, 1.5 -> idx 2, 3)
            1.2, 5.0, // t=2 (deltas: ~0.09, 1.0 -> idx 4, 5)
            1.3, 9.0, // t=3 (deltas: ~0.08, 0.8 -> idx 6, 7)
        ];
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.05,
            min_keep_ratio: 0.25,
            max_keep_ratio: 0.50, // cap at 4/8 tokens: frame 0 (2) + top 2 moving (idx 3, 5)
            preserve_first_frame: true,
            preserve_last_frame: false,
        };
        let res = prune_static_video_tokens(&latents, 4, 2, 1, None, &cfg).unwrap();
        assert_eq!(res.kept_tokens, 4);
        assert_eq!(res.kept_indices(), vec![0, 1, 3, 5]);
    }
}
