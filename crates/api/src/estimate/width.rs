//! Automatic multi-GPU Ulysses width selection, dedicated-TE pool policy, and contiguous
//! physical GPU range selection shared between Calcifer quoting and Engine scheduling.
use std::cmp::Ordering;

use crate::machine::{self as v1, JobSize};

use super::{Scaling, later, sooner};

/// Default TE reclaim + next-request reload penalty (ms) charged when a multi-GPU gang preempts
/// a dedicated multi-TE GPU (e.g. 34 GiB Qwen3-VL on GPU `N-1`).
pub const DEFAULT_TE_RECLAIM_PENALTY_MS: f64 = 20_000.0;

/// Inputs for deterministic, 100% automatic multi-GPU Ulysses width selection shared verbatim
/// between Calcifer quoting (`api::estimate::quote`) and Engine scheduling (`engine::estimate`).
#[derive(Clone, Debug)]
pub struct AutoWidthInput<'a> {
    /// Truthful supported degrees from `Hello::parallel_capabilities` (e.g. `[1]` or `[1,2,4,7,8]`).
    pub supported_degrees: &'a [u32],
    /// Estimated total packed sequence tokens for this request.
    pub workload_tokens: usize,
    /// Estimated 1-GPU compute time (ms) from measured history or benchmarks.
    pub one_gpu_ms: Option<f64>,
    /// Optional measured scaling override; when `None`, uses `Scaling::for_interconnect`.
    pub scaling: Option<Scaling>,
    /// Probed once at startup via NVML.
    pub interconnect: v1::InterconnectClass,
    /// Total in-service GPUs on this node (`N`).
    pub total_gpus: usize,
    /// Dedicated multi-TE GPUs advertised in `Hello::dedicated_te_gpus` (e.g. `[3]` on 4x, `[7]` on 8x).
    pub dedicated_te_gpus: &'a [i32],
    /// Number of ready/queued GPU jobs (including this job) competing for GPUs right now.
    pub ready_queue_depth: usize,
    /// Estimated TE reclaim + future reload penalty if a dedicated TE GPU is preempted (ms).
    pub te_reclaim_penalty_ms: f64,
    /// Free-time schedule of all GPUs (ms from now; `None` = held by untimed work).
    pub gpu_free_ms: &'a [Option<f64>],
    /// Soonest this job can start (ms from now).
    pub ready_ms: Option<f64>,
    /// Optional model-declared minimum token floor on NVLink (`0` uses global interconnect default).
    pub min_tokens_nvlink: usize,
    /// Optional model-declared minimum token floor on PCIe (`0` uses global interconnect default).
    pub min_tokens_pcie: usize,
}

/// Minimum packed sequence tokens required before Ulysses width `w` is worthwhile on `interconnect`.
pub fn min_tokens_for_width(
    interconnect: v1::InterconnectClass,
    width: u32,
    min_tokens_nvlink: usize,
    min_tokens_pcie: usize,
) -> usize {
    if width <= 1 {
        return 0;
    }
    let base = match interconnect {
        v1::InterconnectClass::NvSwitchFull => match width {
            2 => 10_000,
            3 | 4 => 24_000,
            _ => 40_000,
        },
        v1::InterconnectClass::NvLinkIslands { island_size } => match width {
            2 => 10_000,
            w if w <= island_size => 24_000,
            3 | 4 => 40_000,
            _ => 72_000,
        },
        v1::InterconnectClass::PcieFast => match width {
            2 => 24_000,
            3 | 4 => 48_000,
            _ => 80_000,
        },
        v1::InterconnectClass::PcieSlow => match width {
            2 => 40_000,
            _ => usize::MAX,
        },
    };
    let model_floor = match interconnect {
        v1::InterconnectClass::NvSwitchFull | v1::InterconnectClass::NvLinkIslands { .. } => {
            min_tokens_nvlink
        }
        v1::InterconnectClass::PcieFast | v1::InterconnectClass::PcieSlow => min_tokens_pcie,
    };
    base.max(model_floor)
}

/// Maximum automatic Ulysses width allowed on `interconnect` for a node with `total_gpus`.
pub fn max_auto_width_for_interconnect(
    interconnect: v1::InterconnectClass,
    total_gpus: usize,
) -> u32 {
    let cap = match interconnect {
        v1::InterconnectClass::NvSwitchFull | v1::InterconnectClass::NvLinkIslands { .. } => {
            total_gpus
        }
        v1::InterconnectClass::PcieFast => total_gpus.min(4),
        v1::InterconnectClass::PcieSlow => total_gpus.min(2),
    };
    cap.max(1) as u32
}

/// Estimate total packed attention sequence tokens from canonical function name and [`JobSize`].
pub fn estimate_workload_tokens(function: &str, size: &JobSize) -> usize {
    if let Some(explicit) = size.get("tokens")
        && explicit >= 100.0
    {
        return explicit.round() as usize;
    }
    let mp = size.get("megapixels").or_else(|| {
        let w = size.get("width")?;
        let h = size.get("height")?;
        (w > 0.0 && h > 0.0).then_some((w * h) / 1_000_000.0)
    });
    let lower = function.to_ascii_lowercase();
    if lower.contains("minimax-h3-image") {
        // 32x32 pixel patches -> 1024 tokens / MP; add ~256 text tokens + reference image tokens.
        let target_toks = (mp.unwrap_or(1.0).max(0.25) * 1024.0).round() as usize;
        let refs = size.refs.unwrap_or(0) as usize;
        let per_ref_toks = target_toks.clamp(1024, 4096);
        return target_toks + 256 + refs.saturating_mul(per_ref_toks);
    }
    let video_frames = |default_frames: f64| -> f64 {
        size.get("frames")
            .or_else(|| {
                size.get("seconds")
                    .or_else(|| size.get("duration_s"))
                    .or_else(|| size.get("duration"))
                    .map(|s| (s * 24.0).round() + 1.0)
            })
            .unwrap_or(default_frames)
            .max(1.0)
    };
    if lower.contains("minimax-h3") {
        // 768p default ~0.98 MP, 4x temporal compression + ~25 tok/s audio + text.
        let mp_eff = mp.unwrap_or(0.98).max(0.25);
        let frames = video_frames(121.0);
        let t_lat = ((frames - 1.0).max(0.0) / 4.0).floor() + 1.0;
        let video_toks = (mp_eff * 1024.0 * t_lat).round() as usize;
        let audio_toks = ((frames / 24.0) * 25.0).round() as usize;
        let refs = size.refs.unwrap_or(0) as usize;
        return video_toks + audio_toks + 256 + refs.saturating_mul(1024);
    }
    if lower.contains("ltx-2.5") || lower.contains("ltx25") {
        // 32x32 spatial stride, 8x temporal stride + audio tokens.
        let mp_eff = mp.unwrap_or(1.0).max(0.25);
        let frames = video_frames(121.0);
        let t_lat = ((frames - 1.0).max(0.0) / 8.0).floor() + 1.0;
        let video_toks = (mp_eff * 1024.0 * t_lat).round() as usize;
        let audio_toks = ((frames / 24.0) * 25.0).round() as usize;
        return video_toks + audio_toks;
    }
    if lower.contains("kandinsky-6") {
        // 16x16 spatial patch*VAE stride, 4x temporal stride.
        let mp_eff = mp.unwrap_or(0.5).max(0.25);
        let frames = video_frames(121.0);
        let t_lat = ((frames - 1.0).max(0.0) / 4.0).floor() + 1.0;
        return (mp_eff * 4096.0 * t_lat).round() as usize;
    }
    let mp_eff = mp.unwrap_or(1.0).max(0.25);
    let frames = size.get("frames").unwrap_or(1.0).max(1.0);
    let t_lat = ((frames - 1.0).max(0.0) / 4.0).floor() + 1.0;
    (mp_eff * 1024.0 * t_lat).round() as usize
}

/// Single source of truth for valid Ulysses parallelism degrees on a machine with `max_gpus`
/// in-service GPUs (Owner decision 2026-12-18, `cl-1435`):
/// drops `0`, drops unsupported degree `3` (56/32/28 attention heads do not divide by 3) even
/// against an older runtime binary that still advertises it, clamps to `1..=max_gpus`, and
/// returns sorted, deduplicated degrees.
pub fn sanitize_ulysses_degrees(degrees: &[u32], max_gpus: u32) -> Vec<u32> {
    let mut sanitized: Vec<u32> = degrees
        .iter()
        .copied()
        .filter(|&d| d >= 1 && d <= max_gpus && d != 3)
        .collect();
    sanitized.sort_unstable();
    sanitized.dedup();
    sanitized
}

/// Resolved dedicated-TE GPU protection policy for a single job on a machine (Owner decision
/// 2026-12-18, `cl-1435`).
///
/// Resolved ONCE per job and consumed by every downstream path (candidate filtering, timed
/// scoring, untimed fallback, and [`super::pack_auto_on_devices`] range placement) so TE rules never
/// diverge across code paths.
///
/// When `compute_pool = total_gpus - dedicated_te_gpus.len()` is NOT a supported Ulysses degree
/// for this job (e.g. a 4-GPU node with `dedicated_te_gpus = [3]`, where `compute_pool = 3` is
/// unsupported), the policy disables TE reservation (`effective_te_gpus = &[]`,
/// `effective_penalty_ms = 0.0`, `compute_pool_cap = None`) so heavy video jobs use all 4 GPUs
/// (`width = 4`) instead of collapsing to `width = 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TePoolPolicy<'a> {
    /// Dedicated TE GPU ordinals actively protected for this job (`&[]` when TE protection is
    /// disabled because `compute_pool` is not a supported Ulysses degree).
    pub effective_te_gpus: &'a [i32],
    /// Reclaim/reload penalty (ms) applied if a lane touches `effective_te_gpus` (`0.0` when
    /// disabled).
    pub effective_penalty_ms: f64,
    /// Non-TE compute-pool width cap when `compute_pool` is itself a supported Ulysses degree
    /// (e.g. `Some(7)` on an 8-GPU node with `dedicated_te_gpus = [7]`); `None` otherwise.
    pub compute_pool_cap: Option<u32>,
}

impl<'a> TePoolPolicy<'a> {
    /// Resolve the dedicated-TE policy once for a job given `total_gpus`, interconnect width
    /// ceiling `max_cap`, supported Ulysses degrees, advertised `dedicated_te_gpus`, and
    /// configured `te_reclaim_penalty_ms`.
    pub fn resolve(
        total_gpus: usize,
        max_cap: u32,
        supported_degrees: &[u32],
        dedicated_te_gpus: &'a [i32],
        te_reclaim_penalty_ms: f64,
    ) -> Self {
        let compute_pool = total_gpus
            .saturating_sub(dedicated_te_gpus.len())
            .max(1) as u32;
        let compute_pool_is_supported = !dedicated_te_gpus.is_empty()
            && compute_pool < max_cap
            && compute_pool != 3
            && supported_degrees.contains(&compute_pool);
        if compute_pool_is_supported {
            Self {
                effective_te_gpus: dedicated_te_gpus,
                effective_penalty_ms: te_reclaim_penalty_ms.max(0.0),
                compute_pool_cap: Some(compute_pool),
            }
        } else {
            Self {
                effective_te_gpus: &[],
                effective_penalty_ms: 0.0,
                compute_pool_cap: None,
            }
        }
    }
}

/// Selected contiguous physical GPU range `start..start + width` and timing for placing a job.
#[derive(Clone, Copy)]
pub(super) struct ContiguousSelection {
    pub(super) start: usize,
    pub(super) effective_start_ms: Option<f64>,
    pub(super) raw_start_ms: Option<f64>,
    pub(super) touches_te: bool,
}

/// Best feasible contiguous physical GPU range `start..start + width` on `gpu_free` (skipping any
/// out-of-service device), preserving physical GPU ordinals and the resolved [`TePoolPolicy`].
///
/// When `allow_te_overflow` is `false` (used for multi-width compute jobs, `cl-1418`), if any
/// contiguous non-TE range of `width` GPUs exists (not touching `policy.effective_te_gpus` or
/// `out_of_service`), strictly choose the best non-TE contiguous range rather than dropping down
/// to steal an actively protected TE GPU while compute GPUs are busy; protected TE GPUs are only
/// reclaimed when no contiguous non-TE range of `width` exists (e.g. a solo full-node job whose
/// marginal speedup beats `policy.effective_penalty_ms`).
pub(super) fn best_contiguous_range(
    gpu_free: &[Option<f64>],
    out_of_service: &[bool],
    policy: &TePoolPolicy<'_>,
    ready_ms: Option<f64>,
    width: u32,
    allow_te_overflow: bool,
) -> Option<ContiguousSelection> {
    let count = width as usize;
    if count == 0 || count > gpu_free.len() {
        return None;
    }
    let better = |cand: &ContiguousSelection, cur: &ContiguousSelection| {
        sooner(cand.effective_start_ms, cur.effective_start_ms)
            .then(sooner(cand.raw_start_ms, cur.raw_start_ms))
            .then(cand.touches_te.cmp(&cur.touches_te))
            .then(cand.start.cmp(&cur.start))
            == Ordering::Less
    };
    let mut best_clean: Option<ContiguousSelection> = None;
    let mut best_any: Option<ContiguousSelection> = None;
    for start in 0..=gpu_free.len() - count {
        let range = start..start + count;
        if range
            .clone()
            .any(|d| out_of_service.get(d).copied().unwrap_or(false))
        {
            continue;
        }
        let mut lane_free = Some(0.0);
        for d in range.clone() {
            lane_free = later(lane_free, gpu_free[d]);
        }
        let raw_start = later(ready_ms, lane_free);
        let uses_te = range
            .clone()
            .any(|d| policy.effective_te_gpus.contains(&(d as i32)));
        let effective_cost =
            raw_start.map(|s| s + if uses_te { policy.effective_penalty_ms } else { 0.0 });
        let cand = ContiguousSelection {
            start,
            effective_start_ms: effective_cost,
            raw_start_ms: raw_start,
            touches_te: uses_te,
        };
        if !uses_te && best_clean.as_ref().is_none_or(|cur| better(&cand, cur)) {
            best_clean = Some(cand);
        }
        if best_any.as_ref().is_none_or(|cur| better(&cand, cur)) {
            best_any = Some(cand);
        }
    }
    if !allow_te_overflow {
        if let Some(clean) = best_clean {
            return Some(clean);
        }
    }
    best_any
}

/// Deterministic automatic Ulysses width selector (#4651 §3.3, Owner decision 2026-12-18, cl-1435).
///
/// Enforces:
/// 1. Truthful capability & interconnect-calibrated token-count floor (never slows down small jobs)
///    and single-source-of-truth sanitization via [`sanitize_ulysses_degrees`] (rejecting
///    unsupported degree `3` while keeping degree `7`).
/// 2. Dedicated multi-TE GPU protection resolved once via [`TePoolPolicy::resolve`] whenever
///    `compute_pool = N - dedicated_te_gpus.len()` is itself a supported Ulysses degree (e.g. `7`
///    on `8x` nodes with `dedicated_te_gpus = [7]`, where MiniMax-H3's 56 heads divide cleanly as
///    8 heads/GPU). On `4x` nodes where `compute_pool = 3` is unsupported, `TePoolPolicy` disables
///    TE reservation so heavy video jobs use all 4 GPUs (`width = 4`) instead of collapsing to
///    `width = 2` and wasting half the machine.
/// 3. Latency-first scheduling (Owner decision 2026-12-18): heavy multi-GPU-capable video shots
///    shard across available compute GPUs one shot at a time rather than splitting queued shots
///    concurrently 1+1, while single-GPU jobs and small image workloads below the token floor
///    stay width=1 and run concurrently across free GPUs.
/// 4. Physical contiguous-range placement matching Engine's GPU allocator (never pretends
///    non-contiguous free GPUs such as `{1, 3}` form a free width-2 gang).
pub fn select_auto_width(input: &AutoWidthInput<'_>) -> u32 {
    select_auto_width_with_out(input, &[])
}

fn select_auto_width_with_out(input: &AutoWidthInput<'_>, out_of_service: &[bool]) -> u32 {
    if input.total_gpus == 0 || input.supported_degrees.is_empty() {
        return 0;
    }
    let raw_free: Vec<Option<f64>> = if input.gpu_free_ms.is_empty() {
        vec![Some(0.0); input.total_gpus]
    } else {
        input.gpu_free_ms.to_vec()
    };
    let max_cap = max_auto_width_for_interconnect(input.interconnect, input.total_gpus)
        .min(raw_free.len() as u32);
    let sanitized = sanitize_ulysses_degrees(input.supported_degrees, max_cap);
    let policy = TePoolPolicy::resolve(
        input.total_gpus,
        max_cap,
        &sanitized,
        input.dedicated_te_gpus,
        input.te_reclaim_penalty_ms,
    );
    select_auto_width_with_policy(input, &raw_free, out_of_service, &sanitized, &policy)
        .map_or(0, |(w, _)| w)
}

/// Select the best automatic Ulysses width along with its precomputed [`ContiguousSelection`] so
/// both timed scoring and [`super::pack_auto_on_devices`] reuse the exact range without calling
/// [`best_contiguous_range`] redundantly.
pub(super) fn select_auto_width_with_policy(
    input: &AutoWidthInput<'_>,
    raw_free: &[Option<f64>],
    out_of_service: &[bool],
    sanitized_degrees: &[u32],
    policy: &TePoolPolicy<'_>,
) -> Option<(u32, ContiguousSelection)> {
    let queue_depth = input.ready_queue_depth.max(1);
    let candidates: Vec<(u32, ContiguousSelection)> = sanitized_degrees
        .iter()
        .copied()
        .filter_map(|w| {
            if w > 1 {
                // Owner decision (2026-12-18): keep full latency-first compute-pool width for heavy
                // video shots instead of dividing by `queue_depth`; under queue pressure, cap to
                // `policy.compute_pool_cap` only when `compute_pool` is a supported degree (e.g.
                // `7` on 8x nodes) so dedicated multi-TE GPUs stay warm without wasting half of a
                // 4x node.
                if let Some(cap) = policy.compute_pool_cap
                    && queue_depth >= 2
                    && w > cap
                {
                    return None;
                }
                let floor = min_tokens_for_width(
                    input.interconnect,
                    w,
                    input.min_tokens_nvlink,
                    input.min_tokens_pcie,
                );
                if input.workload_tokens < floor {
                    return None;
                }
            }
            let sel =
                best_contiguous_range(raw_free, out_of_service, policy, input.ready_ms, w, false)?;
            Some((w, sel))
        })
        .collect();
    if candidates.is_empty() {
        return best_contiguous_range(raw_free, out_of_service, policy, input.ready_ms, 1, false)
            .map(|sel| (1, sel));
    }
    if candidates.len() == 1 {
        return candidates.into_iter().next();
    }

    let scaling = input
        .scaling
        .unwrap_or_else(|| Scaling::for_interconnect(input.interconnect));

    // If 1-GPU compute time is known, minimize exact effective finish time (start + run + TE penalty)
    // across feasible contiguous physical ranges.
    if let Some(one_ms) = input.one_gpu_ms {
        return candidates
            .into_iter()
            .map(|(w, sel)| {
                let eff_finish = sel
                    .effective_start_ms
                    .map(|cost| cost + one_ms * scaling.at(w));
                (w, sel, eff_finish)
            })
            .min_by(|a, b| {
                sooner(a.2, b.2)
                    .then(sooner(a.1.raw_start_ms, b.1.raw_start_ms))
                    // Prefer keeping actively protected TE GPUs untouched on near-ties, then fewer
                    // GPUs so an exact tie or measured slowdown never wastes an extra GPU
                    // (`cr-396` UL-9).
                    .then(a.1.touches_te.cmp(&b.1.touches_te))
                    .then(a.0.cmp(&b.0))
            })
            .map(|(w, sel, _)| (w, sel));
    }

    // Untimed fallback: if any contiguous compute range is idle now, pick the widest candidate
    // that fits without blocking behind untimed work (`cl-1187`), obeying `policy`.
    let has_idle_range = |w: u32| -> bool {
        let count = w as usize;
        if count == 0 || count > raw_free.len() {
            return false;
        }
        (0..=raw_free.len() - count).any(|start| {
            (start..start + count).all(|d| {
                !out_of_service.get(d).copied().unwrap_or(false)
                    && !policy.effective_te_gpus.contains(&(d as i32))
                    && matches!((raw_free[d], input.ready_ms), (Some(f), Some(r)) if f <= r)
            })
        })
    };
    let pool: Vec<(u32, ContiguousSelection)> = if let Some(cap) = policy.compute_pool_cap {
        let non_te: Vec<(u32, ContiguousSelection)> = candidates
            .iter()
            .copied()
            .filter(|&(w, _)| w <= cap)
            .collect();
        if !non_te.is_empty() {
            non_te
        } else {
            candidates
        }
    } else {
        candidates
    };
    pool.iter()
        .copied()
        .filter(|&(w, _)| has_idle_range(w))
        .max_by_key(|&(w, _)| w)
        .or_else(|| pool.into_iter().max_by_key(|&(w, _)| w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_auto_width_enforces_token_floor_te_protection_queue_depth_and_interconnect() {
        // Owner decision (2026-12-18, cl-1435): supported Ulysses degrees drop 3 and keep 7.
        let h3_degrees = [1u32, 2, 4, 7, 8];
        let legacy_with_3 = [1u32, 2, 3, 4, 7, 8];
        let idle4 = [Some(0.0); 4];
        let idle8 = [Some(0.0); 8];

        // 1. minimax-h3-image 4 MP T2I (~4.3k tokens) stays single-GPU (zero All-to-All overhead).
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 4_352,
                one_gpu_ms: Some(12_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            1
        );

        // 2. minimax-h3-image 16 MP (16.7k tokens) on 4x H100 NVLink -> auto width = 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 16_700,
                one_gpu_ms: Some(40_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            2
        );

        // 3. Owner decision (2026-12-18, cl-1435): Solo 15s (and 5s) H3 Turbo clip on 4x H200/H100
        //    with dedicated TE GPU 3 uses all 4 GPUs (`width = 4`), NEVER 3 and NEVER dropping to 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(170_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 31_000,
                one_gpu_ms: Some(60_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );

        // 4. Heavy 30-step non-turbo H3 solo on 4x H100 -> width = 4.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(500_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );

        // 5. Solo AND queued 15s H3 clips on 8x H100 with dedicated TE GPU 7 -> width = 7
        //    (56 heads / 7 = 8 heads/GPU; preserves warm dedicated TE GPU 7).
        for depth in [1usize, 4usize] {
            assert_eq!(
                select_auto_width(&AutoWidthInput {
                    supported_degrees: &h3_degrees,
                    workload_tokens: 50_000,
                    one_gpu_ms: Some(170_000.0),
                    scaling: None,
                    interconnect: v1::InterconnectClass::NvSwitchFull,
                    total_gpus: 8,
                    dedicated_te_gpus: &[7],
                    ready_queue_depth: depth,
                    te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                    gpu_free_ms: &idle8,
                    ready_ms: Some(0.0),
                    min_tokens_nvlink: 10_000,
                    min_tokens_pcie: 24_000,
                }),
                7,
                "8x node with dedicated TE GPU 7 must keep 7-GPU Ulysses at depth={depth}"
            );
        }

        // 6. Owner decision (2026-12-18, cl-1435): 4x queued heavy video shots on 4x H100/H200
        //    schedule latency-first across all 4 GPUs (`width = 4`), NEVER 3 and NEVER 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(170_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 4,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );

        // 7. 4x RTX 4090 PcieSlow caps auto width at 2 instead of thrashing PCIe.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(300_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::PcieSlow,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            2
        );

        // 8. Cold untimed 4x H200 (before first TimedRun) picks width = 4 (both solo and queued),
        //    even when a stale runtime advertises degree 3 (defense-in-depth).
        for (degrees, depth) in [
            (&h3_degrees[..], 1usize),
            (&h3_degrees[..], 2usize),
            (&legacy_with_3[..], 1usize),
            (&legacy_with_3[..], 3usize),
        ] {
            assert_eq!(
                select_auto_width(&AutoWidthInput {
                    supported_degrees: degrees,
                    workload_tokens: 50_000,
                    one_gpu_ms: None,
                    scaling: None,
                    interconnect: v1::InterconnectClass::NvSwitchFull,
                    total_gpus: 4,
                    dedicated_te_gpus: &[3],
                    ready_queue_depth: depth,
                    te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                    gpu_free_ms: &idle4,
                    ready_ms: Some(0.0),
                    min_tokens_nvlink: 10_000,
                    min_tokens_pcie: 24_000,
                }),
                4,
                "4x node must pick width=4 (never 3 or 2) for degrees={degrees:?}, depth={depth}"
            );
        }

        // 9. Defense-in-depth: even on a 3-GPU node with a stale runtime advertising degree 3,
        //    degree 3 is strictly rejected and falls back to width = 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &legacy_with_3,
                workload_tokens: 50_000,
                one_gpu_ms: Some(170_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 3,
                dedicated_te_gpus: &[],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &[Some(0.0); 3],
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            2
        );
    }

    #[test]
    fn sanitize_ulysses_degrees_and_te_pool_policy_single_source_of_truth() {
        assert_eq!(
            sanitize_ulysses_degrees(&[8, 0, 3, 2, 4, 2, 1, 7, 3], 8),
            vec![1, 2, 4, 7, 8]
        );
        assert_eq!(
            sanitize_ulysses_degrees(&[1, 2, 3, 4, 7, 8], 4),
            vec![1, 2, 4]
        );
        assert_eq!(sanitize_ulysses_degrees(&[0, 3], 4), Vec::<u32>::new());

        // 4-GPU node with dedicated TE GPU 3 -> compute_pool = 3 is unsupported -> policy disables
        // TE reservation across every downstream path.
        let p4 = TePoolPolicy::resolve(4, 4, &[1, 2, 3, 4], &[3], DEFAULT_TE_RECLAIM_PENALTY_MS);
        assert_eq!(
            p4,
            TePoolPolicy {
                effective_te_gpus: &[],
                effective_penalty_ms: 0.0,
                compute_pool_cap: None,
            }
        );

        // 8-GPU node with dedicated TE GPU 7 -> compute_pool = 7 IS supported -> policy protects
        // GPU 7 with penalty and compute-pool cap.
        let p8 = TePoolPolicy::resolve(8, 8, &[1, 2, 4, 7, 8], &[7], DEFAULT_TE_RECLAIM_PENALTY_MS);
        assert_eq!(
            p8,
            TePoolPolicy {
                effective_te_gpus: &[7],
                effective_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                compute_pool_cap: Some(7),
            }
        );
    }
}
