"""Unified regression benchmark judge shared by analyze.py, ledger.py and bench.py.

Pure Python stdlib (no numpy/PIL/torch) so plain `python3 -I` callers (ledger.py, gpu-check.py)
and full gate runners (analyze.py, bench.py) share one statistical model:

- Rolling median over the last ROLLING_WINDOW (10) clean, non-throttled runs on the same SKU
  (eliminates both analyze.py's unbounded `max + spread` upward ratchet and ledger.py's
  `min(whole)` downward ratchet).
- Robust spread estimator (MAD-scaled SD, with bench.py's D2 small-sample fallback and SD_FLOOR),
  combined via `max(bar, 3 * sqrt(sd_base^2 + sd_cand^2 + pod_sd^2))`.
- SM-clock normalization for compute-bound timings whenever both baseline and candidate report
  mean SM clocks (and the cell is uncapped and cross-pod).
- Host-throttling (`heat_share` or `capped_share` > HOT_SHARE over LOADED_MS) and slow hosts
  (SLOW_HOST >= 2x) are classified as inconclusive/warn, never a false code-regression FAIL.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Owner's regression bar: 5% over baseline unless measured noise + pod variance is wider.
BAR = 0.05
# Single-run relative SD floor on one pod (0.8%), cross-pod SD after SM-clock scaling (1.4%),
# and cross-pod SD unscaled (3.2%). Calibrated in release-gate/bench.py.
SD_FLOOR = 0.008
POD_SD = 0.014
POD_SD_UNSCALED = 0.032
# Rolling baseline window: recent clean (non-throttled, non-slow-host) runs on the same SKU.
ROLLING_WINDOW = 10
# Expected range of n normal draws in standard deviations (small-sample range estimator).
D2: dict[int, float] = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326}
# Platform GPU throttle thresholds (platform::gpu / Calcifer slow.rs): busy >= 20 s and > 50% held back.
LOADED_MS = 20_000
HOT_SHARE = 0.5
# Host-CPU slow-host factor (analyze.py: package_import / cuda_init >= 2x baseline median).
SLOW_HOST = 2.0
HOST_FLOOR_MS = 250


@dataclass(frozen=True)
class RollingBaseline:
    """Rolling-window baseline statistics from recent clean runs on one SKU."""

    median: float
    sd_median: float
    rel_sd: float
    n: int


@dataclass(frozen=True)
class RatioJudgment:
    """One metric's comparison against a rolling baseline."""

    base_median: float
    n_base: int
    raw: float
    calibrated: float
    limit: float
    scaled: bool
    regressed: bool
    improved: bool


def _as_float(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def robust_rel_sd(vals: Sequence[float]) -> float:
    """Outlier-resistant relative standard deviation of a sample, floored at SD_FLOOR.

    Uses 1.4826 * MAD / median so a single noisy run or a post-optimization step change does
    not blow up the threshold band. Falls back to the D2 range estimator for tiny samples
    whose MAD is zero (e.g. [100, 100, 105]).
    """
    n = len(vals)
    if n < 2:
        return SD_FLOOR
    med = float(statistics.median(vals))
    if med <= 0:
        return SD_FLOOR
    mad = float(statistics.median([abs(x - med) for x in vals]))
    if mad > 0:
        rel = 1.4826 * mad / med
    elif n <= 5:
        rel = (max(vals) - min(vals)) / D2[n] / med
    else:
        # At least half of the window is identical to the median: keep the tight floor rather than
        # letting older pre-optimization values inflate stdev.
        rel = SD_FLOOR
    return max(rel, SD_FLOOR)


def sd_of_median(rel_sd: float, n: int) -> float:
    """Standard error of the median of `n` runs with per-run relative SD `rel_sd`."""
    return max(rel_sd, SD_FLOOR) * (1.2533 if n > 2 else 1.0) / math.sqrt(max(n, 1))


def rolling_baseline(vals: Sequence[float], window: int = ROLLING_WINDOW) -> RollingBaseline:
    """Rolling median and median standard error over the last `window` clean observations."""
    recent = [float(x) for x in vals[-window:]]
    if not recent:
        raise ValueError('rolling_baseline requires at least one observation')
    med = float(statistics.median(recent))
    rel = robust_rel_sd(recent)
    return RollingBaseline(median=med, sd_median=sd_of_median(rel, len(recent)), rel_sd=rel, n=len(recent))


def threshold_ratio(sd_base: float, sd_cand: float, pod_sd: float, bar: float = BAR) -> float:
    """Allowed fractional rise over baseline: max(bar, 3 * sqrt(sd_base^2 + sd_cand^2 + pod_sd^2))."""
    return max(bar, 3.0 * math.sqrt(sd_base ** 2 + sd_cand ** 2 + pod_sd ** 2))


def clock_scale_ratio(
    cand_val: float,
    base_val: float,
    *,
    cand_mhz: float | None = None,
    base_mhz: float | None = None,
    gpu_part: float | None = None,
    same_pod: bool = False,
    capped: bool = False,
) -> tuple[float, float, bool]:
    """Raw and SM-clock-calibrated ratios (`cand / base`).

    SM clock scales GPU-bound work (`gpu_part`, or the entire metric when omitted) when both
    sides report positive SM clocks, the cell is uncapped (not PCIe-paging bound), and the
    comparison crosses pods.
    """
    if base_val <= 0:
        return 1.0, 1.0, False
    raw = cand_val / base_val
    scaled = (
        not capped
        and not same_pod
        and cand_mhz is not None
        and base_mhz is not None
        and cand_mhz > 0
        and base_mhz > 0
    )
    if not scaled:
        return raw, raw, False
    assert cand_mhz is not None and base_mhz is not None
    clock = cand_mhz / base_mhz
    gpu = cand_val if gpu_part is None else min(max(gpu_part, 0.0), cand_val)
    cal = (cand_val - gpu + gpu * clock) / base_val
    return raw, cal, True


def judge_metric(
    cand_val: float,
    base_vals: Sequence[float],
    *,
    cand_sd: float = SD_FLOOR,
    same_pod: bool = False,
    cand_mhz: float | None = None,
    base_mhz: float | None = None,
    gpu_part: float | None = None,
    capped: bool = False,
    clock_scalable: bool = True,
    bar: float = BAR,
    floor: float = 0.0,
    pod_sd_override: float | None = None,
    window: int = ROLLING_WINDOW,
) -> RatioJudgment:
    """Judge one candidate measurement against a rolling window of clean baseline values."""
    rb = rolling_baseline(base_vals, window=window)
    if rb.median <= 0:
        return RatioJudgment(rb.median, rb.n, 1.0, 1.0, bar, False, False, False)
    raw, cal, scaled = clock_scale_ratio(
        cand_val,
        rb.median,
        cand_mhz=cand_mhz if clock_scalable else None,
        base_mhz=base_mhz if clock_scalable else None,
        gpu_part=gpu_part,
        same_pod=same_pod,
        capped=capped or not clock_scalable,
    )
    if pod_sd_override is not None:
        pod_sd = pod_sd_override
    elif same_pod:
        pod_sd = 0.0
    elif scaled:
        pod_sd = POD_SD
    else:
        pod_sd = POD_SD_UNSCALED
    limit = threshold_ratio(rb.sd_median, cand_sd, pod_sd, bar=bar)
    regressed = cal > 1.0 + limit and (cand_val - rb.median) > floor
    improved = cal < 1.0 - limit and (rb.median - cand_val) > floor
    return RatioJudgment(
        base_median=rb.median,
        n_base=rb.n,
        raw=raw,
        calibrated=cal,
        limit=limit,
        scaled=scaled,
        regressed=regressed,
        improved=improved,
    )


def host_links_explain(bound_delta_s: float, links: Mapping[str, float], min_shift: float = 0.05) -> bool:
    """Whether measured host link ratios (`cand / base` for disk_gbps, h2d_gbps) explain a
    host-bound phase shift (`bound_delta_s`).

    Unlike `all((x < 1) == (bound > 0))`, a single bottleneck link moving in the shift's direction
    (e.g. H2D at 0.70x even when disk is 1.05x) explains a slower host-bound load.
    """
    if not links or bound_delta_s == 0:
        return False
    if bound_delta_s > 0:
        return any(ratio < 1.0 - min_shift for ratio in links.values())
    return any(ratio > 1.0 + min_shift for ratio in links.values())


def throttled_reason(driver_rows: Sequence[Mapping[str, object]]) -> str:
    """Why a run's times are not its card's: each loaded GPU held back by heat or host power limit."""
    said: dict[int, str] = {}
    for d in driver_rows:
        busy = _as_float(d.get('busy_ms')) or 0.0
        heat = _as_float(d.get('heat_share')) or 0.0
        capped = _as_float(d.get('capped_share')) or 0.0
        if busy >= LOADED_MS and max(heat, capped) > HOT_SHARE:
            gpu = int(_as_float(d.get('gpu')) or 0)
            why = 'heat' if heat > HOT_SHARE else 'its host power limit'
            said[gpu] = (
                f"GPU {gpu} held back {max(heat, capped):.0%} of its run by {why} "
                f"({d.get('sm_mhz_mean')} of {d.get('sm_mhz_limit')} MHz, {d.get('temperature_max_c')} C)"
            )
    return '; '.join(said[g] for g in sorted(said))
