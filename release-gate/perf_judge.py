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

# Owner's statistical regression bar (5%) and fail-loud warm latency ceiling (10%) over baseline.
BAR = 0.05
MAX_WARM_REGRESSION_PCT = 0.10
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


@dataclass(frozen=True)
class StageDiff:
    """Per-stage latency delta between baseline and candidate in milliseconds."""

    stage: str
    baseline_ms: float
    candidate_ms: float
    delta_ms: float
    pct: float | None


@dataclass(frozen=True)
class CellGateOutcome:
    """Fail-loud latency and completion gate verdict for one cell against its baseline."""

    cell: str
    passed: bool
    reasons: tuple[str, ...]
    stage_diffs: tuple[StageDiff, ...]
    formatted_diff: str


@dataclass(frozen=True)
class BaselineGateReport:
    """Structured verdict comparing candidate cells against a committed per-SKU baseline."""

    passed: bool
    failures: tuple[str, ...]
    cell_outcomes: tuple[CellGateOutcome, ...]
    summary: str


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


def extract_stages(entry: Mapping[str, object]) -> dict[str, float]:
    """Extract numeric `{stage_name: ms}` from a cell summary or baseline history entry."""
    stages = entry.get('stages')
    if isinstance(stages, Mapping):
        return {
            str(k): v
            for k, raw in stages.items()
            if (v := _as_float(raw)) is not None
        }
    good = entry.get('good')
    if isinstance(good, Sequence) and not isinstance(good, (str, bytes)):
        for item in reversed(good):
            if isinstance(item, Mapping) and not item.get('throttled'):
                found = extract_stages(item)
                if found:
                    return found
    return {}


def compute_stage_diffs(
    base_stages: Mapping[str, float],
    cand_stages: Mapping[str, float],
) -> list[StageDiff]:
    """Compute per-stage deltas sorted by absolute latency impact descending."""
    diffs: list[StageDiff] = []
    for stage in sorted(set(base_stages) | set(cand_stages)):
        b = _as_float(base_stages.get(stage)) or 0.0
        c = _as_float(cand_stages.get(stage)) or 0.0
        delta = c - b
        pct = (delta / b) if b > 0 else None
        diffs.append(StageDiff(stage=stage, baseline_ms=b, candidate_ms=c, delta_ms=delta, pct=pct))
    diffs.sort(key=lambda d: (-abs(d.delta_ms), d.stage))
    return diffs


def format_stage_diff(
    base_stages: Mapping[str, float],
    cand_stages: Mapping[str, float],
    *,
    max_stages: int = 6,
) -> str:
    """Format a concise per-stage latency diff summary."""
    diffs = compute_stage_diffs(base_stages, cand_stages)
    if not diffs:
        return ''
    parts: list[str] = []
    for d in diffs[:max_stages]:
        pct_s = f', {d.pct:+.1%}' if d.pct is not None else ''
        parts.append(f'{d.stage} {d.baseline_ms:.0f}->{d.candidate_ms:.0f}ms ({d.delta_ms:+.0f}ms{pct_s})')
    if len(diffs) > max_stages:
        parts.append(f'+{len(diffs) - max_stages} more stages')
    return 'stages: ' + ', '.join(parts)


def is_oom_or_error(entry: Mapping[str, object]) -> str | None:
    """Return a clear failure message if a cell errored, OOMed, or failed to complete."""
    failed = entry.get('failed')
    if isinstance(failed, Sequence) and not isinstance(failed, (str, bytes)) and len(failed) > 0:
        return '; '.join(str(x) for x in failed[:3])
    status = entry.get('status')
    reason = str(entry.get('reason') or entry.get('error') or '')
    oom_tokens = ('oom', 'out of memory', 'device_out_of_memory', 'memory_exhausted', 'does_not_fit')
    if reason and any(tok in reason.lower() for tok in oom_tokens):
        return f'OOM/capacity failure: {reason}'
    if isinstance(status, str) and status and status.lower() not in ('completed', 'passed', 'ok'):
        return f'status={status}' + (f' ({reason})' if reason else '')
    if entry.get('passed') is False:
        return reason or 'passed=false'
    return None


def _metric_series(entry: Mapping[str, object], key: str) -> list[float]:
    good = entry.get('good')
    if isinstance(good, Sequence) and not isinstance(good, (str, bytes)):
        vals = [
            v
            for row in good
            if isinstance(row, Mapping) and not row.get('throttled') and (v := _as_float(row.get(key))) is not None
        ]
        if vals:
            return vals
    warm = entry.get('warm')
    if isinstance(warm, Mapping) and (v := _as_float(warm.get(key))) is not None:
        return [v]
    if (v := _as_float(entry.get(key))) is not None:
        return [v]
    return []


def _metric_value(entry: Mapping[str, object], key: str) -> float | None:
    warm = entry.get('warm')
    if isinstance(warm, Mapping) and (v := _as_float(warm.get(key))) is not None:
        return v
    return _as_float(entry.get(key))


def _baseline_passed(entry: Mapping[str, object], metric_keys: Sequence[str]) -> bool:
    if is_oom_or_error(entry) is not None:
        return False
    status = entry.get('status')
    if isinstance(status, str) and status.lower() in ('completed', 'passed', 'ok'):
        return True
    return any(_metric_series(entry, k) for k in metric_keys)


def _baseline_clock_mhz(entry: Mapping[str, object]) -> float | None:
    good = entry.get('good')
    if isinstance(good, Sequence) and not isinstance(good, (str, bytes)):
        clocks = [
            v
            for row in good[-ROLLING_WINDOW:]
            if isinstance(row, Mapping) and not row.get('throttled')
            and (v := _as_float(row.get('sm_mhz') or row.get('clock_mhz'))) is not None and v > 0
        ]
        if clocks:
            return float(statistics.median(clocks))
    warm = entry.get('warm')
    if isinstance(warm, Mapping) and (v := _as_float(warm.get('clock_mhz') or warm.get('sm_mhz'))) is not None and v > 0:
        return v
    if (v := _as_float(entry.get('sm_mhz') or entry.get('clock_mhz'))) is not None and v > 0:
        return v
    return None


def evaluate_baseline_gate(
    candidate_cells: Mapping[str, Mapping[str, object]],
    baseline: Mapping[str, object],
    *,
    max_warm_regression_pct: float | None = None,
    metric_keys: Sequence[str] = ('steady_ms', 'warm_ms', 'execution_ms', 'total_ms'),
    floor_ms: float = 0.0,
) -> BaselineGateReport:
    """Fail-loud latency & completion gate against a committed per-SKU baseline.

    Fails loudly when:
    1. Any cell that passed in the baseline is missing, OOMs, or errors in the candidate.
    2. Warm median latency regresses more than `max_warm_regression_pct` (default 10%) vs baseline,
       including clear per-stage diff output when stage timings are recorded.
    """
    tolerances = baseline.get('tolerances')
    bar = max_warm_regression_pct
    if bar is None and isinstance(tolerances, Mapping):
        bar = _as_float(tolerances.get('max_warm_regression_pct'))
    limit_pct = MAX_WARM_REGRESSION_PCT if bar is None else bar

    base_cells_obj = baseline.get('cells')
    if not isinstance(base_cells_obj, Mapping) or not base_cells_obj:
        msg = 'baseline has no cells mapping to judge'
        return BaselineGateReport(passed=False, failures=(msg,), cell_outcomes=(), summary=f'baseline gate FAILED: {msg}')

    same_pod = False
    outcomes: list[CellGateOutcome] = []
    failures: list[str] = []
    passing_baseline_cells = 0

    for cell_name, raw_base in sorted(base_cells_obj.items()):
        if not isinstance(raw_base, Mapping) or not _baseline_passed(raw_base, metric_keys):
            continue
        passing_baseline_cells += 1
        base_stages = extract_stages(raw_base)
        cand = candidate_cells.get(cell_name)
        if cand is None:
            reason = f'{cell_name}: missing in candidate (passed in baseline)'
            diff_text = format_stage_diff(base_stages, {})
            outcomes.append(CellGateOutcome(cell=cell_name, passed=False, reasons=(reason,), stage_diffs=(), formatted_diff=diff_text))
            failures.append(reason)
            continue

        cand_stages = extract_stages(cand)
        stage_diffs = tuple(compute_stage_diffs(base_stages, cand_stages))
        diff_text = format_stage_diff(base_stages, cand_stages)
        cell_reasons: list[str] = []

        cand_err = is_oom_or_error(cand)
        if cand_err is not None:
            msg = f'{cell_name}: failed in candidate where baseline passed ({cand_err})'
            if diff_text:
                msg += f' [{diff_text}]'
            cell_reasons.append(msg)

        cand_mhz = _as_float(cand.get('sm_mhz') or cand.get('clock_mhz'))
        if cand_mhz is None and isinstance(cand.get('warm'), Mapping):
            warm_map = cand['warm']
            if isinstance(warm_map, Mapping):
                cand_mhz = _as_float(warm_map.get('clock_mhz') or warm_map.get('sm_mhz'))
        base_mhz = _baseline_clock_mhz(raw_base)
        capped = bool(cand.get('capped'))

        base_timing_keys: list[str] = []
        matched_timing = 0
        for key in metric_keys:
            base_vals = _metric_series(raw_base, key)
            if base_vals:
                base_timing_keys.append(key)
            cand_val = _metric_value(cand, key)
            if not base_vals or cand_val is None:
                continue
            matched_timing += 1
            rb = rolling_baseline(base_vals)
            if rb.median <= 0:
                continue
            raw, cal, scaled = clock_scale_ratio(
                cand_val,
                rb.median,
                cand_mhz=cand_mhz if key in ('steady_ms', 'warm_ms') else None,
                base_mhz=base_mhz if key in ('steady_ms', 'warm_ms') else None,
                same_pod=same_pod,
                capped=capped,
            )
            if cal > 1.0 + limit_pct and (cand_val - rb.median) > floor_ms:
                cal_note = f' (clock-cal {cal - 1:+.1%}, raw {raw - 1:+.1%})' if scaled else f' ({cal - 1:+.1%})'
                msg = (
                    f'{cell_name}: {key} regressed {rb.median:.0f}->{cand_val:.0f}ms{cal_note}, '
                    f'over +{limit_pct:.0%} ceiling'
                )
                if diff_text:
                    msg += f' [{diff_text}]'
                cell_reasons.append(msg)

        if cand_err is None and base_timing_keys and matched_timing == 0:
            cell_reasons.append(
                f'{cell_name}: candidate reported status={cand.get("status", "completed")!r} '
                f'with all timing metrics missing (baseline has {", ".join(base_timing_keys)})'
            )

        passed = not cell_reasons
        outcomes.append(
            CellGateOutcome(
                cell=cell_name,
                passed=passed,
                reasons=tuple(cell_reasons),
                stage_diffs=stage_diffs,
                formatted_diff=diff_text,
            )
        )
        failures.extend(cell_reasons)

    if passing_baseline_cells == 0:
        msg = 'baseline has zero passing cells to judge'
        failures.append(msg)

    summary = (
        f'baseline gate: {sum(1 for o in outcomes if o.passed)}/{len(outcomes)} cells passed'
        if not failures
        else f'baseline gate FAILED: {len(failures)} regression(s) over +{limit_pct:.0%}/completion bar'
    )
    return BaselineGateReport(
        passed=not failures,
        failures=tuple(failures),
        cell_outcomes=tuple(outcomes),
        summary=summary,
    )
