"""Verdict for one release-gate directory. Each cell ran once on a fresh pod; its execution time, denoise step 1,
steady s/step and VRAM (the driver's bytes it added at its fullest: Run.vram) are held against the SKU's last known-good numbers (the baseline file,
gate-<SKU>.json, which gate.sh fetches from and publishes to the `release-gate-baselines` release). A PASS is recorded
in the baseline file; `--accept` records a FAIL the lead accepted. Exit 1 on any failure: the publish is blocked.
    analyze.py <gate dir> <SKU> <baseline file> [--accept]
More checks (quality, lm, swap, served, a suite's check.py) are modules imported here and listed in CHECKS: check(gate) -> (fails, notes)."""
import fnmatch, importlib.util, json, os, re, statistics, subprocess, sys, time
from collections.abc import Callable, Iterator, Mapping
from typing import Literal, TypeAlias, TypedDict, cast
import numpy as np
from PIL import Image

out, sku, BASE = sys.argv[1].rstrip('/'), sys.argv[2], sys.argv[3]
accept = '--accept' in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lm, quality, served, swap  # noqa: E402
from perf_judge import (  # noqa: E402
    BAR,
    HOST_FLOOR_MS,
    MAX_WARM_REGRESSION_PCT,
    ROLLING_WINDOW,
    SLOW_HOST,
    extract_stages,
    format_stage_diff,
    judge_metric,
    throttled_reason,
)
from runs import JSON, STEP_EXTRA_MS, STEP_RATIO, Baseline, Cell, Gate, Good, KnownFailing, Observation, Run, RunRecord, slow_steps  # noqa: E402
import bench  # noqa: E402  (release-gate/bench.py: suite bench's judging)

Check: TypeAlias = Callable[[Gate], tuple[list[str], list[str]]]


def _load_suite_check(name: str) -> Check:
    """Load release-gate/suites/<name>/check.py by file path so PyPI packages (e.g. `kernels` installed by
    transformers) can never shadow PEP 420 namespace directories under release-gate/suites/."""
    path = os.path.join(HERE, 'suites', name, 'check.py')
    mod_name = f'_release_gate_suite_{name}_check'
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load suite check {name} from {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return cast(Check, getattr(mod, 'check'))


# A suite's check runs when gate.sh ran the suite (--suite: the names in <gate dir>/suites).
SUITES = open(os.path.join(out, 'suites')).read().split() if os.path.exists(os.path.join(out, 'suites')) else []
SUITE_CHECKS: dict[str, Check] = {
    'varena': _load_suite_check('varena'),
    'kernels': _load_suite_check('kernels'),
    'attention': _load_suite_check('attention'),
    'escaped': _load_suite_check('escaped'),
    'progress': _load_suite_check('progress'),
    'quality': _load_suite_check('quality'),
    'bench': bench.check,
}  # runtime, packages, quality: quality, lm and swap; hub: its expect rows
CHECKS: list[Check] = [quality.check, lm.check, swap.check, served.check, _load_suite_check('contract')] + [SUITE_CHECKS[s] for s in SUITES if s in SUITE_CHECKS]
# Unified regression judging (perf_judge.py): rolling median over the last ROLLING_WINDOW clean runs on the same SKU,
# SM-clock normalization on steady_ms when clocks are available, and max(bar, 3 * sqrt(sd_base^2 + sd_cand^2 + pod_sd^2)).
# Step 1 is judged as load + step 1 (the run's or call's start to step 1's end; agreed by the lead, 2026-11-06): v2 readies
# weights on first use inside step 1, where v1 readied them in a load before it. step1_ms is kept, not judged.
Judged: TypeAlias = Literal['execution_ms', 'to_step1_ms', 'steady_ms', 'vram_mb']
METRIC_BAR: dict[Judged, float] = {'execution_ms': BAR, 'to_step1_ms': 0.15, 'steady_ms': BAR, 'vram_mb': 0.10}
# Minimum absolute delta: a CUDA context's size moves between drivers (MiB); a sub-second cell's time is host scheduling (ms).
FLOOR: dict[Judged, int] = {'vram_mb': 256, 'execution_ms': 250, 'to_step1_ms': 500, 'steady_ms': 0}
# Request-path blocking work the Runtime still does (tracker cr-217), as fnmatch patterns. The list may only shrink.
KNOWN_BLOCKING = os.path.join(HERE, 'known-blocking.json')
BLOCKING_SLACK = 0.5
# Cells that fail on a known open bug and are not run until it is fixed (lead-ruled), listed in every verdict.
KNOWN_FAILING = os.path.join(HERE, 'known-failing.json')
# The host's own speed: each executor's package import (its CPU) and CUDA init, held against the same cells' rolling median.
# At SLOW_HOST times those or more, or when a cell's GPU is host_throttled, timing overruns are reported as inconclusive WARN,
# never a false code-regression FAIL (purin 11-05: imports 2.6x and CUDA init 2.2x mochizou's, th-364).
HOST_LEGS = ('package_import', 'cuda_init')
fails: list[str]
notes: list[str]
inconclusive: list[str]
fails, notes, inconclusive = [], [], []
# Cells gate.sh stopped after N sampler steps (stop_cell, xs-208): canceled there on purpose, with no output and no
# whole-run time. Judged on what they ran: the steps, peak VRAM, kernels and their suite's checks.
STOPPED_TSV = os.path.join(out, 'stopped.tsv')
# The steps a run's own events said (its sampler's progress), for a stopped run whose record carries no measurements: Engine
# keeps none for a canceled call (varena 44058261623: s6-sdxl-1 said step 6 of 30, and its record holds no attribution).
SAMPLER_STAGES = ('denoise', 'generating image', 'refine', 'step', 'generate')


def said_steps(name: str) -> int:
    most = 0
    for line in open(os.path.join(out, name + '.ndjson'), errors='replace') if os.path.exists(os.path.join(out, name + '.ndjson')) else ():
        if '"run.progress"' not in line:
            continue
        try:
            p = json.loads(line).get('progress') or {}
        except ValueError:
            continue
        if str(p.get('stage', '')).split(' / ')[-1] in SAMPLER_STAGES and (p.get('total') or 0) > 0:
            most = max(most, int(p.get('completed') or 0))
    return most


STOPPED: dict[str, int] = {l.split('\t')[0]: int(l.split('\t')[1]) for l in open(STOPPED_TSV) if '\t' in l} if os.path.exists(STOPPED_TSV) else {}


class KnownBlocking(TypedDict):
    pattern: str  # fnmatch, over the blocking work's name
    issue: str
    site: str


class KernelProbe(TypedDict, total=False):
    """A kernel self-check in machine-end.json's `status.kernels`."""
    ok: bool
    kernel: str
    sm: int
    driver: str
    detail: str


def walk(o: JSON) -> Iterator[dict[str, JSON]]:
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


# A function renamed by a release, so its cells hold against the numbers the old name earned (xs-139: 0.3.0's generate
# is 0.2.x's shot; se-125: Klein was flux-3-klein, then flux.3).
RENAMED = {'minimax-h3/shot': 'minimax-h3/generate',
           'flux-3-klein/generate': 'flux.3-klein/generate', 'flux-3-klein/generate_turbo': 'flux.3-klein/generate_turbo',
           'flux.3/generate': 'flux.3-klein/generate', 'flux.3/generate_turbo': 'flux.3-klein/generate_turbo'}


def canonical(target: str) -> str:
    """The package function a target names, whether published (org/pkg/fn@v) or a checkout (./pkg/fn)."""
    name = re.sub(r'^(\./|[^/]+/(?=[^/]+/[^/]+$))', '', re.sub(r'@.*$', '', target))
    return RENAMED.get(name, name)


# A device without fp8 tensor cores (before sm89) serves an fp8 lane's weights at 16-bit compute (cozy-creator #2210):
# the expected path there, not a fallback.
def fp8_weight_only(o: Observation) -> bool:
    f = o.get('fields') or {}
    m = re.search(r'needs cuda\.sm(\d+)\+ and this device is cuda\.sm(\d+)', cast(str, f.get('reason') or ''))  # its reason is text
    return (o.get('name') == 'gemm.fallback' and f.get('wanted') == 'fp8' and f.get('served') in ('bf16', 'fp16')
            and m is not None and int(m.group(2)) < 89 <= int(m.group(1)))


cells = [l.rstrip('\n').split('\t') for l in open(os.path.join(out, 'cells.tsv')) if l.strip()]
summary: dict[str, Cell]
c: Cell | None
runs: dict[str, Run]
host_legs: dict[str, dict[str, int]]
cell_throttled: dict[str, str]
summary, runs, host_legs, cell_throttled = {}, {}, {}, {}
for name, target, number in cells:
    run = Run.read(os.path.join(out, name + '.json'))
    stopped = run is not None and run.status == 'canceled' and name in STOPPED
    if run is None or not (run.status == 'completed' or stopped):
        fails.append(f'{name}: run {number} {run and run.status} {run and run.reason or None}')
        continue
    if stopped and max(len(run.steps), said_steps(name)) < STOPPED[name]:
        fails.append(f'{name}: run {number} stopped after {max(len(run.steps), said_steps(name))} of the {STOPPED[name]} steps it was to run')
        continue
    if stopped:
        notes.append(f'{name}: stopped after step {max(len(run.steps), said_steps(name))}, as asked ({STOPPED[name]})')
    runs[name] = run
    # A run completes even when the test it ran failed: its own verdict is the cell's.
    if isinstance(run.result, dict) and run.result.get('passed') is False:
        fails.append(f'{name}: run {number} says passed: false: {str(run.result.get("detail"))[-400:]}')
    obs, gemm, attn = run.observations, run.gemm, run.attention
    for off in run.capabilities_off:
        fails.append(f'{name}: the Runtime turned off {off}')
    # A graph that differed from eager was caught, and is still a bug. A refusal only costs speed: check.py judges that.
    for code, why in run.safeguards.items():
        (fails if code == 'replay_mismatch' else notes).append(f'{name}: {code}: {why[0][:200]} ({len(why)})')
    for o in obs:
        text = f"{o.get('name')} {o.get('value')}"
        if fp8_weight_only(o):
            f = o['fields']
            notes.append(f'{name}: fp8 weights at {f["served"]} compute ({f.get("component")}, {f.get("sites")} sites): {f["reason"]}')
        elif any(s in text for s in ('gemm.fallback', 'decoded_float')):
            fails.append(f'{name}: {text} {o.get("fields")}')
    for fmt, val in gemm:
        # An int8 lane's linears are Cozy's int8 GEMM's; its convs Cozy's int8 conv's (cr-327). A decoded fallback fails.
        if fmt.startswith('int8') and val not in ('cozy-int8', 'cozy-conv8'):
            fails.append(f'{name}: int8 GEMM served by {val}, not cozy-int8 or cozy-conv8')
        if any(s in val for s in ('_int_mm', 'dense', 'decoded_float', 'fallback')):
            fails.append(f'{name}: GEMM {fmt} served by {val}')
    blocking: dict[str, int] = {}
    for o in obs:
        if o.get('name') == 'request_path.blocking':  # its value names the work, its `ms` field is a number
            blocking[cast(str, o['value'])] = blocking.get(cast(str, o['value']), 0) + round(float(cast(float, o['fields'].get('ms', 0))))
    s = run.steps
    legs: dict[str, int] = {}
    for m in run.measurements:
        ex = m.get('execution') or {}
        part: Literal['executor', 'construction']
        for part in ('executor', 'construction'):
            for leg in ('cuda_init', 'measure_device', 'package_import'):
                v = ((ex.get(part) or {}).get('legs_ms') or {}).get(leg)
                if v: legs[leg] = max(legs.get(leg, 0), round(v))
    host_legs[name] = legs
    vram = run.vram
    if vram:
        notes.append(f'{name} VRAM: {vram["added"] / 1024:.1f} GiB added, {vram["peak"] / 1024:.1f} GiB in use at its fullest (driver)')
    elif run.gpus:
        fails.append(f'{name}: run {run.number} has no driver VRAM reading (memory.driver): its machine\'s Engine predates it')
    # Step 1 is judged without the work of getting its weights ready (a fresh pod's cold disk, a LoRA's bake): execution time keeps it.
    reads = run.step1_read_ms
    if s and reads:
        notes.append(f'{name}: step 1 {s[0] / 1000:.1f} s, of which {reads / 1000:.1f} s readying weights (judged in execution time)')
        s = [s[0] - reads] + s[1:]
    driver_rows: list[Mapping[str, object]] = [
        cast(Mapping[str, object], row)
        for m in run.measurements
        for row in (m.get('memory') or {}).get('driver') or []
    ]
    if why_throttled := throttled_reason(driver_rows):
        cell_throttled[name] = why_throttled
        notes.append(f'{name}: WARN host_throttled ({why_throttled})')
    clocks = [float(clk) for row in driver_rows if isinstance((clk := row.get('sm_mhz_mean')), (int, float)) and not isinstance(clk, bool) and clk > 0]
    sm_mhz = run.clocks['sm_mhz'] if run.clocks and run.clocks['sm_mhz'] > 0 else (round(statistics.median(clocks)) if clocks else None)
    c = summary[name] = {'blocking': blocking, 'run': run.number, 'target': canonical(target), 'gemm': gemm, 'attention': attn, 'graphs': run.graphs,
                         'execution_ms': None if stopped else run.execution_ms, 'step1_ms': round(s[0]) if s else None, 'step1_read_ms': round(reads), 'to_step1_ms': run.to_step1_ms,
                         'vram_mb': vram and vram['added'], 'host': {leg: legs[leg] for leg in HOST_LEGS if leg in legs},
                         'steady_ms': round(sum(s[1:]) / len(s[1:])) if len(s) > 1 else None, 'sm_mhz': sm_mhz, 'stages': run.stages, 'files': list(run.outputs)}
    for i, ms, ref, what in slow_steps(canonical(target), s):
        if i == 1:
            continue  # step 1 is judged as load + step 1 against the known-good (to_step1_ms)
        fails.append(f'{name}: step {i} {ms / 1000:.1f} s vs {what} {ref / 1000:.1f} s (at most {STEP_RATIO}x + {STEP_EXTRA_MS // 1000} s)')


def image(name: str) -> Image.Image | None:
    c = summary.get(name)
    if not c or name in STOPPED: return None
    p = [f for f in c['files'] if f.endswith(('.png', '.webp', '.jpg'))]
    if not p:
        fails.append(f'{name}: no image output'); return None
    try:
        with Image.open(p[0]) as opened:
            opened.load()
            im = opened.copy()
        a = np.asarray(im.convert('RGB')).astype(float)
    except (OSError, ValueError, RuntimeError) as exc:
        fails.append(f'{name}: corrupt/unreadable image {os.path.basename(p[0])}: {exc}')
        return None
    if a.std() < 10: fails.append(f'{name}: flat image (std {a.std():.1f})')
    return im


for n in ('sdxl', 'klein', 'anima', 'sdxl-p2'):
    image(n)
# Candidate cells: any other image output must not be flat.
for n, c in summary.items():
    if n not in ('sdxl', 'klein', 'anima', 'sdxl-p2', 'qwen', 'birefnet', 'describer', 'h3', 'seedvr2') and any(f.endswith(('.png', '.webp', '.jpg')) for f in c['files']):
        image(n)
im = image('qwen')
if im is not None:
    if im.mode != 'RGBA':
        fails.append(f'qwen: {im.mode}, not RGBA')
    else:
        z = (np.asarray(im)[..., 3] == 0).mean(); notes.append(f'qwen: alpha 0 {z:.0%}')
        if z < 0.05: fails.append(f'qwen: no real transparency (alpha 0 {z:.1%})')
im = image('birefnet')  # composites the cutout onto white
if im is not None:
    white = (np.asarray(im.convert('L')) > 245).mean(); notes.append(f'birefnet: white background {white:.0%}')
    if white < 0.05: fails.append(f'birefnet: no white background ({white:.1%})')
if 'describer' in runs and 'describer' not in STOPPED:
    texts = [s for d in walk(runs['describer'].result) for v in d.values() for s in (v if isinstance(v, list) else [v])
             if isinstance(s, str) and len(s) > 20]
    if not texts: fails.append('describer: no description text')
for n, min_h, min_frames in (('h3', 700, 300), ('seedvr2', 1000, 20)):
    c = summary.get(n)
    if n in STOPPED:
        continue
    vids = [f for f in (c['files'] if c else []) if f.endswith('.mp4')]
    if c and not vids:
        fails.append(f'{n}: no video output'); continue
    if vids:
        p = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                            'stream=height,nb_read_packets', '-of', 'csv=p=0', vids[-1]], capture_output=True, text=True)
        try:
            if p.returncode != 0:
                raise ValueError(p.stderr.strip() or f'exit {p.returncode}')
            h, fr = (int(x) for x in p.stdout.strip().split(',')[:2])
        except ValueError as exc:
            fails.append(f'{n}: corrupt/unreadable video {os.path.basename(vids[-1])}: {exc}')
        else:
            notes.append(f'{n}: {h}p, {fr} frames')
            if h < min_h or fr < min_frames: fails.append(f'{n}: video {h}p, {fr} frames')
a, b = summary.get('sdxl'), summary.get('sdxl-p2')
if a and b:
    if not b['gemm'] and not b['attention']:
        fails.append('sdxl-p2: no kernel observations (memoized or not executed)')
    elif (a['gemm'], a['attention']) != (b['gemm'], b['attention']):
        fails.append(f'sdxl-p2: second executor serves {b["gemm"]} / {b["attention"]}, first {a["gemm"]} / {a["attention"]}')

# Against the last known-good numbers.


def against(mine: int | None, theirs: int | None) -> str:
    return f'{mine} ms vs {theirs} ms ({(mine - theirs) / theirs:+.1%})' if mine and theirs else 'not measured'


def _obj(v: JSON) -> dict[str, JSON]:
    return v if isinstance(v, dict) else {}


def _arr(v: JSON) -> list[JSON]:
    return v if isinstance(v, list) else []


def _num(v: JSON) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def derived_use(run_record: RunRecord) -> tuple[int, int, bool]:
    """A record's LoRA bake blocks and derived bytes filled, over its own and its calls' GPUs, and whether the call memo
    answered it. Read as plain JSON: any Runtime's measurements."""
    record = cast(dict[str, JSON], run_record)
    found = [_obj(record.get('measurements'))] + [_obj(_obj(c).get('measurements')) for c in _arr(record.get('calls'))]
    stats = [_obj(_obj(v).get('stats')) for m in found for v in _arr(_obj(_obj(m.get('memory')).get('stats')).get('varena'))]
    bake = sum(_num(_obj(_obj(s.get('moved')).get('bake')).get('blocks')) for s in stats)
    derived = sum(_num(_obj(_obj(s.get('moved')).get('derived')).get('bytes')) for s in stats)
    calls = _arr(record.get('calls'))
    memoized = _obj(record.get('memo')).get('memoized') is True or any(_obj(c).get('memoized') is True for c in calls)
    return bake, derived, memoized


# The -ab hooks' pairs: a cell and the same request and seed on the release (or the base), on the same
# pod. A pair the call memo answered, or whose cold cell (`-0`, an arm's first request) read derived pages it did not make,
# is no comparison: the -ab hooks' arms start from a cold pod, and such a record says that start failed (44006261838).
for name in [n for n in summary if n.endswith(('-released', '-released-again'))]:
    mine = name.replace('-released', '', 1)
    if mine not in summary:
        continue
    why = []
    for n in (mine, name):
        bake, derived, memoized = derived_use(runs[n].record)
        if memoized:
            why.append(f'the call memo answered {n}')
        if mine.endswith('-0') and derived and not bake:
            why.append(f'cold {n} read {derived / 1e9:.1f} GB of derived pages it did not make')
    if why:
        fails.append(f'{mine} vs {name}: not comparable: {"; ".join(why)}')
        continue
    a, b = summary[mine], summary[name]
    digests = [sorted(o.get('sha256', '') for o in runs[n].record.get('output') or []) for n in (mine, name)]
    notes.append(f'{mine} vs the release ({name}): execution {against(a["execution_ms"], b["execution_ms"])}, steady'
                 f' {against(a["steady_ms"], b["steady_ms"])}, output {"identical" if digests[0] == digests[1] else "differs"}')

base: Baseline = json.load(open(BASE)) if os.path.exists(BASE) else {'sku': sku, 'cells': {}}
known: list[KnownBlocking] = json.load(open(KNOWN_BLOCKING)) if os.path.exists(KNOWN_BLOCKING) else []
mid: Callable[[list[float]], float] = lambda xs: float(statistics.median(xs))
known_good: Callable[[str, Cell], list[Good]] = lambda name, c: [
    g for g in base['cells'].get(name, {}).get('good', [])
    if canonical(g['target']) == c['target'] and not g.get('throttled')
]
# Suite bench's own cells are judged by bench.check() with multi-warm-run medians and bench-table.md;
# skip duplicate per-cell timing comparisons here to avoid double judging.
bench_owned: set[str] = set()
if 'bench' in SUITES and os.path.exists(os.path.join(out, 'bench.tsv')):
    for bline in open(os.path.join(out, 'bench.tsv')):
        parts = bline.rstrip('\n').split('\t')
        if len(parts) >= 3:
            bench_owned.add(parts[2])
slow: list[str] = []
for leg in HOST_LEGS:
    pairs: list[tuple[int, float]] = []  # (this run's, rolling median of clean known-good)
    for name, c in summary.items():
        recent = known_good(name, c)[-ROLLING_WINDOW:]
        vals = [g['host'][leg] for g in recent if (g.get('host') or {}).get(leg, 0) >= HOST_FLOOR_MS]
        if vals and c['host'].get(leg, 0) >= HOST_FLOOR_MS:
            pairs.append((c['host'][leg], float(statistics.median(vals))))
    if not pairs:
        continue
    ratio = mid([now / good for now, good in pairs])
    notes.append(f'host {leg}: median {mid([float(p[0]) for p in pairs]) / 1000:.1f} s vs known-good {mid([p[1] for p in pairs]) / 1000:.1f} s,'
                 f' {ratio:.1f}x over {len(pairs)} cells')
    if ratio >= SLOW_HOST:
        slow.append(f'{leg} {ratio:.1f}x')
if slow:
    notes.append(f'WARN slow host (inconclusive): {" and ".join(slow)} its cells\' known-good: timing regressions reported as WARN, not FAIL')
for name, c in summary.items():
    good = known_good(name, c)
    before = good[-1].get('blocking', {}) if good else {}
    for work, ms in sorted(c['blocking'].items()):
        site = next((k for k in known if fnmatch.fnmatch(work, k['pattern'])), None)
        if site is None:
            fails.append(f'{name}: NEW request-path blocking: {work} {ms / 1000:.1f} s')
        elif work in before and ms > before[work] * (1 + BLOCKING_SLACK) + 1000:
            fails.append(f'{name}: known blocking {work} grew {before[work] / 1000:.1f} -> {ms / 1000:.1f} s ({site["issue"]})')
        else:
            notes.append(f'{name}: known blocking {work} {ms / 1000:.1f} s ({site["issue"]}, {site["site"]})')
for name, c in summary.items():
    if name in bench_owned:
        continue
    good = known_good(name, c)
    if not good:
        notes.append(f'{name}: no known-good numbers for {c["target"]} on {sku}: this run starts them'); continue
    last = good[-1]
    if (last['gemm'], last['attention']) != (c['gemm'], c['attention']):
        fails.append(f'{name}: kernels {last["gemm"]} / {last["attention"]} -> {c["gemm"]} / {c["attention"]}')
    if last.get('graphs') == 'native' and c['graphs'] == 'eager':
        fails.append(f'{name}: CUDA graphs native -> eager (its denoise ran no captured step)')
    recent = good[-ROLLING_WINDOW:]
    base_clocks = [float(gm) for g in recent if (gm := g.get('sm_mhz')) is not None and gm > 0]
    base_mhz = float(statistics.median(base_clocks)) if base_clocks else None
    c_sm = c.get('sm_mhz')
    cand_mhz = float(c_sm) if c_sm is not None and c_sm > 0 else None
    host_warn = (
        (f'slow host: {" and ".join(slow)}' if slow else '')
        + ('; ' if slow and name in cell_throttled else '')
        + (f'host_throttled: {cell_throttled[name]}' if name in cell_throttled else '')
    )
    base_stages = extract_stages(cast(Mapping[str, object], last))
    cand_stages = c.get('stages') or {}
    stage_diff = format_stage_diff(base_stages, cand_stages)
    for k, bar in METRIC_BAR.items():
        metric_vals = [float(cast(int, g[k])) for g in recent if g.get(k) is not None]
        if c.get(k) is None:
            continue
        if not metric_vals:
            notes.append(f'{name}: no known-good {k} for {c["target"]} on {sku}: this run starts it'); continue
        metric_val = float(cast(int, c[k]))
        j = judge_metric(
            metric_val,
            metric_vals,
            cand_mhz=cand_mhz,
            base_mhz=base_mhz,
            clock_scalable=(k == 'steady_ms'),
            bar=bar,
            floor=float(FLOOR[k]),
            pod_sd_override=0.0 if k == 'vram_mb' else None,
        )
        hard_regressed = (
            k in ('steady_ms', 'execution_ms')
            and j.calibrated > 1.0 + MAX_WARM_REGRESSION_PCT
            and (metric_val - j.base_median) > float(FLOOR[k])
        )
        unit, div = ('GiB', 1024) if k == 'vram_mb' else ('s', 1000)
        eff_limit = min(j.limit, MAX_WARM_REGRESSION_PCT) if hard_regressed else j.limit
        limit_val = max(j.base_median * (1.0 + eff_limit), j.base_median + FLOOR[k])
        scale_note = f', clock-cal {j.calibrated:.2f}x' if j.scaled else ''
        line = (f'{name} {k.rsplit("_", 1)[0]}: {metric_val / div:.1f} {unit} vs median {j.base_median / div:.1f} {unit} '
                f'(n={j.n_base}, raw {j.raw:.2f}x{scale_note}, limit {limit_val / div:.1f} {unit} / +{eff_limit:.0%})')
        if (j.regressed or hard_regressed) and stage_diff and k in ('steady_ms', 'execution_ms'):
            line += f' [{stage_diff}]'
        if j.regressed or hard_regressed:
            if k != 'vram_mb' and host_warn:
                warn_line = f'WARN (inconclusive, {host_warn}): {line}'
                notes.append(warn_line)
                inconclusive.append(warn_line)
            else:
                fails.append(line)
        else:
            notes.append(line)

failing: KnownFailing
for failing in (json.load(open(KNOWN_FAILING)) if os.path.exists(KNOWN_FAILING) else []):
    if failing['sku'] in (sku, '*'):
        parked, parked_why = ', '.join(failing.get('cells') or [failing.get('cell', '?')]), failing.get('what', '')
        notes.append(f"known failing, not run: {parked} ({failing['issue']}{': ' + parked_why if parked_why else ''})")
# Cells --skip-unchanged did not run: their last PASS on this SKU asked the same of the same versions (ledger.py skip).
for kept in open(os.path.join(out, 'skipped.tsv')) if os.path.exists(os.path.join(out, 'skipped.tsv')) else []:
    skipped = (kept.rstrip('\n').split('\t') + ['', ''])[:3]
    notes.append(f'{skipped[0]}: skipped, unchanged since {skipped[2]}')
# The host: a slow driver makes every first pass slow and must read as the host, not the code (lead 10-23).
for leg in ('cuda_init', 'measure_device'):
    vals = [l[leg] for l in host_legs.values() if leg in l]
    if vals:
        notes.append(f'host {leg}: median {sorted(vals)[len(vals) // 2] / 1000:.1f} s, max {max(vals) / 1000:.1f} s over {len(vals)} executors')
# A GPU fault, or a kernel self-check that crashed its process, fails the gate even when every cell passed: a group walked
# into a faulting kernel on corteo with only the machine's record saying so. The machine's own log and record, kept by end_it.
LOG = os.path.join(out, 'machine-engine.log')
# The page faults tool_guard reports it caused, on purpose and off every run, are the only ones forgiven.
SUMMARY = os.path.join(out, 'faults', 'out', 'summary.txt')
meant = sum(len(json.loads(l)['xids']) for l in open(SUMMARY) if json.loads(l)['cell'] == 'tool_guard') if os.path.exists(SUMMARY) else 0
for line in (l for l in open(LOG, errors='replace') if re.search(r'GPU \d+ (reported Xid|was lost).*: failing', l)) if os.path.exists(LOG) else ():
    if meant and 'Xid 31' in line:
        meant -= 1
    else:
        fails.append(f'gpu fault: {line.strip()[:200]}')
END = os.path.join(out, 'machine-end.json')
kernel: KernelProbe
for kernel in (json.load(open(END)).get('status', {}).get('kernels', []) if os.path.getsize(END) else []) if os.path.exists(END) else []:
    if not kernel.get('ok'):
        fails.append(f"kernel probe crashed: {kernel.get('kernel')} sm{kernel.get('sm')} driver {kernel.get('driver')}: {kernel.get('detail', '')[:160]}")
gate: Gate = {'out': out, 'sku': sku, 'summary': summary, 'runs': runs, 'baseline': base}
# CLI-behaviour checks a cells/*.sh recorded with gate.sh's `expect` (expect.tsv: check, PASS|FAIL|SKIP, what happened).
EXPECT = os.path.join(out, 'expect.tsv')
for row in (l.rstrip('\n').split('\t') + [''] for l in open(EXPECT)) if os.path.exists(EXPECT) else []:
    (notes if row[1] in ('PASS', 'SKIP') else fails).append(f'{row[0]}: {row[1]} {row[2]}'.rstrip())
for check in CHECKS:
    found, noted = check(gate)
    fails += found; notes += noted
for n in notes: print('note', n)
for line in fails: print('FAIL', line)
print('SUITES', ','.join(SUITES) or 'none')
print('VERDICT', 'FAIL' if fails else 'PASS', f'({len(cells)} cells)', '' if not fails or not accept else '(accepted by the lead)',
      f'(warn: {len(inconclusive)} inconclusive timing check(s) on slow/throttled host)' if inconclusive and not fails else
      f'(slow host: {" and ".join(slow)})' if slow and fails else '')
if not fails or accept:
    label = open(os.path.join(out, 'label')).read().strip() if os.path.exists(os.path.join(out, 'label')) else 'unlabelled'
    recorded_any = False
    for name, c in summary.items():
        if name in bench_owned:
            continue
        if slow or name in cell_throttled:
            print('note', f'{name}: not recorded in baseline ({"slow host" if slow else "host_throttled"})')
            continue
        entry: Good = {'run': c['run'], 'target': c['target'], 'gemm': c['gemm'], 'attention': c['attention'], 'graphs': c['graphs'],
                       'execution_ms': c['execution_ms'], 'step1_ms': c['step1_ms'], 'to_step1_ms': c['to_step1_ms'],
                       'steady_ms': c['steady_ms'], 'vram_mb': c['vram_mb'], 'sm_mhz': c.get('sm_mhz'),
                       'status': 'completed', 'blocking': c['blocking'], 'host': c['host']}
        if stages := c.get('stages'):
            entry['stages'] = stages
        entry.update({'label': label, 'at': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())})
        base['cells'].setdefault(name, {'good': []})['good'].append(entry)
        recorded_any = True
    if recorded_any or not os.path.exists(BASE):
        json.dump(base, open(BASE, 'w'), indent=1)
        print('recorded', BASE)
sys.exit(1 if fails else 0)
