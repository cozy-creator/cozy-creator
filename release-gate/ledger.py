#!/usr/bin/env python3
"""The benchmark ledger (tracker design/benchmark-ledger.md, xs-211): one row per timed request, append-only in the private
tracker as `benchmarks/<sku>/<YYYY-MM>.jsonl`, so a new version is compared with what is recorded instead of re-running the old.

    ledger.py rows <dir> [--source gate|bench|session:<script>] [--sku SKU] [--packages DIR] [--cap CAP] [--flaw CELL=FLAW]   to stdout
    ledger.py append <rows.jsonl>            one commit to the tracker; a push race fetches the new tip and appends again
    ledger.py snapshot <dir>                 copy `benchmarks/` to a read-only local directory (no credentials kept)
    ledger.py backfill <artifact id>         a run's ledger.jsonl that could not be pushed (no key, or the push kept racing)
    ledger.py query --sku SKU [--target PKG/FN]
    ledger.py compare <rows.jsonl> [--against runtime=0.46.0]   each row against the newest comparable recorded row
    ledger.py seconds --sku SKU [--establish] <gate dir> <cell>...   a suite's time row: its cells against the SKU's fastest figure
    ledger.py throttled <record.json>...     a line for each run whose GPU was held back (its times aren't its card's)
    ledger.py ask [--stop N] [--harness DIGEST] <target> <args>   a gate cell's request, its files by content (gate.sh `cell`)
    ledger.py skip <gate dir> <rows.jsonl> <cell> <target> <ask> [--packages DIR]   SKIP and the row it stands on, or why it runs
    ledger.py fetch <artifact id> <dir> [GLOB ...]             an artifact's small files, read by HTTP ranges (for seeding)

`<dir>` is a gate's or a session's output: every `<name>.json` run record (ab.sh's states.tsv gives its cells' state). Each
field has a reader: `compare` (workload, state, phases, host), `skip` (versions, request) or the report (memory, outcome)."""
from __future__ import annotations

import argparse, atexit, datetime, fcntl, fnmatch, hashlib, io, json, os, re, shutil, statistics, subprocess, sys, tempfile, time, urllib.error, urllib.request, zipfile
from collections.abc import Iterator, Mapping
from typing import TypeAlias, cast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perf_judge  # noqa: E402

JSON: TypeAlias = str | int | float | bool | None | list['JSON'] | dict[str, 'JSON']

NOISE = perf_judge.BAR  # unified 5% bar (perf_judge.py)
HOST_BOUND = ('start_s', 'construct_s', 'load_s')  # the execution's disk, host CPU and H2D-link phases
Row = dict[str, JSON]


def obj(v: JSON) -> dict[str, JSON]:
    return v if isinstance(v, dict) else {}


def arr(v: JSON) -> list[JSON]:
    return v if isinstance(v, list) else []


def num(v: JSON) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def text(v: JSON) -> str | None:
    return v if isinstance(v, str) else None


def load(path: str) -> JSON:
    try:
        with open(path) as f:
            return cast(JSON, json.load(f))
    except (OSError, ValueError):
        return None


def measurements(rec: dict[str, JSON]) -> list[dict[str, JSON]]:
    """The run's own measurements, then each call's (H3's are in its calls)."""
    return [m for m in [obj(rec.get('measurements'))] + [obj(obj(c).get('measurements')) for c in arr(rec.get('calls'))] if m]


# A GPU busy LOADED_MS or more in a run and held back for heat, or at a power limit its host set, more than HOT of that: the
# machine's own "slowed down" (platform::gpu's LOADED_MS and HOT_SHARE, Calcifer's slow.rs). Not `throttled_share`: that counts
# every driver limit, and a healthy card at full load sits at its own rated power cap (every rtx-3090 host on record reads
# 0.45-0.99 there).
LOADED_MS, HOT = perf_judge.LOADED_MS, perf_judge.HOT_SHARE


def throttled(rec: dict[str, JSON]) -> str:
    """Why this run's times aren't its card's: each loaded GPU that was held back, or '' when none was."""
    driver_rows: list[Mapping[str, object]] = [
        cast(Mapping[str, object], obj(x))
        for m in measurements(rec)
        for x in arr(obj(m.get('memory')).get('driver'))
    ]
    return perf_judge.throttled_reason(driver_rows)


def phases(rec: dict[str, JSON]) -> dict[str, JSON]:
    """Seconds by phase from the record's report (its stages partition the execution: a `x / loading y` stage is carved out
    of x), plus the denoise steps and the LoRA bake. `compare` splits them into host-bound and GPU-bound."""
    p: dict[str, float] = {}
    loads: dict[str, float] = {}
    stages: dict[str, float] = {}
    for m in arr(obj(rec.get('report')).get('measured')):
        for s in (obj(x) for x in arr(obj(m).get('stages'))):
            name, sec = str(s.get('name') or ''), (num(s.get('ms')) or 0) / 1000
            if name.startswith('host · '):
                continue  # a host-side span inside the stages, not a stage of its own
            if ' / loading ' in name or name.startswith('loading '):
                part = name.rsplit('loading ', 1)[1]
                loads[part] = loads.get(part, 0) + sec
                k = 'load_s'
            else:
                k = {'executor start': 'start_s', 'construction': 'construct_s', 'unaccounted': 'other_s'}.get(name, 'compute_s')
                if k == 'compute_s':
                    stages[name] = stages.get(name, 0) + sec
            p[k] = p.get(k, 0) + sec
    steps: list[float] = []
    for m in measurements(rec):
        for k, v in obj(obj(m.get('attribution')).get('steps')).items():
            series = [x for x in (num(s) for s in arr(obj(obj(v).get('device')).get('series'))) if x is not None]
            if len(series) > len(steps) and not k.startswith(('decode', 'encode')):  # the denoise (or refine) loop
                steps = series
        for v in arr(obj(obj(m.get('memory')).get('stats')).get('varena')):
            bake = obj(obj(obj(obj(v).get('stats')).get('moved')).get('bake'))
            if ns := num(bake.get('device_ns')):
                p['bake_s'] = p.get('bake_s', 0) + ns / 1e9
    out: dict[str, JSON] = {k: round(v, 3) for k, v in p.items()}
    if loads:
        out['loads'] = {k: round(v, 3) for k, v in loads.items()}
    if stages:
        out['stages'] = {k: round(v, 3) for k, v in stages.items()}
    if steps:
        # A track's first entry is its warm-up mark (0 ms): step 1 is the first real step.
        real = steps[1:] if len(steps) > 1 and steps[0] <= 0 else steps
        out['steps'] = len(real)
        out['step1_s'] = round(real[0] / 1000, 3)
        if len(real) > 1:
            out['steady_s'] = round(sorted(real[1:])[len(real[1:]) // 2] / 1000, 3)
    if (e := num(rec.get('execution_ms'))) is not None:
        out['execution_s'] = round(e / 1000, 3)
    a, b = num(rec.get('created_at_ms')), num(rec.get('settled_at_ms'))
    if a and b:
        out['total_s'] = round((b - a) / 1000, 3)
    return out


def state(rec: dict[str, JSON]) -> dict[str, JSON]:
    """What the request found and left: LoRA bake blocks, derived bytes filled, persisted pages, the call memo."""
    stats = [obj(obj(v).get('stats')) for m in measurements(rec) for v in arr(obj(obj(m.get('memory')).get('stats')).get('varena'))]
    moved = [obj(s.get('moved')) for s in stats]
    return {'bake_blocks': int(sum(num(obj(m.get('bake')).get('blocks')) or 0 for m in moved)),
            'derived_bytes': int(sum(num(obj(m.get('derived')).get('bytes')) or 0 for m in moved)),
            'persisted': int(max([num(obj(s.get('baked_pages')).get('persisted')) or 0 for s in stats] or [0])),
            'memoized': obj(rec.get('memo')).get('memoized') is True or any(obj(c).get('memoized') is True for c in arr(rec.get('calls')))}


def host(rec: dict[str, JSON], machine: dict[str, JSON]) -> dict[str, JSON]:
    """The host fingerprint `compare` calibrates by: where it ran, the machine's measured link rates, the GPU's clocks and power."""
    rental = obj(machine.get('rental'))
    h: dict[str, JSON] = {'provider': rental.get('provider'), 'datacenter': rental.get('datacenter'),
                          'machine': text(machine.get('fingerprint')), 'gpu_name': rec.get('gpu')}
    gpus = arr(obj(machine.get('status')).get('gpus'))
    if gpus:
        h['driver'] = obj(gpus[0]).get('driver')
    for m in measurements(rec):
        for v in arr(obj(obj(m.get('memory')).get('stats')).get('varena')):
            ceiling = obj(obj(v).get('ceiling'))
            h['h2d_gbps'] = h.get('h2d_gbps') or num(ceiling.get('h2d_gbps'))
            h['disk_gbps'] = h.get('disk_gbps') or num(ceiling.get('disk_gbps'))
        for d in arr(obj(m.get('memory')).get('driver')):
            for k in ('sm_mhz_mean', 'sm_mhz_limit', 'power_max_w', 'throttled_share'):
                h[k] = h.get(k) or obj(d).get(k)
    return {k: v for k, v in h.items() if v is not None}


def versions(rec: dict[str, JSON], package: str, built: dict[str, JSON]) -> dict[str, JSON]:
    """The skip key's parts: the machine's software (and the candidate's wheel digests, which a dev build's version string
    does not name), the package's code, each model's release, manifest and lane, the attention table and the kernels picked."""
    v: dict[str, JSON] = {}
    for m in measurements(rec):
        for k in ('engine', 'strassen', 'runtime', 'tensorfs'):
            v.setdefault(k, obj(m.get('software')).get(k))
    target = text(rec.get('target')) or ''
    v['package'] = target.split('@', 1)[1] if '@' in target else package
    v.update({k: x for k, x in built.items() if x})
    models: dict[str, JSON] = {}
    gemm: set[str] = set()
    attention: set[str] = set()
    for m in measurements(rec):
        for x in arr(m.get('models')):
            o = obj(x)
            models[str(o.get('slot'))] = {k: o.get(k) for k in ('repository', 'release', 'manifest', 'lane')}
        for o in (obj(x) for x in arr(m.get('observations'))):
            if o.get('name') == 'gemm.selected' and isinstance(o.get('value'), str):
                gemm.add(str(o['value']))
            if o.get('name') == 'attention.selected' and isinstance(o.get('value'), str):
                attention.add(str(o['value']))
    picked: dict[str, JSON] = {'gemm': list[JSON](sorted(gemm)), 'attention': list[JSON](sorted(attention))}
    v['models'], v['kernels'] = models, picked
    return v


# The request's units: what an estimate scales a row's time by.
UNITS = ('width', 'height', 'megapixels', 'aspect_ratio', 'resolution', 'to', 'steps', 'frames', 'fps', 'turbo')


def defaults(d: str, package: str, function: str) -> dict[str, JSON]:
    """The function's own defaults, from the interface the gate described it by (interfaces.sh --out, <d>/interfaces/)."""
    doc = obj(load(os.path.join(d, 'interfaces', f'{package}.json')))
    entry = next((obj(e) for e in arr(doc.get('entrypoints')) if obj(e).get('name') == function), {})
    out = {text(obj(f).get('name')): obj(f).get('default') for f in arr(obj(entry.get('request')).get('fields')) if 'default' in obj(f)}
    out.update({k.split('/', 1)[1]: v for k, v in obj(obj(entry.get('invocable')).get('defaults')).items() if k.startswith('request/')})
    return {k: v for k, v in out.items() if k and v is not None}


def workload(rec: dict[str, JSON], cap: str | None, d: str | None = None) -> dict[str, JSON]:
    """What was asked: the function, the request without its seed (a digest), the seed, its shape (every unit, the function's
    defaults filling what the request left out), the GPUs and VRAM cap."""
    target = (text(rec.get('target')) or '').split('@', 1)[0]
    parts = [p for p in target.split('/') if p not in ('local', '_', '.')]
    req = obj(rec.get('request'))
    inp = dict(obj(req.get('input')))
    seed = inp.pop('seed', req.get('seed'))
    package, function = (parts[-2] if len(parts) >= 2 else target), (parts[-1] if parts else '')
    told = {**(defaults(d, package, function) if d else {}), **inp}
    shape: dict[str, JSON] = {k: told[k] for k in UNITS if told.get(k) is not None}
    seconds = sum(num(obj(b).get('duration')) or 0 for b in arr(told.get('beats'))) or num(told.get('duration')) or num(told.get('duration_s'))
    if seconds:
        shape['seconds'] = seconds
    degree = max([num(obj(m.get('execution')).get('degree')) or 1 for m in measurements(rec)] or [1])

    def form(v: JSON) -> JSON:
        # The request with its words and boxes blanked: a gate draws its prompts and references per run, and the times of
        # two requests of one form compare (a word or enum without spaces, such as 16:9 or int8, is kept).
        if isinstance(v, dict):
            return {k: form(x) for k, x in v.items()}
        if isinstance(v, list):
            return [form(x) for x in v]
        return '·' if isinstance(v, str) and (' ' in v or '\n' in v or v.startswith('<')) else v
    return {'package': package, 'function': function, 'seed': seed,
            'request': 'sha256:' + hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()[:32],
            'form': 'sha256:' + hashlib.sha256(json.dumps(form(inp), sort_keys=True).encode()).hexdigest()[:32],
            'shape': shape, 'gpus': int(degree), 'cap': cap}


def tree(packages: str | None, commit: str | None, package: str) -> str:
    """The package's code: its directory's git tree at the commit it ran from (`local@<commit>` without a checkout to read)."""
    if not commit:
        return 'local'
    # A session's PACKAGES holds one checkout per packages_ref, each with only its own commit.
    dirs = [packages] + sorted(os.path.join(packages, d) for d in os.listdir(packages)) if packages and os.path.isdir(packages) else []
    for d in dirs:
        r = subprocess.run(['git', '-C', d, 'rev-parse', '-q', '--verify', f'{commit}:{package}'], capture_output=True, text=True)
        if r.returncode == 0:
            return 'tree:' + r.stdout.strip()
    return f'local@{commit}'


def built(d: str) -> dict[str, JSON]:
    """A gate's versions known before its first cell: the candidate digests (`cozy`, `strassen`/`executor`), attention table,
    the software reported by the machine and the held model releases. Legacy `runtime`/`tensorfs` keys are read if present."""
    cand = obj(load(os.path.join(d, 'candidate.json')))
    b: dict[str, JSON] = {f'{k}_sha256': cand.get(f'{k}_sha256') for k in ('cozy', 'strassen', 'executor', 'runtime', 'tensorfs')}
    if os.path.exists(os.path.join(d, 'attention-table.json')):
        b['attention_table'] = 'sha256:' + hashlib.sha256(open(os.path.join(d, 'attention-table.json'), 'rb').read()).hexdigest()[:32]
    b['machine'] = obj(load(os.path.join(d, 'reported.json'))) or None
    b['held'] = arr(cand.get('models')) or None
    return b


def verdicts(d: str, names: list[str]) -> dict[str, JSON]:
    """Each cell's verdict from analyze.py's verdict.txt: FAIL when a FAIL line names it, first (the longest cell name the line
    starts with, as `h3-1080p-av:` does) or as a word of it (`pixels klein:`). A line that names no cell is the machine's or
    another check's, not a cell's. None before a verdict."""
    said = open(os.path.join(d, 'verdict.txt'), errors='replace').read().splitlines() if os.path.exists(os.path.join(d, 'verdict.txt')) else []
    if not any(l.startswith('VERDICT ') for l in said):
        return {}
    failed: set[str] = set()
    for line in (l[5:] for l in said if l.startswith('FAIL ')):
        first = [n for n in names if line.startswith(n) and line[len(n):len(n) + 1] in ('', ':', ' ', '-')]
        failed |= {max(first, key=len)} if first else {n for n in names if re.search(rf'(?:^|\s){re.escape(n)}(?=[:\s]|$)', line)}
    return {n: 'FAIL' if n in failed else 'PASS' for n in names}


def rows(d: str, source: str, run: str | None, packages: str | None, cap: str | None, flaws: dict[str, list[str]],
         sku: str | None = None) -> Iterator[Row]:
    """Each package run record in `d` (a session's or a gate's directory), as ledger rows. A cell's state is ab.sh's
    states.tsv when there is one; otherwise the rental was fresh and a function's first request is `cold`, the rest `warm`."""
    def file(name: str) -> str:
        return os.path.join(d, name)
    machines = [obj(load(file(n))) for n in ('show.json', 'machine-end.json') if os.path.exists(file(n))]
    machines = [obj(m.get('machine')) or m for m in machines]
    by_name = {text(m.get('name')): m for m in machines}
    cand = obj(load(file('candidate.json')))
    gate = built(d)
    temps: dict[str, list[str]] = {}
    if os.path.exists(file('states.tsv')):
        for line in open(file('states.tsv')).read().splitlines()[1:]:
            temps[line.split('\t')[0]] = line.split('\t')
    commits: dict[str, str] = {}
    caps: dict[str, str] = {}
    if os.path.exists(file('results.txt')):
        said = open(file('results.txt'), errors='replace').read()
        commits = {m[0]: m[1] for m in re.findall(r'^\S+ cell ([\w.-]+): ([0-9a-f]{7,40}) \./', said, re.M)}
        caps = {m[0]: m[1] for m in re.findall(r'^\S+ cell ([\w.-]+): caps VRAM at (\S+)', said, re.M)}
    def arm(name: str) -> str:
        # ab.sh's arm: states.tsv's, or before it (#3652) the cell name's `<arm>-<cell>`. Its cap is said at its first cell.
        return temps[name][1] if name in temps else name.rsplit('-', 1)[0] if caps else ''
    arm_caps = {arm(c): v for c, v in caps.items()}
    order: list[tuple[str, str]] = []
    if os.path.exists(file('cells.tsv')):
        order = [(f[0], f[1]) for f in (l.rstrip('\n').split('\t') for l in open(file('cells.tsv'))) if len(f) > 1]
    else:
        order = sorted(((n[:-5], '') for n in os.listdir(d) if n.endswith('.json')),
                       key=lambda c: num(obj(load(file(c[0] + '.json'))).get('created_at_ms')) or 0)
    asks = dict(l.rstrip('\n').split('\t')[:2] for l in open(file('asks.tsv')) if '\t' in l) if os.path.exists(file('asks.tsv')) else {}
    verdict = verdicts(d, [n for n, _ in order])
    seen: set[str] = set()
    for name, target in order:
        rec = obj(load(file(name + '.json')))
        if not rec or 'number' not in rec or target.startswith('/') or name.endswith(('-weights', '-weights-off')):
            continue  # not a run record, or a suite's own driver (kernels, gemm) rather than a package's function
        w = workload(rec, caps.get(name) or arm_caps.get(arm(name)) or cap, d)
        w['ask'] = asks.get(name)
        st = state(rec)
        fn = f"{arm(name)} {w['package']}/{w['function']}"
        t = temps.get(name)
        st['temperature'] = t[2] if t else ('warm' if fn in seen else 'cold')
        # What `cold` started from: ab.sh resets derived state and drops the page cache per arm (#3652; `none` before it); a
        # gate's rental starts with neither, but a function's weights were just downloaded, so they are in the page cache.
        st['reset'] = 'arm' if t else 'fresh-rental' if not caps else 'none'
        seen.add(fn)
        if t and len(t) > 8:
            st['fetched_weights'] = t[8] == 'true'
        ph = phases(rec)
        wt = obj(load(file(name + '-weights.json')))  # gate.sh `ahead`: a warm to `downloaded` before the function's first call
        if (a := num(wt.get('created_at_ms'))) and (b := num(wt.get('settled_at_ms'))):
            ph['download_s'] = round((b - a) / 1000, 3)
        peaks = [num(obj(x).get('peak_bytes')) or 0 for m in measurements(rec) for x in arr(obj(m.get('memory')).get('driver'))]
        procs = [num(obj(m.get('memory')).get('peak_allocated_bytes')) or 0 for m in measurements(rec)]
        # varena's measure of each process's bytes outside its books (context, modules, local memory), NVML's.
        books = [num(obj(obj(obj(v).get('stats')).get('weight_residency')).get('out_of_books_bytes')) or 0
                 for m in measurements(rec) for v in arr(obj(obj(m.get('memory')).get('stats')).get('varena'))]
        machine = by_name.get(text(rec.get('machine'))) or (machines[0] if machines else {})
        at = num(rec.get('created_at_ms'))
        pkg_ref = commits.get(name) or text(cand.get('packages_ref'))
        pkg_ver = tree(packages, pkg_ref, pkgdir(target) or str(w['package'])) if (pkgdir(target) or packages or pkg_ref) else f'builtin:{w["package"]}'
        yield {
            'v': 1, 'id': f'{source}:{run}:{name}:{rec.get("number")}',
            'at': datetime.datetime.fromtimestamp(at / 1000, datetime.UTC).strftime('%Y-%m-%dT%H:%M:%SZ') if at else None,
            'source': {'kind': source, 'run': run, 'cell': name, 'record': rec.get('number')},
            'sku': sku or text(obj(machine.get('rental')).get('sku')) or re.sub(r'^(nvidia )?(geforce )?', '', str(rec.get('gpu') or '').lower()).replace(' ', '-'),
            'workload': w, 'versions': versions(rec, pkg_ver, gate),
            'state': st, 'phases': ph,
            'memory': {'peak_vram_gib': round(max(peaks or [0]) / 2**30, 2), 'peak_allocated_gib': round(max(procs or [0]) / 2**30, 2),
                       'out_of_books_bytes': int(max(books or [0]))},
            'host': host(rec, machine),
            'outcome': {'status': rec.get('status'), 'verdict': verdict.get(name),
                        'output': [obj(o).get('sha256') for o in arr(rec.get('output')) if obj(o).get('sha256')]},
            'flaws': list[JSON](flaws.get(name, []) + flaws.get('*', []) + (['host_throttled'] if throttled(rec) else []))}


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


# The tracker side: a shallow, sparse clone of `benchmarks/` in a cache of its own (never a shared checkout), one writer at a
# time. CI pushes with the TRACKER_LEDGER_KEY deploy key; a person's own machine with their git credentials.
def git(cwd: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, GIT_AUTHOR_NAME='Paul Fidika', GIT_AUTHOR_EMAIL='paul@fidika.com',
               GIT_COMMITTER_NAME='Paul Fidika', GIT_COMMITTER_EMAIL='paul@fidika.com', GIT_TERMINAL_PROMPT='0')
    if key := os.environ.get('TRACKER_LEDGER_KEY'):
        path = os.path.join(tempfile.gettempdir(), f'ledger-key-{os.getpid()}')
        if not os.path.exists(path):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.write(fd, (key.strip() + '\n').encode())
            os.close(fd)
            atexit.register(_unlink_quietly, path)
        env['GIT_SSH_COMMAND'] = f'ssh -i {path} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new'
    return subprocess.run(['git', '-C', cwd, *args], capture_output=True, text=True, env=env)


def repo_url(repo: str | None) -> str:
    return repo or os.environ.get('LEDGER_REPO') or ('git@github.com:cozy-creator/tracker.git' if os.environ.get('TRACKER_LEDGER_KEY')
                                                     else 'https://github.com/cozy-creator/tracker.git')


def checkout(repo: str) -> str:
    """The cache at the tracker's current master (it never holds a commit of its own between writes)."""
    cache = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'cozy-ledger',
                         hashlib.sha256(repo.encode()).hexdigest()[:12])
    if not os.path.isdir(os.path.join(cache, '.git')):
        os.makedirs(cache, exist_ok=True)
        git(cache, 'init', '-q')
        git(cache, 'remote', 'add', 'origin', repo)
        git(cache, 'config', 'core.sparseCheckout', 'true')
        git(cache, 'sparse-checkout', 'set', 'benchmarks')
    if (r := git(cache, 'fetch', '-q', '--depth', '1', '--filter=blob:none', 'origin', 'master')).returncode:
        sys.exit(f'ledger: no fetch of {repo}: {r.stderr.strip()[:300]}')
    git(cache, 'reset', '-q', '--hard', 'FETCH_HEAD')
    return cache


def locked(repo: str) -> int:
    path = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'cozy-ledger', 'lock')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def append(path: str, repo: str, message: str | None = None) -> None:
    """The rows into `benchmarks/<sku>/<YYYY-MM>.jsonl`, one commit; a push race fetches the new tip and appends again."""
    new = [json.loads(l) for l in open(path) if l.strip()]
    if not new:
        return print('ledger: no rows')
    lock = locked(repo)
    for attempt in range(6):
        cache = checkout(repo)
        files: set[str] = set()
        for r in new:
            month = (text(r.get('at')) or datetime.datetime.now(datetime.UTC).strftime('%Y-%m'))[:7]
            rel = os.path.join('benchmarks', re.sub(r'[^a-z0-9.-]', '_', str(r.get('sku') or 'unknown').lower()), f'{month}.jsonl')
            os.makedirs(os.path.join(cache, os.path.dirname(rel)), exist_ok=True)
            have: set[JSON] = set()
            if os.path.exists(os.path.join(cache, rel)):
                have = {json.loads(l).get('id') for l in open(os.path.join(cache, rel)) if l.strip()}
            if r.get('id') in have:
                continue  # written once already: a retry, or the same run's rows sent again
            with open(os.path.join(cache, rel), 'a') as f:
                f.write(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n')
            files.add(rel)
        if not files:
            os.close(lock)
            return print('ledger: every row is there already')
        git(cache, 'add', '--', *sorted(files))
        src = obj(new[0].get('source'))
        git(cache, 'commit', '-q', '-m', message or f'ledger: {src.get("kind")} {src.get("run")} ({len(new)} rows)')
        if (r := git(cache, 'push', '-q', 'origin', 'HEAD:master')).returncode == 0:
            os.close(lock)
            return print(f'ledger: {len(new)} rows into {", ".join(sorted(files))}')
        print(f'ledger: push {attempt + 1}/6 refused: {r.stderr.strip()[:200]}', file=sys.stderr)
        time.sleep(min(60, 2 ** attempt))
    sys.exit('ledger: no push after 6 tries; the rows stay in ' + path)


def snapshot(repo: str, dest: str) -> None:
    """Copy `benchmarks/` from the tracker checkout into `dest/benchmarks` so subsequent steps read without credentials."""
    lock = locked(repo)
    try:
        cache = checkout(repo)
        src = os.path.join(cache, 'benchmarks')
        dst = os.path.join(dest, 'benchmarks')
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            os.makedirs(dst, exist_ok=True)
    finally:
        os.close(lock)


def recorded(repo: str, sku: str) -> list[Row]:
    if (snap := os.environ.get('LEDGER_SNAPSHOT')) and os.path.isdir(os.path.join(snap, 'benchmarks')):
        d = os.path.join(snap, 'benchmarks', sku)
        out: list[Row] = []
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            out += [json.loads(l) for l in open(os.path.join(d, f)) if l.strip()]
        return out
    lock = locked(repo)
    cache = checkout(repo)
    d = os.path.join(cache, 'benchmarks', sku)
    out = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        out += [json.loads(l) for l in open(os.path.join(d, f)) if l.strip()]
    os.close(lock)
    return out


# Comparing: a candidate row against the newest recorded row of the same SKU, function, request form, GPUs, cap and state.


def fit(r: Row) -> bool:
    """Whether a row may be a base or a figure: one with any flaw (what its run said makes its time no measure: a cold shared state,
    fetched weights, a held-back GPU, a run that ran elsewhere, cl-1316) never is, by one rule for every comparison."""
    return not arr(r.get('flaws'))


def key(r: Row) -> tuple[str, ...]:
    """A gate cell's state is what its suite ran before it, so gate rows compare only with the same cell; a session's
    cells have ab.sh's declared state."""
    w = obj(r.get('workload'))
    st = obj(r.get('state'))
    src = obj(r.get('source'))
    cell = src.get('cell') if src.get('kind') == 'gate' else ''
    cap = w.get('cap')  # an uncapped cell's: `off` from gate.sh's --cap, null from a session's
    return tuple(str(x) for x in (r.get('sku'), w.get('package'), w.get('function'), w.get('form'), w.get('gpus'),
                                  'off' if cap in (None, 'off') else cap, st.get('temperature'), st.get('reset'), cell))


def median_row(rs: list[Row], window: int = perf_judge.ROLLING_WINDOW) -> tuple[Row, float, int]:
    """Rolling-window median row over the last `window` clean runs, plus sd_of_median for execution_s."""
    recent = rs[-window:]
    exec_vals = [v for r in recent if (v := num(obj(r.get('phases')).get('execution_s'))) is not None and v > 0]
    sd_base = perf_judge.rolling_baseline(exec_vals, window=window).sd_median if exec_vals else perf_judge.SD_FLOOR
    out: Row = dict(recent[-1])
    out_phases: dict[str, JSON] = {}
    for k in HOST_BOUND + ('execution_s',):
        vals = [v for r in recent if (v := num(obj(r.get('phases')).get(k))) is not None]
        if vals:
            out_phases[k] = round(float(statistics.median(vals)), 3)
    out['phases'] = out_phases
    out_host: dict[str, JSON] = dict(obj(recent[-1].get('host')))
    if len(recent) > 1:
        # A rolling median spans multiple hosts unless every run ran on the same machine.
        machines = {text(obj(r.get('host')).get('machine')) for r in recent}
        if len(machines) > 1:
            out_host.pop('machine', None)
    for hk in ('sm_mhz_mean', 'disk_gbps', 'h2d_gbps'):
        hvals = [v for r in recent if (v := num(obj(r.get('host')).get(hk))) is not None and v > 0]
        if hvals:
            out_host[hk] = round(float(statistics.median(hvals)), 3)
    out['host'] = out_host
    return out, sd_base, len(recent)


def classify(cand: Row, base: Row, sd_base: float = perf_judge.SD_FLOOR) -> str:
    """noise, host, regression or improvement, or undecided (naming the same-host A/B that decides it).

    Uses the unified statistical model from perf_judge.py:
    - band = max(BAR, 3 * sqrt(sd_base^2 + sd_cand^2 + pod_sd^2))
    - SM-clock normalization for GPU-bound work whenever both sides report SM clocks (uncapped, cross-host)
    - host_links_explain() for multi-link host-bound attribution
    """
    pc, pb = obj(cand.get('phases')), obj(base.get('phases'))
    a, b = num(pb.get('execution_s')), num(pc.get('execution_s'))
    if not a or not b:
        return 'undecided: no execution time on one side'
    hc, hb = obj(cand.get('host')), obj(base.get('host'))
    same_machine = bool(hc.get('machine') and hc.get('machine') == hb.get('machine'))
    cap = obj(cand.get('workload')).get('cap')
    capped = cap not in (None, 'off', '')
    host_c = sum(num(pc.get(k)) or 0.0 for k in HOST_BOUND)
    host_b = sum(num(pb.get(k)) or 0.0 for k in HOST_BOUND)
    gpu_c = max(0.0, b - host_c)
    c_mhz, b_mhz = num(hc.get('sm_mhz_mean')), num(hb.get('sm_mhz_mean'))
    raw_ratio, cal_ratio, scaled = perf_judge.clock_scale_ratio(
        b,
        a,
        cand_mhz=c_mhz,
        base_mhz=b_mhz,
        gpu_part=gpu_c,
        same_pod=same_machine,
        capped=capped,
    )
    pod_sd = 0.0 if same_machine else (perf_judge.POD_SD if scaled else perf_judge.POD_SD_UNSCALED)
    band = perf_judge.threshold_ratio(sd_base, perf_judge.SD_FLOOR, pod_sd, bar=NOISE)
    gap = raw_ratio - 1.0
    cal_gap = cal_ratio - 1.0
    if abs(gap) <= band:
        return f'noise ({gap:+.1%}, band ±{band:.1%})'
    if scaled and abs(cal_gap) <= band:
        assert c_mhz is not None and b_mhz is not None
        return f'host ({gap:+.1%}: SM clock {c_mhz:.0f} against {b_mhz:.0f} MHz, calibrated {cal_gap:+.1%} within ±{band:.1%})'
    effective_gap = cal_gap if scaled else gap
    kind = 'regression' if effective_gap > 0 else 'improvement'
    if same_machine:
        return f'{kind} ({gap:+.1%}, same machine, band ±{band:.1%})'
    if not hc or not hb:
        return f'undecided ({gap:+.1%}): no host fingerprint; run a same-host A/B (sessions/ab.sh, A B B A)'
    bound = host_c - host_b
    cal_gpu_c = gpu_c * (c_mhz / b_mhz) if (scaled and c_mhz and b_mhz) else gpu_c
    gpu_b = max(0.0, a - host_b)
    rest = cal_gpu_c - gpu_b
    links = {k: (num(hc.get(k)) or 0.0) / (num(hb.get(k)) or 1.0) for k in ('disk_gbps', 'h2d_gbps') if hb.get(k) and hc.get(k)}
    said = ', '.join(f'{k[:-5]} {x:.2f}x' for k, x in links.items())
    if abs(rest) <= band * a:
        # Only host-bound phases moved: attribute to the host when any measured link explains the shift.
        if perf_judge.host_links_explain(bound, links):
            return f'host ({gap:+.1%}: host-bound phases {bound:+.1f} s, links {said})'
        return f'undecided ({gap:+.1%}: host-bound phases {bound:+.1f} s, links {said or "unread"}); run a same-host A/B'
    if abs(bound) <= band * a:
        # Only GPU-bound phases moved (already SM-clock-normalized above when clocks were present).
        scale_note = f', SM clock {c_mhz:.0f} vs {b_mhz:.0f} MHz' if (scaled and c_mhz and b_mhz) else ''
        return f'{kind} ({effective_gap:+.1%}: {rest:+.1f} s in GPU-bound phases{scale_note}, band ±{band:.1%})'
    return f'undecided ({gap:+.1%}: host-bound {bound:+.1f} s and GPU-bound {rest:+.1f} s both moved); run a same-host A/B'


def compare(path: str, repo: str, against: list[str]) -> None:
    cand = [json.loads(l) for l in open(path) if l.strip()]
    recorded_by: dict[str, list[Row]] = {}
    for c in cand:
        sku = str(c.get('sku'))
        if sku not in recorded_by:
            recorded_by[sku] = [r for r in recorded(repo, sku) if obj(r.get('outcome')).get('status') == 'completed'
                                and not obj(r.get('state')).get('memoized') and fit(r)]
        st = obj(c.get('state'))
        if st.get('temperature') == 'warmup' or st.get('memoized'):
            continue
        mine = obj(c.get('versions'))
        base = [r for r in recorded_by[sku] if key(r) == key(c) and r.get('id') != c.get('id')
                and all(str(obj(r.get('versions')).get(k)) == v for k, v in (a.split('=', 1) for a in against))
                and {k: obj(r.get('versions')).get(k) for k in ('engine', 'strassen', 'strassen_sha256', 'executor_sha256', 'runtime', 'tensorfs', 'package')}
                != {k: mine.get(k) for k in ('engine', 'strassen', 'strassen_sha256', 'executor_sha256', 'runtime', 'tensorfs', 'package')}]
        w = obj(c.get('workload'))
        name = f"{sku} {w.get('package')}/{w.get('function')} {obj(c.get('source')).get('cell')} {st.get('temperature')}"
        if 'host_throttled' in arr(c.get('flaws')):
            print(f'{name}: inconclusive (host_throttled): GPU held back, times are no measure of this build; run again on another host')
            continue
        if not base:
            print(f'{name}: no comparable row recorded')
            continue
        # Per-run averages sorted chronologically, then rolling median of the last ROLLING_WINDOW clean runs.
        by_run: dict[str, list[Row]] = {}
        for r in base:
            by_run.setdefault(str(obj(r.get('source')).get('run')), []).append(r)
        per_run: list[Row] = []
        for rs in by_run.values():
            avg: Row = dict(rs[-1])
            avg['phases'] = {k: sum(num(obj(r.get('phases')).get(k)) or 0.0 for r in rs) / len(rs) for k in HOST_BOUND + ('execution_s',)}
            per_run.append(avg)
        per_run.sort(key=lambda r: str(r.get('at') or ''))
        med, sd_base, n_base = median_row(per_run)
        print(f'{name}: {classify(c, med, sd_base=sd_base)} against rolling median (n={n_base}, newest {med.get("id")})')


def summed(rs: list[Row]) -> Row:
    """One run's rows as one for `classify`: their host-bound phases and execution summed, the first's host."""
    out: Row = dict(rs[0])
    out['phases'] = {k: sum(num(obj(r.get('phases')).get(k)) or 0 for r in rs) for k in HOST_BOUND + ('execution_s',)}
    return out


def seconds(d: str, repo: str, sku: str, cells: list[str], establish: bool) -> str:
    """A suite's time row (PASS, FAIL or SKIP and why): its warm cells in gate output `d` (cold ones only when none is
    warm) against the rolling median of the last ROLLING_WINDOW clean gate runs recorded on `sku` under the same key
    (`key`), judged by `classify` (unified perf_judge.py 3-sigma + SM-clock model):
    - noise, improvement, or host-explained shift -> PASS
    - host_throttled or undecided -> SKIP (inconclusive/warn, never a false code-regression FAIL)
    - confirmed GPU/code regression -> FAIL
    A card with no history FAILs unless --establish records one."""
    named = ' '.join(cells)
    mine = {str(obj(r.get('source')).get('cell')): r for r in rows(d, 'gate', None, None, None, {}, sku)}
    if lost := [c for c in cells if c not in mine]:
        return f"FAIL {named}: no run record of {' '.join(lost)}"
    if memo := [c for c in cells if obj(mine[c].get('state')).get('memoized')]:
        return f"FAIL {named}: served from the memo, which times nothing ({' '.join(memo)})"
    if held := '; '.join(f'{c}: {why}' for c in cells if (why := throttled(obj(load(os.path.join(d, c + '.json')))))):
        return f'SKIP {named}: inconclusive (host_throttled), GPU held back; run on another host ({held})'
    warm = [c for c in cells if obj(mine[c].get('state')).get('temperature') == 'warm']
    judged = warm or cells
    try:
        ledger = recorded(repo, sku)
    except SystemExit as e:
        return f"FAIL {named}: ledger unreachable ({' '.join(str(e).split())[:300]})"
    runs: dict[str, dict[str, Row]] = {}
    for r in ledger:
        src = obj(r.get('source'))
        c = str(src.get('cell'))
        if (src.get('kind') == 'gate' and c in judged and key(r) == key(mine[c]) and obj(r.get('outcome')).get('status') == 'completed'
                and obj(r.get('outcome')).get('verdict') != 'FAIL' and not obj(r.get('state')).get('memoized')
                and fit(r)):
            runs.setdefault(str(src.get('run')), {})[c] = r
    cand = summed([mine[c] for c in judged])
    said = f"{len(judged)} {'warm' if warm else 'cold'} cells' exec {num(obj(cand.get('phases')).get('execution_s')) or 0:.1f} s on {sku}"
    whole = sorted(
        (summed(list(got.values())) for got in runs.values() if set(got) == set(judged)),
        key=lambda r: str(r.get('at') or ''),
    )
    if not whole:
        if establish:
            return f'SKIP {said}: no figure yet; this --establish run records it'
        return f'FAIL {named}: {said}, no figure on {sku} for them; a gate with --establish records one'
    base, sd_base, n_base = median_row(whole)
    how = classify(cand, base, sd_base=sd_base)
    msg = (f"{said} against rolling median {num(obj(base.get('phases')).get('execution_s')) or 0:.1f} s "
           f"(n={n_base}, newest run {obj(base.get('source')).get('run')}): {how}")
    if how.startswith(('noise', 'improvement', 'host')):
        return f'PASS {msg}'
    if how.startswith('regression'):
        return f'FAIL {named}: {msg}'
    return f'SKIP {named}: inconclusive ({msg})'


# Skipping (design §4): a gate cell whose request and versions match a row of its last PASS on the SKU.
PATHS = re.compile(r'(?<![\w.:/])\.{0,2}/[^\s"\',;\]}]+')
SKIP_KEY = ('machine', 'cozy_sha256', 'strassen_sha256', 'executor_sha256', 'runtime_sha256', 'tensorfs_sha256', 'attention_table', 'held', 'package')


def digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return 'sha256:' + h.hexdigest()


def ask(target: str, stop: str, harness: str, args: list[str]) -> str:
    """A cell's request before it runs: its function, its arguments with each file (a path, or a box mention gate.sh's `box`
    made, boxes.tsv) by its content, its STOP and its suite's or product's code. A pinned scenario and seed make it the same
    from gate to gate; any input that differs makes it differ."""
    boxes = dict(l.rstrip('\n').split('\t')[:2] for l in open('boxes.tsv') if '\t' in l) if os.path.exists('boxes.tsv') else {}
    words = [re.sub(r'<([\w.-]+)>', lambda m: f'<{m[1]}={boxes[m[1]]}>' if m[1] in boxes else m[0],
                    PATHS.sub(lambda m: digest(m[0]) if os.path.isfile(m[0]) else m[0], a)) for a in args]
    return 'sha256:' + hashlib.sha256(json.dumps([target, stop, harness, words]).encode()).hexdigest()[:32]


def pkgdir(target: str) -> str:
    """The --packages checkout's dir a gate cell's target `./<dir>/<function>` runs (gate.sh `pkg`), else ''."""
    return target.split('/')[1] if target.startswith('./') and target.count('/') == 2 else ''


def skip(d: str, path: str, name: str, target: str, asked: str, packages: str | None) -> bool:
    """SKIP and the row it stands on, or why the cell runs: the newest PASS row of this cell (its own SKU's rows, `path`)
    that asked the same and ran the same versions as this gate (`built`) and the same package code."""
    want = built(d)
    if target.startswith(('./', 'local/', '/')):
        pkg = pkgdir(target)
        # Its committed code: a tracked file changed by hand is not (a lock a run writes, untracked, is no change).
        dirty = subprocess.run(['git', '-C', packages, 'status', '--porcelain', '--untracked-files=no', '--', pkg],
                               capture_output=True, text=True).stdout if pkg and packages else ''
        want['package'] = tree(packages, 'HEAD', pkg) if pkg and packages and not dirty else None
        if not str(want['package']).startswith('tree:'):
            print(f'{name}: runs: its code is not a committed package of the --packages checkout')
            return False
    else:
        if not any(want.get(k) for k in ('cozy_sha256', 'strassen_sha256', 'executor_sha256')):
            print(f'{name}: runs: built-in target has no cozy/strassen/executor sha256 to pin')
            return False
        parts = [p for p in target.split('@', 1)[0].split('/') if p not in ('local', '_', '.')]
        pkg_name = parts[-2] if len(parts) >= 2 else target.split('@', 1)[0]
        want['package'] = f'builtin:{pkg_name}'
    with open(path) as rows_file:
        rows = [json.loads(l) for l in rows_file if l.strip()]
    passed = sorted((r for r in rows if obj(r.get('source')).get('cell') == name
                     and obj(r.get('outcome')).get('verdict') == 'PASS' and fit(r)), key=lambda r: str(r.get('at')))
    same = [r for r in passed if obj(r.get('workload')).get('ask') == asked]
    if not same:
        print(f'{name}: runs: ' + (f'its request differs from its last PASS, {passed[-1].get("id")}' if passed else 'no PASS of it is recorded'))
        return False

    def changed(r: Row) -> list[str]:
        v = obj(r.get('versions'))
        return [f'{k} {v.get(k) or "-"} -> {want.get(k) or "-"}' for k in SKIP_KEY if (v.get(k) or None) != (want.get(k) or None)]
    for r in reversed(same):
        if not changed(r):
            src = obj(r.get('source'))
            print(f'{name}: SKIP, unchanged since {r.get("id")} (run {src.get("run")}, record {src.get("record")}, {r.get("at")})')
            return True
    print(f'{name}: runs: since {same[-1].get("id")}, ' + '; '.join(changed(same[-1])))
    return False


# A GitHub Actions artifact's small files, read by HTTP ranges from its zip: a backfill or a seed needs records, not outputs.
class Ranged(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD')) as r:
            self.size = int(r.headers['Content-Length'])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        with urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(aid: str, out: str, globs: list[str]) -> None:
    token = subprocess.run(['gh', 'auth', 'token'], capture_output=True, text=True).stdout.strip()

    class Stop(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a: object, **k: object) -> None:
            return None
    try:
        urllib.request.build_opener(Stop).open(urllib.request.Request(
            f'https://api.github.com/repos/cozy-creator/cozy-creator/actions/artifacts/{aid}/zip', headers={'Authorization': f'Bearer {token}'}))
        sys.exit('ledger: the artifact gave no download location')
    except urllib.error.HTTPError as e:
        url = e.headers['Location']
    z = zipfile.ZipFile(io.BufferedReader(Ranged(url), buffer_size=1 << 20))
    os.makedirs(out, exist_ok=True)
    n = 0
    for name in z.namelist():
        top = os.path.dirname(name)
        if top and not (top.startswith('session-') and '/' not in top):
            continue  # a package checkout or the project's files, not the harness's own
        if any(fnmatch.fnmatch(os.path.basename(name), g) for g in globs) and z.getinfo(name).file_size < 64 << 20:
            with z.open(name) as src, open(os.path.join(out, os.path.basename(name)), 'wb') as f:
                f.write(src.read())
            n += 1
    print(f'ledger: {n} files into {out}', file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('rows')
    r.add_argument('dir')
    r.add_argument('--source', default='session', help='gate, bench or session (the harness script: session:ab)')
    r.add_argument('--run', default=os.environ.get('GITHUB_RUN_ID') or f'local-{int(time.time())}')
    r.add_argument('--packages', help="the packages checkout, for each package's code digest")
    r.add_argument('--cap', help='the VRAM cap every cell ran under, when the harness set one for the machine')
    r.add_argument('--sku', help="the harness's SKU, when the machine was not rented as one (gate.sh --on)")
    r.add_argument('--flaw', action='append', default=[], help='CELL=FLAW (CELL * for every row)')
    for name in ('append', 'backfill'):
        a = sub.add_parser(name)
        a.add_argument('rows' if name == 'append' else 'artifact')
        a.add_argument('--repo')
        a.add_argument('-m', '--message', help="the commit's message (a seed's sources)")
    sn = sub.add_parser('snapshot')
    sn.add_argument('dir')
    sn.add_argument('--repo')
    q = sub.add_parser('query')
    q.add_argument('--sku', required=True)
    q.add_argument('--target', help='package/function')
    q.add_argument('--repo')
    c = sub.add_parser('compare')
    c.add_argument('rows')
    c.add_argument('--against', action='append', default=[], help='VERSION=VALUE the base rows must have (runtime=0.46.0)')
    c.add_argument('--repo')
    sc = sub.add_parser('seconds')
    sc.add_argument('dir')
    sc.add_argument('cells', nargs='+')
    sc.add_argument('--sku', required=True)
    sc.add_argument('--repo')
    sc.add_argument('--establish', action='store_true', help="gate.sh's --establish: a card with no figure records one")
    t = sub.add_parser('throttled')
    t.add_argument('records', nargs='+')
    a = sub.add_parser('ask')
    a.add_argument('target')
    a.add_argument('--stop', default='')
    a.add_argument('--harness', default='', help="the digest of the code that makes the cell (its suite's or product's)")
    a.add_argument('args', nargs=argparse.REMAINDER)
    k = sub.add_parser('skip')
    for n in ('gate', 'rows', 'cell', 'target', 'ask'):
        k.add_argument(n)
    k.add_argument('--packages')
    f = sub.add_parser('fetch')
    f.add_argument('artifact')
    f.add_argument('dir')
    f.add_argument('globs', nargs='*', default=['*.json', '*.tsv', 'results.txt', 'label'])
    args = ap.parse_args()
    if args.cmd == 'rows':
        flaws: dict[str, list[str]] = {}
        for spec in args.flaw:
            cell, _, flaw = spec.partition('=')
            flaws.setdefault(cell, []).append(flaw)
        for row in rows(args.dir, args.source, args.run, args.packages, args.cap, flaws, args.sku):
            print(json.dumps(row, sort_keys=True, separators=(',', ':')))
    elif args.cmd == 'append':
        append(args.rows, repo_url(args.repo), args.message)
    elif args.cmd == 'snapshot':
        snapshot(repo_url(args.repo), args.dir)
    elif args.cmd == 'backfill':
        with tempfile.TemporaryDirectory() as d:
            fetch(args.artifact, d, ['ledger.jsonl'])
            append(os.path.join(d, 'ledger.jsonl'), repo_url(args.repo), args.message)
    elif args.cmd == 'query':
        for row in recorded(repo_url(args.repo), args.sku):
            w = obj(row.get('workload'))
            if not args.target or args.target == f"{w.get('package')}/{w.get('function')}":
                print(json.dumps(row, sort_keys=True))
    elif args.cmd == 'compare':
        compare(args.rows, repo_url(args.repo), args.against)
    elif args.cmd == 'seconds':
        print(seconds(args.dir, repo_url(args.repo), args.sku, args.cells, args.establish))
    elif args.cmd == 'throttled':
        for path in args.records:
            if why := throttled(obj(load(path))):
                print(f'{os.path.basename(path)[:-5]}: {why}')
    elif args.cmd == 'ask':
        print(ask(args.target, args.stop, args.harness, args.args))
    elif args.cmd == 'skip':
        sys.exit(0 if skip(args.gate, args.rows, args.cell, args.target, args.ask, args.packages) else 1)
    else:
        fetch(args.artifact, args.dir, args.globs)


if __name__ == '__main__':
    main()
