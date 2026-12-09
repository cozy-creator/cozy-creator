#!/usr/bin/env python3
"""Lean manual-only local GPU check & benchmark runner (uses default ~/.cozy, no GitHub Actions).

Performs a $0 pre-flight (auth check, optional local wheel dry-run, quote under --cap,
no-leaked-pods check), rents a single pod through `cozy`, runs the chosen high-signal
profile, prints a compact terminal table (cell, provider, status, boot_s, cold_s, warm_s,
peak_vram_gib), and strictly verifies `rentals.count == 0` via atexit + signal traps.

Examples:
    ./scripts/gpu-check.py --profile smoke --sku rtx-4090 --cap 1.50 --dry-run
    ./scripts/gpu-check.py --profile memory --provider vast --sku rtx-4090 --cap 1.50
    ./scripts/gpu-check.py --profile multigpu --provider runpod --sku rtx-4090 --gpus 2 --cap 2.50
    ./scripts/gpu-check.py --profile bench --sku rtx-4090 --cap 2.00 --runtime ./dist/cozy_runtime-*.whl
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from types import FrameType
from typing import Literal, cast

ProfileName = Literal['smoke', 'memory', 'multigpu', 'bench']
ProviderName = Literal['runpod', 'vast', 'auto']


@dataclass(frozen=True)
class CellSpec:
    """One benchmark/check cell."""

    name: str
    package: str
    function: str
    args: tuple[str, ...]
    warm_runs: int = 1
    gpus: int | None = None
    vram_cap: str | None = None  # e.g. '6GiB' or 'off'


@dataclass(frozen=True)
class ProfileSpec:
    """High-signal cell set and defaults for one manual profile."""

    name: ProfileName
    description: str
    default_sku: str
    default_gpus: int
    default_disk_gb: int
    est_seconds: int
    cells: tuple[CellSpec, ...]


@dataclass
class CellResult:
    """Measured timings & memory for one executed cell."""

    name: str
    provider: str
    status: str
    boot_s: float | None
    cold_s: float | None
    warm_s: float | None
    peak_vram_gib: float | None
    detail: str = ''


PROFILES: dict[ProfileName, ProfileSpec] = {
    'smoke': ProfileSpec(
        name='smoke',
        description='Provider boot + 4 representative models (SDXL, Klein, H3 Turbo 5s, Qwen3 ask)',
        default_sku='rtx-4090',
        default_gpus=1,
        default_disk_gb=200,
        est_seconds=900,
        cells=(
            CellSpec(
                'sdxl', 'sdxl', 'generate',
                ('prompt=A ceramic teapot on a wooden table at dawn', 'aspect_ratio=1:1', 'megapixels:=1', 'steps:=20', 'seed:=42'),
                warm_runs=1,
            ),
            CellSpec(
                'klein', 'flux.3-klein', 'generate_turbo',
                ('prompt=A sunlit lighthouse above calm coastal waves', 'aspect_ratio=1:1', 'megapixels:=1', 'seed:=43'),
                warm_runs=1,
            ),
            CellSpec(
                'h3-5s', 'minimax-h3', 'generate',
                ('beats:=[{"description":"A slow dolly shot across a sunlit garden","duration":5}]', 'seed:=44'),
                warm_runs=1,
            ),
            CellSpec(
                'qwen3-ask', 'qwen3', 'ask',
                ('prompt=Reply with the single word ok.', 'seed:=45'),
                warm_runs=1,
            ),
        ),
    ),
    'memory': ProfileSpec(
        name='memory',
        description='Tight-VRAM 6 GiB cap stress (SDXL, Qwen-Image-2 4MP, H3 Turbo 5s)',
        default_sku='rtx-4090',
        default_gpus=1,
        default_disk_gb=250,
        est_seconds=1200,
        cells=(
            CellSpec(
                'sdxl-6g', 'sdxl', 'generate',
                ('prompt=A studio glass sphere reflecting pine trees', 'aspect_ratio=1:1', 'megapixels:=1', 'steps:=20', 'seed:=101'),
                warm_runs=1, vram_cap='6GiB',
            ),
            CellSpec(
                'qwen-4mp-6g', 'qwen-image-2', 'generate_turbo',
                ('prompt=An architectural courtyard with warm limestone arches', 'megapixels:=4', 'prompt_upsampling:=false', 'seed:=102'),
                warm_runs=1, vram_cap='6GiB',
            ),
            CellSpec(
                'h3-5s-6g', 'minimax-h3', 'generate',
                ('beats:=[{"description":"Rain falling on a quiet street lamp at night","duration":5}]', 'seed:=103'),
                warm_runs=1, vram_cap='6GiB',
            ),
        ),
    ),
    'multigpu': ProfileSpec(
        name='multigpu',
        description='2-GPU scaling (H3 1-GPU vs 2-GPU + LTX-2.5 2-GPU)',
        default_sku='rtx-4090',
        default_gpus=2,
        default_disk_gb=300,
        est_seconds=1200,
        cells=(
            CellSpec(
                'h3-1g', 'minimax-h3', 'generate',
                ('beats:=[{"description":"A sailboat crossing a quiet alpine lake at sunrise","duration":5}]', 'seed:=201'),
                warm_runs=1, gpus=1,
            ),
            CellSpec(
                'h3-2g', 'minimax-h3', 'generate',
                ('beats:=[{"description":"A sailboat crossing a quiet alpine lake at sunrise","duration":5}]', 'seed:=202'),
                warm_runs=1, gpus=2,
            ),
            CellSpec(
                'ltx-2g', 'ltx-2.5', 'generate',
                ('prompt=A red fox walking softly through fresh winter snow', 'duration_s:=5', 'seed:=203'),
                warm_runs=1, gpus=2,
            ),
        ),
    ),
    'bench': ProfileSpec(
        name='bench',
        description='Core regression bench (SDXL, Qwen-Image-2, H3 Turbo 15s; 1 cold + 2 warm each)',
        default_sku='rtx-4090',
        default_gpus=1,
        default_disk_gb=350,
        est_seconds=1800,
        cells=(
            CellSpec(
                'sdxl', 'sdxl', 'generate',
                ('prompt=A ceramic teapot on a wooden table at dawn', 'aspect_ratio=1:1', 'megapixels:=1', 'steps:=20', 'seed:=301'),
                warm_runs=2,
            ),
            CellSpec(
                'qwen-2mp', 'qwen-image-2', 'generate_turbo',
                ('prompt=A terracotta courtyard under clear afternoon light', 'megapixels:=2', 'prompt_upsampling:=false', 'seed:=302'),
                warm_runs=2,
            ),
            CellSpec(
                'h3-15s', 'minimax-h3', 'generate',
                ('beats:=[{"description":"A slow aerial glide over terraced coastal cliffs at golden hour","duration":15}]', 'seed:=303'),
                warm_runs=2,
            ),
        ),
    ),
}


def _as_dict(v: object) -> dict[str, object]:
    return v if isinstance(v, dict) else {}


def _as_list(v: object) -> list[object]:
    return v if isinstance(v, list) else []


def _as_float(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _as_int(v: object) -> int | None:
    return int(v) if isinstance(v, int) and not isinstance(v, bool) else None


def _parse_json_lines(text: str) -> list[dict[str, object]]:
    """Parse either one JSON document or NDJSON lines into dicts."""
    stripped = text.strip()
    if not stripped:
        return []
    try:
        whole = cast(object, json.loads(stripped))
        if isinstance(whole, dict):
            return [whole]
    except ValueError:
        pass
    out: list[dict[str, object]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            item = cast(object, json.loads(line))
        except ValueError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


class RentalGuard:
    """Tracks any rental ordered by this script and guarantees teardown + rentals.count == 0 check."""

    def __init__(self, cli: str, allow_existing: bool) -> None:
        self.cli = cli
        self.allow_existing = allow_existing
        self.rental_ids: list[str] = []
        self.project_dir: str | None = None
        self.cleaned = False
        self.teardown_ok = True

    def register(self, rid: str) -> None:
        if rid and rid not in self.rental_ids:
            self.rental_ids.append(rid)

    def _run_json(self, args: list[str], timeout: int = 60, cwd: str | None = None) -> tuple[int, list[dict[str, object]], str]:
        p = subprocess.run([self.cli, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return p.returncode, _parse_json_lines(p.stdout) + _parse_json_lines(p.stderr), (p.stderr or p.stdout).strip()

    def live_rentals(self) -> tuple[int | None, list[dict[str, object]]]:
        """Return (rentals.count, live rental machine rows) from `cozy machine ls --json`."""
        try:
            rc, docs, _ = self._run_json(['machine', 'ls', '--json'], timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None, []
        if rc != 0 or not docs:
            return None, []
        doc = docs[-1]
        rentals_obj = _as_dict(doc.get('rentals'))
        count = _as_int(rentals_obj.get('count'))
        machines = [
            _as_dict(m)
            for m in _as_list(doc.get('machines'))
            if _as_dict(m).get('kind') == 'rental' and _as_dict(m).get('state') != 'ended'
        ]
        if count is None:
            count = len(machines)
        return count, machines

    def is_listed(self, rid: str) -> bool:
        count, machines = self.live_rentals()
        if count is None:
            return True  # assume still live if listing failed
        return any(rid in (m.get('rental_id'), m.get('name'), m.get('alias')) for m in machines)

    def _cancel_open_runs(self) -> None:
        if not self.project_dir or not os.path.isdir(self.project_dir):
            return
        try:
            rc, docs, _ = self._run_json(['--json', 'run', 'ls', '--all', '--limit', '0'], timeout=30, cwd=self.project_dir)
        except (OSError, subprocess.TimeoutExpired):
            return
        if rc != 0 or not docs:
            return
        for run in _as_list(docs[-1].get('runs')):
            r = _as_dict(run)
            if r.get('status') in ('queued', 'in_progress') and isinstance(r.get('id'), str):
                try:
                    subprocess.run(
                        [self.cli, 'run', 'cancel', str(r['id']), '-y'],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        cwd=self.project_dir,
                        timeout=30,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass

    def cleanup(self) -> bool:
        """End every tracked rental and strictly verify rentals.count == 0 (unless allow_existing)."""
        if self.cleaned:
            return self.teardown_ok
        self.cleaned = True
        if not self.rental_ids:
            return True
        self._cancel_open_runs()
        ok = True
        for rid in list(self.rental_ids):
            print(f'[teardown] ending rental {rid}...', file=sys.stderr)
            ended = False
            for attempt in range(1, 13):
                flags = ['machine', 'end', rid, '-y'] + (['--force'] if attempt > 2 else [])
                try:
                    subprocess.run([self.cli, *flags], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if not self.is_listed(rid):
                    ended = True
                    break
                time.sleep(5)
            if ended:
                print(f'[teardown] rental {rid} confirmed gone', file=sys.stderr)
            else:
                print(f'[teardown] ERROR: rental {rid} is STILL LISTED! Run: {self.cli} machine end {rid} -y --force', file=sys.stderr)
                ok = False
        count, live = self.live_rentals()
        if count is None:
            print('[teardown] ERROR: could not verify rentals.count == 0 (cozy machine ls failed)', file=sys.stderr)
            ok = False
        elif not self.allow_existing and count != 0:
            names = ', '.join(str(m.get('rental_id') or m.get('name')) for m in live)
            print(f'[teardown] ERROR: rentals.count == {count} (expected 0; live: {names})', file=sys.stderr)
            ok = False
        else:
            print(f'[teardown] verified rentals.count == {count}', file=sys.stderr)
        self.teardown_ok = ok
        return ok


def check_auth(cli: str) -> str:
    """Verify `cozy whoami --json` is signed in ($0)."""
    p = subprocess.run([cli, 'whoami', '--json'], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    docs = _parse_json_lines(p.stdout)
    if p.returncode != 0 or not docs:
        raise RuntimeError(f'`{cli} whoami --json` failed: {(p.stderr or p.stdout).strip()[:300]}')
    doc = docs[-1]
    if not doc.get('logged_in'):
        raise RuntimeError(f'`{cli}` is not logged in (run `{cli} login`)')
    return str(doc.get('account') or doc.get('email') or 'signed-in')


def check_local_wheels(runtime: str | None, tensorfs: str | None) -> list[str]:
    """Validate local wheel paths exist and resolve together via `uv pip install --dry-run` ($0)."""
    notes: list[str] = []
    local_wheels: list[str] = []
    for label, spec in (('runtime', runtime), ('tensorfs', tensorfs)):
        if not spec:
            continue
        if spec.endswith('.whl') or os.path.sep in spec:
            path = os.path.abspath(spec)
            if not os.path.isfile(path):
                raise RuntimeError(f'--{label} file not found: {spec}')
            local_wheels.append(path)
            notes.append(f'{label}: local file {os.path.basename(path)}')
        else:
            notes.append(f'{label}: release {spec}')
    if len(local_wheels) == 2 and shutil.which('uv'):
        with tempfile.TemporaryDirectory(prefix='gpu-check-dry-') as tmp:
            venv = os.path.join(tmp, 'venv')
            v = subprocess.run(['uv', 'venv', '-q', '-p', '3.12', venv], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            if v.returncode == 0:
                dry = subprocess.run(['uv', 'pip', 'install', '--dry-run', '-p', venv, *local_wheels], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
                if dry.returncode != 0:
                    raise RuntimeError(f'local wheels do not install together: {(dry.stderr or dry.stdout).strip()[-400:]}')
                notes.append('uv pip --dry-run: wheels resolve together')
    return notes


def quote_offer(cli: str, sku: str, gpus: int, disk_gb: int, provider: ProviderName) -> tuple[int, str, int | None]:
    """Request a $0 quote by calling `cozy machine rent` WITHOUT `-y` (expects quote_unagreed).

    Returns (usd_micros_per_hour, provider_label, quoted_disk_gb).
    """
    cmd = [cli, 'machine', 'rent', sku, '--gpus', str(gpus), '--disk-gb', str(disk_gb), '--json']
    if provider != 'auto':
        cmd += ['--provider', provider]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    combined = p.stdout + '\n' + p.stderr
    docs = _parse_json_lines(p.stdout) + _parse_json_lines(p.stderr)
    quote_obj: dict[str, object] = {}
    for d in docs:
        if isinstance(d.get('quote'), dict):
            quote_obj = _as_dict(d.get('quote'))
            break
    if not quote_obj:
        raise RuntimeError(f'no quote for {gpus}x {sku} (provider={provider}): {combined.strip()[-400:]}')
    micros = _as_int(quote_obj.get('usd_micros_per_hour'))
    if not micros or micros <= 0:
        raise RuntimeError(f'invalid quote price for {gpus}x {sku}: {quote_obj}')
    quoted_provider = str(quote_obj.get('provider') or (provider if provider != 'auto' else 'auto'))
    quoted_dc = str(quote_obj.get('datacenter') or '')
    label = f'{quoted_provider}/{quoted_dc}' if quoted_dc else quoted_provider
    quoted_disk = _as_int(quote_obj.get('container_disk_gb')) or _as_int(quote_obj.get('disk_gb'))
    return micros, label, quoted_disk


def extract_record_metrics(rec: dict[str, object]) -> tuple[float | None, float | None]:
    """Return (execution_s, peak_vram_gib) from one `cozy --json --full run watch <ref> --once` record."""
    exec_ms = _as_float(rec.get('execution_ms'))
    if exec_ms is None:
        a, b = _as_float(rec.get('created_at_ms')), _as_float(rec.get('settled_at_ms'))
        if a is not None and b is not None and b >= a:
            exec_ms = b - a
    exec_s = round(exec_ms / 1000.0, 2) if exec_ms is not None else None
    ms_list = [_as_dict(rec.get('measurements'))] + [_as_dict(_as_dict(c).get('measurements')) for c in _as_list(rec.get('calls'))]
    peaks = [
        v
        for m in ms_list
        for row in _as_list(_as_dict(m.get('memory')).get('driver'))
        if (v := _as_float(_as_dict(row).get('peak_bytes'))) is not None and v > 0
    ]
    peak_gib = round(max(peaks) / (1024 ** 3), 2) if peaks else None
    return exec_s, peak_gib


def resolve_target(cell: CellSpec, packages_dir: str | None) -> str:
    """Use local checkout path `./<pkg>/<fn>` when --packages has that package, else published `<pkg>/<fn>`."""
    if packages_dir:
        pkg_path = os.path.join(packages_dir, cell.package)
        if os.path.isfile(os.path.join(pkg_path, 'pyproject.toml')):
            return f'{os.path.abspath(pkg_path)}/{cell.function}'
    return f'{cell.package}/{cell.function}'


def vary_seed(args: tuple[str, ...], offset: int) -> list[str]:
    """Shift any `seed:=N` argument by `offset` so warm runs do not hit the call memo."""
    out: list[str] = []
    has_seed = False
    for a in args:
        m = re.fullmatch(r'seed:=(\d+)', a)
        if m:
            out.append(f'seed:={int(m.group(1)) + offset}')
            has_seed = True
        else:
            out.append(a)
    if not has_seed and offset > 0:
        out.append(f'seed:={10000 + offset}')
    return out


def rent_pod(
    guard: RentalGuard,
    sku: str,
    gpus: int,
    disk_gb: int,
    provider: ProviderName,
) -> tuple[str, str, str, float]:
    """Rent one pod, register its ID with RentalGuard immediately, and return (rid, machine, provider, boot_s)."""
    cmd = [guard.cli, '--json', 'machine', 'rent', sku, '--gpus', str(gpus), '--disk-gb', str(disk_gb), '-y']
    if provider != 'auto':
        cmd += ['--provider', provider]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rid = ''
    stdout_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        stdout_lines.append(line)
        for doc in _parse_json_lines(line):
            if doc.get('type') == 'rental.accepted' and isinstance(doc.get('rental_id'), str):
                rid = str(doc['rental_id'])
                guard.register(rid)
                print(f'[rent] accepted {rid}', file=sys.stderr)
    stderr_text = proc.stderr.read() if proc.stderr is not None else ''
    rc = proc.wait()
    if not rid:
        for doc in _parse_json_lines(''.join(stdout_lines) + '\n' + stderr_text):
            err = _as_dict(doc.get('error'))
            for nxt in _as_list(err.get('next')):
                m = re.search(r'cozy machine end (rent-[0-9a-f]+)', str(nxt))
                if m:
                    guard.register(m.group(1))
    if rc != 0 or not rid:
        raise RuntimeError(f'rent failed (exit {rc}): {(stderr_text or "".join(stdout_lines)).strip()[-400:]}')
    boot_s = round(time.monotonic() - t0, 1)
    show = subprocess.run([guard.cli, '--json', 'machine', 'show', rid], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    docs = _parse_json_lines(show.stdout)
    if show.returncode != 0 or not docs:
        raise RuntimeError(f'machine show {rid} failed: {(show.stderr or show.stdout).strip()[:300]}')
    doc = docs[-1]
    machine_name = str(doc.get('name') or rid)
    rental_obj = _as_dict(doc.get('rental'))
    actual_provider = str(rental_obj.get('provider') or (provider if provider != 'auto' else 'auto'))
    return rid, machine_name, actual_provider, boot_s


def apply_update(cli: str, machine: str, *, runtime: str | None = None, tensorfs: str | None = None, vram_cap: str | None = None) -> None:
    if not (runtime or tensorfs or vram_cap):
        return
    cmd = [cli, '--json', 'machine', 'update', machine, '-y']
    if runtime:
        cmd += ['--runtime', runtime]
    if tensorfs:
        cmd += ['--tensorfs', tensorfs]
    if vram_cap:
        cmd += ['--gpu-memory-limit', vram_cap]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f'machine update failed: {(p.stderr or p.stdout).strip()[-400:]}')


def run_one_call(cli: str, project_dir: str, machine: str, target: str, args: list[str], gpus: int | None, out_path: str) -> dict[str, object]:
    cmd = [cli, '--json', 'run', target, '--on', machine, *args]
    if gpus is not None:
        cmd += ['--gpus', str(gpus)]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=project_dir, timeout=1800)
    docs = _parse_json_lines(p.stdout)
    run_ref = ''
    for d in docs:
        r = _as_dict(d.get('run'))
        if isinstance(r.get('name'), str) and r['name']:
            run_ref = str(r['name'])
            break
        if isinstance(r.get('id'), str) and r['id']:
            run_ref = str(r['id'])
            break
    if not run_ref:
        m = re.search(r'\b([A-Z0-9]+-\d+|run-[0-9a-f]+)\b', p.stdout + '\n' + p.stderr)
        if m:
            run_ref = m.group(1)
    if not run_ref:
        return {'status': 'failed', 'reason': f'no run handle (exit {p.returncode}): {(p.stderr or p.stdout).strip()[-240:]}'}
    watch = subprocess.run([cli, '--json', '--full', 'run', 'watch', run_ref, '--once'], stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=project_dir, timeout=60)
    watch_docs = _parse_json_lines(watch.stdout)
    rec: dict[str, object] = watch_docs[-1] if watch_docs else {'status': 'failed', 'reason': f'run watch --once failed: {watch.stderr.strip()[:200]}'}
    with open(out_path, 'w') as f:
        json.dump(rec, f, indent=2)
    return rec


def format_table(rows: list[CellResult]) -> str:
    headers = ('cell', 'provider', 'status', 'boot_s', 'cold_s', 'warm_s', 'peak_vram_gib')

    def fmt_num(v: float | None) -> str:
        return '-' if v is None else f'{v:.2f}'

    body = [
        (r.name, r.provider, r.status, fmt_num(r.boot_s), fmt_num(r.cold_s), fmt_num(r.warm_s), fmt_num(r.peak_vram_gib))
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in body)) if body else len(h) for i, h in enumerate(headers)]
    sep = '+-' + '-+-'.join('-' * w for w in widths) + '-+'

    def fmt_row(cols: tuple[str, ...]) -> str:
        return '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'

    lines = [sep, fmt_row(headers), sep] + [fmt_row(row) for row in body] + [sep]
    for r in rows:
        if r.detail:
            lines.append(f'  {r.name}: {r.detail}')
    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='Manual-only local GPU check & benchmark runner via default ~/.cozy.',
    )
    ap.add_argument('--profile', choices=tuple(PROFILES.keys()), default='smoke', help='Cell profile to run (default: smoke)')
    ap.add_argument('--provider', choices=('runpod', 'vast', 'auto'), default='auto', help='GPU provider (default: auto)')
    ap.add_argument('--sku', help='GPU SKU to rent (defaults by profile, e.g. rtx-4090)')
    ap.add_argument('--gpus', type=int, help='Number of GPUs (default: 2 for multigpu, 1 otherwise)')
    ap.add_argument('--disk-gb', type=int, help='Container disk GB (defaults by profile)')
    ap.add_argument('--cap', type=float, default=1.50, help='Hard cost budget in USD (default: 1.50)')
    ap.add_argument('--runtime', help='Optional Runtime wheel file or release version')
    ap.add_argument('--tensorfs', help='Optional TensorFS wheel file or release version')
    ap.add_argument('--packages', help='Optional local cozy-creator/packages checkout dir')
    ap.add_argument('--cli', default='cozy', help='cozy binary (default: cozy)')
    ap.add_argument('--out', help='Optional output directory for run records & summary.json')
    ap.add_argument('--allow-existing-rentals', action='store_true', help='Allow pre-existing live rentals in the account')
    ap.add_argument('--dry-run', action='store_true', help='Run $0 pre-flight (auth, wheel check, quote, pod check) and exit without renting')
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile_name = cast(ProfileName, args.profile)
    provider = cast(ProviderName, args.provider)
    profile = PROFILES[profile_name]
    sku = str(args.sku or profile.default_sku)
    gpus = int(args.gpus if args.gpus is not None else profile.default_gpus)
    disk_gb = int(args.disk_gb if args.disk_gb is not None else profile.default_disk_gb)
    cap_usd = float(args.cap)

    if gpus < 1:
        print('error: --gpus must be >= 1', file=sys.stderr)
        return 2
    if profile_name == 'multigpu' and gpus < 2:
        print('error: --profile multigpu requires --gpus >= 2', file=sys.stderr)
        return 2
    if cap_usd <= 0:
        print('error: --cap must be > 0 USD', file=sys.stderr)
        return 2
    if args.packages and not os.path.isdir(args.packages):
        print(f'error: --packages directory not found: {args.packages}', file=sys.stderr)
        return 2
    if not shutil.which(args.cli) and not os.path.isfile(args.cli):
        print(f'error: cozy CLI not found: {args.cli}', file=sys.stderr)
        return 2

    guard = RentalGuard(args.cli, allow_existing=bool(args.allow_existing_rentals))
    atexit.register(guard.cleanup)

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        print(f'\n[signal] caught signal {signum}, running rental teardown...', file=sys.stderr)
        guard.cleanup()
        sys.exit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _handle_signal)

    # --- $0 Pre-flight ---
    print(f'=== gpu-check pre-flight ($0): profile={profile.name} sku={sku} gpus={gpus} provider={provider} cap=${cap_usd:.2f} ===')
    try:
        account = check_auth(args.cli)
        print(f'  auth:      OK ({account})')
        wheel_notes = check_local_wheels(args.runtime, args.tensorfs)
        for note in wheel_notes:
            print(f'  candidate: {note}')
        live_count, live_machines = guard.live_rentals()
        if live_count is None:
            raise RuntimeError('could not query `cozy machine ls --json`')
        if live_count != 0 and not args.allow_existing_rentals:
            names = ', '.join(str(m.get('rental_id') or m.get('name')) for m in live_machines)
            raise RuntimeError(
                f'leaked or active rental(s) already exist (rentals.count == {live_count}: {names}); '
                'end them first or pass --allow-existing-rentals'
            )
        print(f'  rentals:   OK (rentals.count == {live_count})')
        micros_per_hr, quoted_provider, quoted_disk = quote_offer(args.cli, sku, gpus, disk_gb, provider)
        usd_per_hr = micros_per_hr / 1_000_000.0
        buys_s = int((cap_usd / usd_per_hr) * 3600.0)
        est_cost = usd_per_hr * (profile.est_seconds / 3600.0)
        print(
            f'  quote:     ${usd_per_hr:.3f}/h on {quoted_provider} '
            f'(disk {quoted_disk or disk_gb} GB; cap ${cap_usd:.2f} buys {buys_s}s, profile est {profile.est_seconds}s ~${est_cost:.2f})'
        )
        if buys_s < profile.est_seconds:
            raise RuntimeError(
                f'cap ${cap_usd:.2f} only buys {buys_s}s at ${usd_per_hr:.3f}/h; '
                f'profile {profile.name} needs ~{profile.est_seconds}s (increase --cap to at least ${est_cost * 1.2:.2f})'
            )
    except RuntimeError as e:
        print(f'PREFLIGHT FAIL: {e}', file=sys.stderr)
        return 1

    if args.dry_run:
        plan_rows = [
            CellResult(
                name=c.name,
                provider=quoted_provider,
                status='DRY-RUN',
                boot_s=None,
                cold_s=None,
                warm_s=None,
                peak_vram_gib=None,
                detail=f'{resolve_target(c, args.packages)} (1 cold + {c.warm_runs} warm{f", cap {c.vram_cap}" if c.vram_cap else ""})',
            )
            for c in profile.cells
        ]
        print('\n' + format_table(plan_rows))
        print(f'\nDry-run complete: $0 spent, 0 pods rented. Re-run without --dry-run to execute {len(profile.cells)} cell(s).')
        return 0

    # --- Live execution ---
    out_dir = os.path.abspath(args.out) if args.out else tempfile.mkdtemp(prefix=f'gpu-check-{profile.name}-')
    os.makedirs(out_dir, exist_ok=True)
    proj_dir = os.path.join(out_dir, 'project')
    guard.project_dir = proj_dir
    new_p = subprocess.run([args.cli, 'new', '--unencrypted', proj_dir], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    if new_p.returncode != 0:
        print(f'error: cozy new failed: {(new_p.stderr or new_p.stdout).strip()[:300]}', file=sys.stderr)
        return 1

    results: list[CellResult] = []
    any_fail = False
    try:
        rid, machine, actual_provider, boot_s = rent_pod(guard, sku, gpus, disk_gb, provider)
        deadline = time.monotonic() + buys_s - 90  # reserve 90s buffer for clean teardown before --cap
        print(f'[pod] ready {machine} ({rid}) on {actual_provider} in {boot_s:.1f}s (deadline in {max(0, int(deadline - time.monotonic()))}s)')
        if args.runtime or args.tensorfs:
            print('[pod] applying candidate update...')
            apply_update(args.cli, machine, runtime=args.runtime, tensorfs=args.tensorfs)
        current_cap: str | None = None
        for cell in profile.cells:
            if time.monotonic() >= deadline:
                results.append(CellResult(cell.name, actual_provider, 'CAP-STOP', boot_s, None, None, None, f'stopped to honor --cap ${cap_usd:.2f}'))
                any_fail = True
                break
            want_cap = cell.vram_cap or 'off'
            if want_cap != (current_cap or 'off'):
                apply_update(args.cli, machine, vram_cap=want_cap)
                current_cap = want_cap
            target = resolve_target(cell, args.packages)
            cold_rec = run_one_call(args.cli, proj_dir, machine, target, list(cell.args), cell.gpus, os.path.join(out_dir, f'{cell.name}-cold.json'))
            cold_s, cold_vram = extract_record_metrics(cold_rec)
            warm_times: list[float] = []
            vrams: list[float] = [cold_vram] if cold_vram is not None else []
            status = 'PASS' if cold_rec.get('status') == 'completed' else 'FAIL'
            detail = '' if status == 'PASS' else f'cold {cold_rec.get("status")}: {str(cold_rec.get("reason") or "")[:160]}'
            if status == 'PASS':
                for w_idx in range(1, cell.warm_runs + 1):
                    if time.monotonic() >= deadline:
                        status, detail = 'CAP-STOP', f'stopped before warm {w_idx} to honor --cap ${cap_usd:.2f}'
                        break
                    w_args = vary_seed(cell.args, w_idx * 1000)
                    w_rec = run_one_call(args.cli, proj_dir, machine, target, w_args, cell.gpus, os.path.join(out_dir, f'{cell.name}-warm{w_idx}.json'))
                    ws, wv = extract_record_metrics(w_rec)
                    if w_rec.get('status') != 'completed':
                        status, detail = 'FAIL', f'warm {w_idx} {w_rec.get("status")}: {str(w_rec.get("reason") or "")[:160]}'
                        break
                    if ws is not None:
                        warm_times.append(ws)
                    if wv is not None:
                        vrams.append(wv)
            if status != 'PASS':
                any_fail = True
            results.append(
                CellResult(
                    name=cell.name,
                    provider=actual_provider,
                    status=status,
                    boot_s=boot_s,
                    cold_s=cold_s,
                    warm_s=round(float(statistics.median(warm_times)), 2) if warm_times else None,
                    peak_vram_gib=round(max(vrams), 2) if vrams else None,
                    detail=detail,
                )
            )
    except Exception as e:
        print(f'ERROR: {e}', file=sys.stderr)
        any_fail = True
    finally:
        teardown_ok = guard.cleanup()

    print('\n' + format_table(results))
    summary_path = os.path.join(out_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(
            {
                'profile': profile.name,
                'sku': sku,
                'gpus': gpus,
                'provider': provider,
                'cap_usd': cap_usd,
                'teardown_ok': teardown_ok,
                'results': [r.__dict__ for r in results],
            },
            f,
            indent=2,
        )
    print(f'\nRecords saved to {out_dir} (summary: {summary_path})')
    if not teardown_ok:
        return 1
    return 1 if any_fail else 0


if __name__ == '__main__':
    sys.exit(main())
