"""Objective quality & cozy-eval gate check for `suite quality`."""
import os
import subprocess
import sys
from collections.abc import Mapping
from typing import cast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import quality  # noqa: E402
from runs import Baseline, GateHistory, QualityEvalRef, QualityTolerances, Run  # noqa: E402


def check(gate: GateHistory) -> tuple[list[str], list[str]]:
    """Verify `quality-*` cell outputs completed cleanly without signal corruption or quality drops."""
    out = gate['out']
    base = gate.get('baseline') or {}
    tolerances: QualityTolerances = base.get('tolerances') or {}
    fails: list[str] = []
    notes: list[str] = []

    cells_tsv = os.path.join(out, 'cells.tsv')
    if not os.path.exists(cells_tsv):
        return ['quality suite: missing cells.tsv'], notes

    seen = 0
    with open(cells_tsv) as f:
        cells_lines = list(f)
    for line in cells_lines:
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 3:
            continue
        name, _, number = parts[:3]
        if not name.startswith('quality-'):
            continue
        seen += 1
        run = Run.read(os.path.join(out, f'{name}.json')) if number.isdigit() else None
        if run is None or run.status != 'completed':
            fails.append(f'quality {name}: run {number} did not complete ({run.status if run else "missing"})')
            continue
        imgs = [f for f in run.outputs if f.endswith(('.png', '.webp', '.jpg'))]
        vids = [f for f in run.outputs if f.endswith('.mp4')]
        if not imgs and not vids:
            fails.append(f'quality {name}: completed without image or video output')
            continue
        checked_outputs = 0
        for img_path in imgs:
            try:
                im = quality.rgb(img_path)
            except (OSError, ValueError, RuntimeError) as exc:
                fails.append(f'quality {name}: corrupt/unreadable image {os.path.basename(img_path)}: {exc}')
                continue
            checked_outputs += 1
            for issue in quality.image_signal_issues(im):
                fails.append(f'quality {name}: {os.path.basename(img_path)} {issue}')
        for vid_path in vids:
            try:
                vframes = quality.frames(vid_path)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                fails.append(f'quality {name}: corrupt/unreadable video {os.path.basename(vid_path)}: {exc}')
                continue
            checked_outputs += 1
            for fr in vframes:
                for issue in quality.image_signal_issues(fr):
                    fails.append(f'quality {name}: {os.path.basename(vid_path)} frame {issue}')
            if quality.video_frames_frozen(vframes):
                fails.append(f'quality {name}: {os.path.basename(vid_path)} frozen video frames (static output)')
        notes.append(f'quality {name}: {checked_outputs} clean output(s)')

    for scores_path in (os.path.join(out, 'cozy-eval', 'scores.json'), os.path.join(out, 'scores.json')):
        if os.path.exists(scores_path):
            eval_ref: QualityEvalRef = base.get('quality_eval') or {}
            ef, en = quality.evaluate_cozy_eval_report(
                scores_path,
                cast(Mapping[str, object], eval_ref),
                tolerances=tolerances,
            )
            fails.extend(ef)
            notes.extend(en)
            break

    if seen == 0:
        fails.append('quality suite: zero quality-* cells executed in cells.tsv')
    return fails, notes


if __name__ == '__main__':
    import json

    gate_dir = sys.argv[1].rstrip('/')
    baseline_data: Baseline = {}
    if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
        with open(sys.argv[2]) as bf:
            baseline_data = cast(Baseline, json.load(bf))
    fails, notes = check({'out': gate_dir, 'baseline': baseline_data})
    for n in notes:
        print('note', n)
    for f in fails:
        print('FAIL', f)
    print('QUALITY_SUITE', 'FAIL' if fails else 'PASS')
    sys.exit(1 if fails else 0)
