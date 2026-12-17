"""Output quality of one gate, one of analyze.py's CHECKS, with cozy-eval's two cheapest instruments on one CLIP
(ViT-B/16, OpenAI weights, CPU):
  - adherence: cosine similarity between each render (or 3 frames of a video) and what it should show: the cell's caption
    (captions.tsv, its `caption=`), else its prompt (prompts.tsv; gate.sh's `cell` writes both). A prompt that is an
    instruction (an edit of a picture, a question) describes no output: its cell gives a caption and is judged against it,
    or an empty one and is not judged here (the describer's question; "make her shirt red" scored 0.231 on a correct edit
    of a photo). A cell with neither has nothing to be held against (a cutout, an upscale). Every image must clear FLOOR: noise, a flat field, a broken decode or a text encoder
    that ignores the prompt lands far under any real render. A video scores 0.17-0.23 against its long motion prompt
    (every H3 gate since 0.34.5) and noise 0.16-0.18, so no fixed floor separates them: a video is held against the
    last passed gate's score on the same prompt and seed (seeds.tsv; products.sh fixes H3's request), MARGIN under it.
    A mention reads as the prompt of the cell that made its picture (the run's request names each reference's file):
    `<Scene> in bright morning sun` alone names nothing CLIP can see (a correct turbo edit scored 0.228);
  - sharpness: CLIP-IQA's "A sharp image." against "A blurry image.". Single renders vary too much to judge alone (a
    transparent object on grey reads soft), so the gate's median must hold against the last passed gates' medians,
    each taken over the cells both judged (`soft`): a gate of some cells (`--only qwen`) against a passed gate of others
    compares nothing. Six qwen renders of 11-17 scored 0.11-0.54 by the subject (glass, crystal), 0.16 opaque, the
    background they are composited on moving them either way; blurred 6 px, 0.005-0.16.
Never a same-seed pixel diff: a kernel swap moves the pixels (26 dB) without changing the quality.
Measured on the 10-23 gate outputs: adherence 0.325-0.430 for renders against their own prompts, 0.06-0.31 against
another gate's prompts, 0.16-0.18 for noise and grey. Sharpness medians 0.80 for the renders, 0.07 blurred (6 px),
0.04 blocky (1/16), 0.16 noise.
    quality.py <gate dir> [<baseline file>]     the same verdict alone"""
from collections.abc import Mapping
import glob, hashlib, json, math, os, statistics, subprocess, sys, tempfile
from types import ModuleType
from typing import TYPE_CHECKING, cast
from PIL import Image, ImageStat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import Baseline, GateHistory, QualityEvalRef, QualityPass, QualityRef, QualityTolerances, Run  # noqa: E402

if TYPE_CHECKING:
    from transformers import CLIPModel, CLIPProcessor

MODEL = 'openai/clip-vit-base-patch16'
FLOOR = 0.25
# varena's CPU cell takes 4 Euler steps: a coherent, smeared forest scored 0.239, noise and grey 0.16-0.18.
FLOORS = {'host-sdxl': 0.20}
# A video may score this far under the last passed gate's on the same prompt and seed.
MARGIN = 0.03
# The sharpness median may fall this far under the lowest of the last KEEP passed medians.
BUDGET, KEEP = 0.25, 5
# Objective image signal & multi-metric parity tolerances (against baseline / cozy-eval reference).
MIN_IMAGE_STD = 2.0
MIN_DYNAMIC_RANGE = 8.0
FROZEN_FRAME_L1_MAX = 0.004
VLM_OVERALL_DROP_MAX = 0.5
VLM_SC_DROP_MAX = 0.6
FACE_ID_DROP_MAX = 0.05
PASS_RATE_DROP_MAX = 0.05
TEMPORAL_SSIM_DROP_MAX = 0.05
CLIP_DROP_MAX = MARGIN
DINOV2_DROP_MAX = 0.04
SSIM_MIN = 0.85
SSIM_DROP_MAX = 0.05
# se-155 (Paul 11-17: Qwen Image 2.1 "soft, with artifacts at 200%"): Qwen-Image-2.1's stock VAE decoder prints a fixed 2-px
# pattern, one pixel of every 2x2 a level or two dark (`dots`), as Diffusers' does; madebyollin's texture-fix decoder, the
# package's default since 0.15.0rc5, cuts it about tenfold. A candidate qwen-image-2's picture whose pattern passes DOTS levels
# fails; a published release's (the `published` suite: 0.14.0 until promotion) is not this gate's to decide.
# Pod-session 44237459562, 170 renders at 2 and 4 MP: stock 0.36-1.01 at the package's settings (0.24 at the lowest, CFG 3),
# texture-fix 0.02-0.11. Known miss: the 0.26.1 gate's qwen-lora (generate_turbo with a LoRA, a dark library) reads 0.177 with the
# stock decoder and passes, its checker visible at 400%; qwen 0.26 and qwen-refs 1.13 fail there (pod-session 44281082970). Tighten
# from the rc5 gate's texture-fix readings.
DOTS = 0.20
_clip: 'tuple[CLIPModel, CLIPProcessor, ModuleType] | None' = None


def clip() -> 'tuple[CLIPModel, CLIPProcessor, ModuleType]':
    global _clip
    if _clip is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        torch.set_num_threads(2)
        _clip = (CLIPModel.from_pretrained(MODEL).eval(), CLIPProcessor.from_pretrained(MODEL), torch)  # type: ignore[no-untyped-call]  # transformers' eval() is unannotated
    return _clip


def judge(ims: list[Image.Image], prompt: str) -> list[tuple[float, float]]:
    """(adherence, sharpness) per image."""
    model, proc, torch = clip()
    with torch.no_grad():
        o = model(**proc(text=[prompt, 'A sharp image.', 'A blurry image.'], images=ims, return_tensors='pt', padding=True, truncation=True))
    adherence = (o.image_embeds @ o.text_embeds[:1].T).squeeze(1)
    sharp = o.logits_per_image[:, 1:].softmax(-1)[:, 0]
    return [(round(float(a), 4), round(float(s), 4)) for a, s in zip(adherence, sharp)]


def sources(out: str, names: list[str]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Which cell made each output file (its digest), and each cell's references (mention -> file digest), from the run
    records: a reference anywhere in a request is `{"key": <mention>, "file": "sha256:..."}`."""
    made: dict[str, str] = {}
    refs: dict[str, dict[str, str]] = {}

    def walk(value: object, into: dict[str, str]) -> None:
        if isinstance(value, dict):
            for ref in value.get('references') or []:
                if isinstance(ref, dict) and isinstance(ref.get('key'), str) and isinstance(ref.get('file'), str):
                    into.setdefault(ref['key'], ref['file'])
            for item in value.values():
                walk(item, into)
        elif isinstance(value, list):
            for item in value:
                walk(item, into)

    for name in names:
        try:
            with open(os.path.join(out, name + '.json')) as rf:
                rec = json.load(rf)
        except (OSError, ValueError):
            continue
        for o in rec.get('output') or []:
            if isinstance(o, dict) and o.get('sha256'):
                made.setdefault(o['sha256'], name)
        walk(rec.get('request'), refs.setdefault(name, {}))
    return made, refs


def judged(name: str, prompts: dict[str, str], captions: dict[str, str], made: dict[str, str],
           refs: dict[str, dict[str, str]], seen: tuple[str, ...] = ()) -> str:
    """What `name` is judged against: its caption, else its prompt, each `<mention>` whose picture a cell of this gate made
    reading as what that cell is judged against; any other stays as written, and so does one whose maker's prompt is an
    instruction with no caption."""
    if captions.get(name):
        return captions[name]
    text = prompts[name]
    for key, digest in (refs.get(name) or {}).items():
        maker = made.get(digest)
        if maker is None or maker == name or maker in seen:
            continue
        if captions.get(maker) or (maker in prompts and maker not in captions):
            text = text.replace(f'<{key}>', judged(maker, prompts, captions, made, refs, (*seen, name)))
    return text


def rgb(path: str) -> Image.Image:
    with Image.open(path) as opened:
        opened.load()
        if opened.mode in ('RGBA', 'LA'):  # transparency: judge the render on mid-grey, not on its alpha
            bg = Image.new('RGBA', opened.size, (128, 128, 128, 255))
            bg.alpha_composite(opened.convert('RGBA'))
            return bg.convert('RGB')
        return opened.convert('RGB').copy()


def candidate(target: str) -> str:
    """The package of a candidate run: built-in `<pkg>/<fn>` (or `local/` / `./`), '' for a pinned release `@<ver>`."""
    if '@' in target and not target.startswith(('local/', './')):
        return ''
    parts = [p for p in target.split('@', 1)[0].split('/') if p not in ('local', '_', '.')]
    return parts[-2] if len(parts) >= 2 else ''


def image_signal_issues(
    im: Image.Image,
    *,
    min_std: float = MIN_IMAGE_STD,
    min_range: float = MIN_DYNAMIC_RANGE,
) -> list[str]:
    """Catch blank, flat, collapsed-range, or tiny image outputs using exact per-pixel statistics."""
    w, h = im.size
    if w < 8 or h < 8:
        return [f'degenerate dimensions {(h, w)}']
    rgb_im = im.convert('RGB')
    stat = ImageStat.Stat(rgb_im)
    n = w * h
    mean_v = sum(stat.sum) / (3.0 * n)
    mean_sq = sum(stat.sum2) / (3.0 * n)
    var = max(0.0, mean_sq - mean_v * mean_v)
    std = math.sqrt(var)
    extrema = cast(list[tuple[int | float, int | float]], stat.extrema)
    lo = min(float(a) for a, _ in extrema)
    hi = max(float(b) for _, b in extrema)
    if not (math.isfinite(std) and math.isfinite(lo) and math.isfinite(hi)):
        return ['non-finite pixel values']
    dyn_range = hi - lo
    issues: list[str] = []
    if std < min_std:
        issues.append(f'is flat/blank (std {std:.2f} < {min_std})')
    if dyn_range < min_range:
        issues.append(f'collapsed dynamic range ({dyn_range:.1f} < {min_range})')
    return issues


def _ssim_pure_python(im_a: Image.Image, im_b: Image.Image, *, size: int, window: int) -> float:
    pa = [float(b) for b in im_a.convert('L').resize((size, size), Image.Resampling.BILINEAR).tobytes()]
    pb = [float(b) for b in im_b.convert('L').resize((size, size), Image.Resampling.BILINEAR).tobytes()]
    r = window // 2

    def idx(y: int, x: int) -> int:
        yy = min(max(y, 0), size - 1)
        xx = min(max(x, 0), size - 1)
        return yy * size + xx

    def integral(vals: list[float]) -> list[float]:
        w = size + 2 * r
        sat = [0.0] * ((w + 1) * (w + 1))
        for j in range(w):
            row_acc = 0.0
            sy = j - r
            for i in range(w):
                row_acc += vals[idx(sy, i - r)]
                sat[(j + 1) * (w + 1) + (i + 1)] = sat[j * (w + 1) + (i + 1)] + row_acc
        return sat

    def box_vals(sat: list[float]) -> list[float]:
        w = size + 2 * r
        stride = w + 1
        area = float(window * window)
        out_vals: list[float] = [0.0] * (size * size)
        for y in range(size):
            r0 = y * stride
            r1 = (y + window) * stride
            for x in range(size):
                total = sat[r1 + x + window] - sat[r0 + x + window] - sat[r1 + x] + sat[r0 + x]
                out_vals[y * size + x] = total / area
        return out_vals

    mu_x = box_vals(integral(pa))
    mu_y = box_vals(integral(pb))
    mu_xx = box_vals(integral([x * x for x in pa]))
    mu_yy = box_vals(integral([y * y for y in pb]))
    mu_xy = box_vals(integral([x * y for x, y in zip(pa, pb)]))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    acc = 0.0
    for mx, my, mxx, myy, mxy in zip(mu_x, mu_y, mu_xx, mu_yy, mu_xy):
        sx2 = max(0.0, mxx - mx * mx)
        sy2 = max(0.0, myy - my * my)
        sxy = mxy - mx * my
        num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
        den = (mx * mx + my * my + c1) * (sx2 + sy2 + c2)
        acc += (num / den) if den > 0.0 else 1.0
    return acc / float(size * size)


def compute_ssim(im_a: Image.Image, im_b: Image.Image, *, size: int = 128, window: int = 11) -> float:
    """Windowed luminance/contrast/structure SSIM on grayscale images resized to `size`x`size`."""
    try:
        import numpy as np
        from numpy.typing import NDArray

        a: NDArray[np.float64] = np.asarray(im_a.convert('L').resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64)
        b: NDArray[np.float64] = np.asarray(im_b.convert('L').resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64)
        r = window // 2
        area = float(window * window)

        def box_mean(x: NDArray[np.float64]) -> NDArray[np.float64]:
            pad = np.pad(x, ((r, r), (r, r)), mode='reflect')
            c = np.pad(pad.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
            win: NDArray[np.float64] = (c[window:, window:] - c[:-window, window:] - c[window:, :-window] + c[:-window, :-window]) / area
            return win[:size, :size]

        mu_x = box_mean(a)
        mu_y = box_mean(b)
        sigma_x2 = np.maximum(box_mean(a * a) - mu_x * mu_x, 0.0)
        sigma_y2 = np.maximum(box_mean(b * b) - mu_y * mu_y, 0.0)
        sigma_xy = box_mean(a * b) - mu_x * mu_y
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = np.where(den > 0.0, num / den, 1.0)
        return float(ssim_map.mean())
    except ImportError:
        return _ssim_pure_python(im_a, im_b, size=size, window=window)


def _as_float(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def video_frames_frozen(ims: list[Image.Image], *, threshold: float = FROZEN_FRAME_L1_MAX) -> bool:
    """Return True when a multi-frame video clip is frozen (all adjacent frame L1 deltas <= threshold)."""
    if len(ims) < 2:
        return False
    size = (64, 64)
    prev = ims[0].convert('RGB').resize(size, Image.Resampling.BILINEAR).tobytes()
    for fr in ims[1:]:
        cur = fr.convert('RGB').resize(size, Image.Resampling.BILINEAR).tobytes()
        l1 = sum(abs(a - b) for a, b in zip(prev, cur)) / (len(prev) * 255.0)
        if l1 > threshold:
            return False
        prev = cur
    return True


def evaluate_quality_metrics(
    candidate_metrics: Mapping[str, float],
    reference_metrics: Mapping[str, float],
    *,
    tolerances: QualityTolerances | None = None,
    name: str = 'quality',
    fail_on_missing: bool = False,
) -> tuple[list[str], list[str]]:
    """Fail-loud parity check across VLM, FaceID, pass rate, CLIP-I, DINOv2, adherence, and SSIM."""
    tol = tolerances or {}
    drops: dict[str, tuple[float, str]] = {
        'vlm_overall_mean': (float(tol.get('vlm_overall_drop_max', VLM_OVERALL_DROP_MAX)), 'VIEScore O'),
        'vlm_sc_mean': (float(tol.get('vlm_sc_drop_max', VLM_SC_DROP_MAX)), 'VIEScore SC'),
        'face_id_mean': (float(tol.get('face_id_drop_max', FACE_ID_DROP_MAX)), 'FaceID'),
        'pass_rate_mean': (float(tol.get('pass_rate_drop_max', PASS_RATE_DROP_MAX)), 'Pass rate'),
        'temporal_ssim_mean': (float(tol.get('temporal_ssim_drop_max', TEMPORAL_SSIM_DROP_MAX)), 'Temporal SSIM'),
        'clip_i': (float(tol.get('clip_drop_max', CLIP_DROP_MAX)), 'CLIP-I'),
        'clip_i_mean': (float(tol.get('clip_drop_max', CLIP_DROP_MAX)), 'CLIP-I'),
        'adherence': (float(tol.get('clip_drop_max', CLIP_DROP_MAX)), 'CLIP adherence'),
        'dinov2_i': (float(tol.get('dinov2_drop_max', DINOV2_DROP_MAX)), 'DINOv2-I'),
        'dinov2_i_mean': (float(tol.get('dinov2_drop_max', DINOV2_DROP_MAX)), 'DINOv2-I'),
        'dinov2_video_mean': (float(tol.get('dinov2_drop_max', DINOV2_DROP_MAX)), 'DINOv2 video'),
    }
    ssim_min = float(tol.get('ssim_min', SSIM_MIN))
    ssim_drop = float(tol.get('ssim_drop_max', SSIM_DROP_MAX))
    fails: list[str] = []
    notes: list[str] = []

    for key, (max_drop, label) in drops.items():
        ref_v = _as_float(reference_metrics.get(key))
        if ref_v is None:
            continue
        cand_v = _as_float(candidate_metrics.get(key))
        if cand_v is None:
            if fail_on_missing:
                fails.append(f'{name} {label}: baseline metric `{key}` ({ref_v:.4f}) vanished in candidate')
            continue
        delta = cand_v - ref_v
        msg = f'{name} {label}: {cand_v:.4f} vs baseline {ref_v:.4f} ({delta:+.4f}, max drop {max_drop:.4f})'
        if cand_v < ref_v - max_drop:
            fails.append(msg)
        else:
            notes.append(msg)

    for ssim_key in ('ssim', 'ssim_mean'):
        cand_s = _as_float(candidate_metrics.get(ssim_key))
        ref_s = _as_float(reference_metrics.get(ssim_key))
        if cand_s is None:
            if fail_on_missing and ref_s is not None:
                fails.append(f'{name} SSIM: baseline metric `{ssim_key}` ({ref_s:.4f}) vanished in candidate')
            continue
        if cand_s < ssim_min:
            fails.append(f'{name} SSIM: {cand_s:.4f} below minimum floor {ssim_min:.4f}')
        elif ref_s is not None and cand_s < ref_s - ssim_drop:
            fails.append(f'{name} SSIM: {cand_s:.4f} vs baseline {ref_s:.4f} (dropped {cand_s - ref_s:+.4f}, max drop {ssim_drop:.4f})')
        else:
            notes.append(f'{name} SSIM: {cand_s:.4f}' + (f' vs baseline {ref_s:.4f}' if ref_s is not None else f' >= {ssim_min:.4f}'))

    return fails, notes


def _metric_stat_mean(stats_container: Mapping[str, object], field: str) -> float | None:
    stat = stats_container.get(field)
    if isinstance(stat, Mapping):
        return _as_float(stat.get('mean'))
    return None


def evaluate_cozy_eval_report(
    report_path: str,
    reference: Mapping[str, object] | None = None,
    *,
    tolerances: QualityTolerances | None = None,
) -> tuple[list[str], list[str]]:
    """Validate a Rust `cozy-eval score` `EvalReport` (`scores.json`) and fail loudly on gate or metric regressions.

    Follows the exact `crates/cozy-eval/src/{report.rs,validity.rs}` schema:
    - `gate.verdict` in `SCREAMING_SNAKE_CASE` (`PASS`, `FAIL`, `INDETERMINATE`, `DEGENERATE`).
    - `aggregates` as `BTreeMap<String, ModelAggregate>` with nested `MetricStats` (`.mean`)
      and per-track `tracks.<track>.ssim_luma.mean` (pixel parity enforced only on `paired-parity`).
    - `items` (`ItemEvalScore`) nesting `signal.is_degenerate`, `copy_paste.verbatim_copy_suspected`,
      `status`, and `failure_flags`.
    """
    try:
        with open(report_path) as f:
            raw = cast(object, json.load(f))
    except (OSError, ValueError) as exc:
        return [f'cozy-eval: cannot read {report_path}: {exc}'], []
    if not isinstance(raw, dict):
        return [f'cozy-eval: malformed report {report_path}'], []

    fails: list[str] = []
    notes: list[str] = []

    proto_obj = raw.get('protocol')
    eval_lane = ''
    if isinstance(proto_obj, Mapping):
        eval_lane = str(proto_obj.get('eval_lane') or '').strip().lower()

    gate_obj = raw.get('gate')
    if isinstance(gate_obj, Mapping):
        verdict_raw = str(gate_obj.get('verdict') or '').strip()
        verdict_norm = verdict_raw.upper()
        reasons_obj = gate_obj.get('reasons')
        reasons = [str(r) for r in reasons_obj] if isinstance(reasons_obj, list) else []
        if verdict_norm in ('FAIL', 'DEGENERATE', 'INDETERMINATE'):
            fails.append(f'cozy-eval gate verdict={verdict_norm}: {"; ".join(reasons) or "quality gate failed"}')
        elif verdict_norm == 'PASS':
            notes.append(f'cozy-eval gate verdict=PASS' + (f': {"; ".join(reasons)}' if reasons else ''))
        else:
            fails.append(f'cozy-eval gate invalid/missing verdict={verdict_raw!r}')
    else:
        fails.append('cozy-eval: missing gate verdict in scores.json')

    items_obj = raw.get('items')
    evaluated_items = 0
    if isinstance(items_obj, list):
        for item in items_obj:
            if not isinstance(item, Mapping):
                continue
            evaluated_items += 1
            item_id = f"{item.get('model', '?')}/{item.get('track', '?')}/{item.get('item_id', '?')}"
            status = str(item.get('status') or '')
            if status and status.lower() != 'ok':
                fails.append(f'cozy-eval {item_id}: status={status}')
            signal_obj = item.get('signal')
            if isinstance(signal_obj, Mapping) and signal_obj.get('is_degenerate') is True:
                fails.append(f'cozy-eval {item_id}: signal.is_degenerate=true (corrupted/blank output)')
            cp_obj = item.get('copy_paste')
            if isinstance(cp_obj, Mapping) and cp_obj.get('verbatim_copy_suspected') is True:
                cp_why = cp_obj.get('reason')
                fails.append(f'cozy-eval {item_id}: verbatim copy suspected' + (f' ({cp_why})' if cp_why else ''))
            vlm_obj = item.get('vlm')
            if isinstance(vlm_obj, Mapping) and vlm_obj.get('copy_paste_detected') is True:
                fails.append(f'cozy-eval {item_id}: vlm copy_paste_detected=true')
            vlm_err = item.get('vlm_error')
            if isinstance(vlm_err, str) and vlm_err.strip():
                fails.append(f'cozy-eval {item_id}: vlm_error={vlm_err.strip()}')
            video_obj = item.get('video')
            if isinstance(video_obj, Mapping):
                frozen_r = _as_float(video_obj.get('frozen_frame_ratio'))
                frame_cnt = _as_float(video_obj.get('frame_count'))
                if frozen_r is not None and frame_cnt is not None and frame_cnt >= 2 and frozen_r >= 0.9:
                    fails.append(f'cozy-eval {item_id}: frozen video (frozen_frame_ratio={frozen_r:.2f})')
            flags_obj = item.get('failure_flags')
            if isinstance(flags_obj, list) and flags_obj:
                fails.append(f'cozy-eval {item_id}: failure_flags={", ".join(str(fl) for fl in flags_obj)}')

    # Real schema: `aggregates` is BTreeMap<String, ModelAggregate> keyed by model name.
    metric_keys = (
        'vlm_overall_mean',
        'vlm_sc_mean',
        'face_id_mean',
        'pass_rate_mean',
        'clip_i_mean',
        'dinov2_i_mean',
        'dinov2_video_mean',
        'temporal_ssim_mean',
        'ssim_mean',
    )
    buckets: dict[str, list[float]] = {k: [] for k in metric_keys}
    input_ssim_vals: list[float] = []
    cand_means: dict[str, float] = {}
    agg_obj = raw.get('aggregates')
    evaluated_models = 0
    if agg_obj is not None and not isinstance(agg_obj, Mapping):
        fails.append('cozy-eval: malformed aggregates (expected object keyed by model name)')
    elif isinstance(agg_obj, Mapping):
        field_map = (
            ('vlm_overall', 'vlm_overall_mean'),
            ('vlm_sc', 'vlm_sc_mean'),
            ('face_id', 'face_id_mean'),
            ('clip_i_sim', 'clip_i_mean'),
            ('dinov2_i', 'dinov2_i_mean'),
            ('dinov2_subject_consistency', 'dinov2_video_mean'),
            ('temporal_ssim', 'temporal_ssim_mean'),
        )
        for model_name, model_agg in agg_obj.items():
            if not isinstance(model_agg, Mapping):
                continue
            evaluated_models += 1
            total_val = _as_float(model_agg.get('total'))
            ok_val = _as_float(model_agg.get('ok'))
            if total_val is not None and total_val <= 0:
                fails.append(f'cozy-eval {model_name}: total evaluated items is 0')
            if ok_val is not None and total_val is not None and total_val > 0 and ok_val <= 0:
                fails.append(f'cozy-eval {model_name}: zero ok items (0/{int(total_val)})')
            if (pr := _as_float(model_agg.get('pass_rate'))) is not None:
                buckets['pass_rate_mean'].append(pr)
            for rust_field, cand_key in field_map:
                if (v := _metric_stat_mean(model_agg, rust_field)) is not None:
                    buckets[cand_key].append(v)
            tracks_obj = model_agg.get('tracks')
            if isinstance(tracks_obj, Mapping):
                for track_agg in tracks_obj.values():
                    if not isinstance(track_agg, Mapping):
                        continue
                    if (ssim_v := _metric_stat_mean(track_agg, 'ssim_luma')) is not None:
                        if eval_lane == 'quality-benchmark':
                            # In quality-benchmark lane, TrackAggregate.ssim_luma measures similarity vs input ref
                            # (guarded by verbatim_copy_suspected), not paired output parity.
                            input_ssim_vals.append(ssim_v)
                        else:
                            buckets['ssim_mean'].append(ssim_v)
        for k, vals in buckets.items():
            if vals:
                cand_means[k] = round(sum(vals) / len(vals), 4)

    if evaluated_models == 0 and evaluated_items == 0:
        fails.append('cozy-eval: report evaluated zero models and zero items')

    if cand_means:
        notes.append('cozy-eval means: ' + ', '.join(f'{k}={v:.4f}' for k, v in sorted(cand_means.items())))
    if input_ssim_vals:
        notes.append(f'cozy-eval quality-benchmark input ssim_luma mean={sum(input_ssim_vals) / len(input_ssim_vals):.4f}')

    if reference:
        ref_floats = {
            k: v
            for k, raw_v in reference.items()
            if (v := _as_float(raw_v)) is not None
            and not (k == 'ssim_mean' and eval_lane == 'quality-benchmark')
        }
        mf, mn = evaluate_quality_metrics(
            cand_means,
            ref_floats,
            tolerances=tolerances,
            name='cozy-eval',
            fail_on_missing=True,
        )
        fails.extend(mf)
        notes.extend(mn)

    return fails, notes


def dots(path: str) -> float:
    """The decoder's 2-px pattern, in 8-bit levels: each 2x2 sublattice position's mean of luminance minus its 4x4 box
    average, over the 2x2 blocks that are wholly opaque; their mean |offset|. A flat field or a transparent background
    holds none."""
    import numpy as np

    with Image.open(path) as im:
        im.load()
        y = np.asarray(im.convert('L'), dtype=np.float64)
        h, w = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
        pad = np.pad(y, ((2, 1), (2, 1)), mode='reflect')
        c = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        hp = (y - (c[4:, 4:] - c[:-4, 4:] - c[4:, :-4] + c[:-4, :-4])[: y.shape[0], : y.shape[1]] / 16)[:h, :w]
        keep = np.ones((h // 2, w // 2), dtype=bool)
        if im.mode in ('RGBA', 'LA'):
            a = np.asarray(im.getchannel('A'))[:h, :w] == 255
            keep = a[0::2, 0::2] & a[0::2, 1::2] & a[1::2, 0::2] & a[1::2, 1::2]
        if keep.sum() < 4096:
            return 0.0
        m = np.array([[hp[i::2, j::2][keep].mean() for j in range(2)] for i in range(2)])
        return float(np.abs(m - m.mean()).mean())


def frames(path: str, n: int = 3) -> list[Image.Image]:
    with tempfile.TemporaryDirectory() as d:
        probe = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            raise RuntimeError(f'ffprobe failed (exit {probe.returncode}): {probe.stderr.strip()[:200]}')
        try:
            dur = float(probe.stdout.strip() or 0)
        except ValueError as exc:
            raise RuntimeError(f'ffprobe returned non-numeric duration {probe.stdout.strip()!r}') from exc
        if not (math.isfinite(dur) and dur > 0):
            raise RuntimeError(f'invalid video duration {dur}')
        for i in range(n):
            frame_out = os.path.join(d, f'{i}.png')
            res = subprocess.run(
                ['ffmpeg', '-v', 'error', '-y', '-ss', f'{dur * (i + 1) / (n + 1):.3f}', '-i', path, '-frames:v', '1', frame_out],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f'ffmpeg failed extracting frame {i} (exit {res.returncode}): {res.stderr.strip()[:200]}')
        frame_paths = sorted(glob.glob(os.path.join(d, '*.png')))
        out_frames: list[Image.Image] = []
        for fp in frame_paths:
            with Image.open(fp) as fr:
                fr.load()
                out_frames.append(fr.convert('RGB').copy())
        if not out_frames:
            raise RuntimeError('ffmpeg produced zero video frames')
        return out_frames


def soft(cells: dict[str, list[tuple[float, float]]], passed: list[QualityPass]) -> tuple[str, bool]:
    """Whether the renders went soft: against each passed gate, the sharpness median over the cells both judged; soft
    when it is BUDGET under every one of theirs. A passed gate that judged none of these cells holds nothing."""
    def median(of: dict[str, list[tuple[float, float]]], names: list[str]) -> float:
        return float(statistics.median([s for n in names for _, s in of[n]]))
    held = [(h, sorted(set(cells) & set(h.get('cells') or {}))) for h in passed]
    held = [(h, names) for h, names in held if names]
    if not held:
        return (' (no passed gate judged these cells: not held)' if passed else ''), False
    pairs = [(median(cells, names), median(h['cells'], names), len(names)) for h, names in held]
    said = ', '.join(f'{ours:.3f} against {theirs:.3f} on {n} cells' for ours, theirs, n in pairs)
    return f' (against the last passed: {said}; budget {BUDGET})', all(ours < theirs - BUDGET for ours, theirs, _ in pairs)


def _read_tsv(path: str) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return dict(l.rstrip('\n').split('\t', 1) for l in f if '\t' in l)


def check(gate: GateHistory) -> tuple[list[str], list[str]]:
    out, base = gate['out'], gate.get('baseline') or {}
    prompts = _read_tsv(os.path.join(out, 'prompts.tsv'))
    captions = _read_tsv(os.path.join(out, 'captions.tsv'))
    seeds = _read_tsv(os.path.join(out, 'seeds.tsv'))
    label_path = os.path.join(out, 'label')
    if os.path.exists(label_path):
        with open(label_path) as lf:
            label = lf.read().strip()
    else:
        label = 'unlabelled'
    kept: dict[str, QualityRef]
    refs, kept = base.get('quality_ref') or {}, {}
    tolerances: QualityTolerances = base.get('tolerances') or {}
    fails: list[str]
    notes: list[str]
    cells: dict[str, list[tuple[float, float]]]
    fails, notes, cells = [], [], {}
    with open(os.path.join(out, 'cells.tsv')) as cf:
        cell_lines = [line.rstrip('\n') for line in cf if line.strip()]
    # Every image/video output, judged or not: blank/flat/collapsed/corrupt/non-finite decodes fail loudly.
    bad_decode_cells: set[str] = set()
    line: str | None
    for line in cell_lines:
        name, _, number = line.split('\t')[:3]
        run = Run.read(os.path.join(out, name + '.json')) if number.isdigit() else None
        ref_entry = refs.get(name) or {}
        ref_file = ref_entry.get('ref_file')
        for f in (run.outputs if run else ()):
            try:
                ims = [rgb(f)] if f.endswith(('.png', '.webp', '.jpg')) else frames(f) if f.endswith('.mp4') else []
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                bad_decode_cells.add(name)
                kind = 'video' if f.endswith('.mp4') else 'image'
                fails.append(f'pixels {name}: {os.path.basename(f)} corrupt/unreadable {kind}: {exc}')
                continue
            for im in ims:
                for issue in image_signal_issues(im):
                    fails.append(f'pixels {name}: {os.path.basename(f)} {issue}: a failed or non-finite decode')
            if f.endswith('.mp4') and video_frames_frozen(ims):
                fails.append(f'pixels {name}: {os.path.basename(f)} frozen video frames (static output)')
            if ref_file and ims and f.endswith(('.png', '.webp', '.jpg')):
                cand_ref_path = ref_file if os.path.isabs(ref_file) else os.path.join(out, ref_file)
                if os.path.exists(cand_ref_path):
                    try:
                        ref_im = rgb(cand_ref_path)
                    except (OSError, ValueError, RuntimeError) as exc:
                        fails.append(f'quality {name}: corrupt/unreadable reference {os.path.basename(cand_ref_path)}: {exc}')
                        continue
                    ssim_val = compute_ssim(ims[0], ref_im)
                    cand_map: dict[str, float] = {'ssim': ssim_val}
                    base_map = {
                        k: v for k, raw_v in ref_entry.items()
                        if k != 'ref_file' and (v := _as_float(raw_v)) is not None
                    }
                    sf, sn = evaluate_quality_metrics(cand_map, base_map, tolerances=tolerances, name=f'quality {name}')
                    fails.extend(sf)
                    notes.extend(sn)
            if run and candidate(run.target) == 'qwen-image-2' and f.endswith(('.png', '.webp')):
                try:
                    level = dots(f)
                except (OSError, ValueError) as exc:
                    bad_decode_cells.add(name)
                    fails.append(f'dots {name}: {os.path.basename(f)} unreadable image: {exc}')
                    continue
                if level > DOTS:
                    fails.append(f'dots {name}: {os.path.basename(f)} carries a 2-px dot grid of {level:.2f} levels, over {DOTS}: '
                                 "Qwen-Image-2.1's stock VAE decoder (se-155)")
                else:
                    notes.append(f'dots {name}: {level:.2f} levels')
    for eval_path in (os.path.join(out, 'cozy-eval', 'scores.json'), os.path.join(out, 'scores.json')):
        if os.path.exists(eval_path):
            eval_ref: QualityEvalRef = base.get('quality_eval') or {}
            ef, en = evaluate_cozy_eval_report(eval_path, cast(Mapping[str, object], eval_ref), tolerances=tolerances)
            fails.extend(ef)
            notes.extend(en)
            break
    names = [l.split('\t')[0] for l in cell_lines]
    made, mentions = sources(out, names)
    for line in cell_lines:
        name, _, number = line.split('\t')[:3]
        # Judged against its caption, else its prompt; an empty caption says its prompt is an instruction: not judged.
        if not number.isdigit() or not (captions.get(name) or (name in prompts and name not in captions)):
            continue
        run = Run.read(os.path.join(out, name + '.json'))
        files = run.outputs if run else ()
        media_files = [f for f in files if f.endswith(('.png', '.webp', '.jpg', '.mp4'))]
        if not media_files or name in bad_decode_cells:
            continue
        try:
            ims = (
                [rgb(f) for f in files if f.endswith(('.png', '.webp', '.jpg'))]
                + [fr for f in files if f.endswith('.mp4') for fr in frames(f)]
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            fails.append(f'quality {name}: corrupt/unreadable media: {exc}')
            continue
        if not ims:
            fails.append(f'quality {name}: decoded zero frames from {len(media_files)} media output(s)')
            continue
        text = judged(name, prompts, captions, made, mentions)
        if text != prompts.get(name):
            notes.append(f'quality {name}: judged against "{text}"')
        cells[name] = judge(ims, text)
        worst = min(a for a, _ in cells[name])
        if not any(f.endswith('.mp4') for f in files):
            floor = FLOORS.get(name, FLOOR)
            if worst < floor:
                fails.append(f'quality {name}: adherence {worst:.3f} under {floor}: not what its prompt asked for (noise, flat, broken)')
            continue
        key = hashlib.sha256(f'{prompts.get(name, text)}\t{seeds.get(name, "")}'.encode()).hexdigest()[:16]
        ref = refs.get(name) or {}
        kept[name] = {'key': key, 'adherence': worst, 'label': label}
        if ref.get('key') != key:
            notes.append(f'quality {name}: adherence {worst:.3f}; no passed gate on this prompt and seed to hold it against')
        elif worst < ref['adherence'] - MARGIN:
            fails.append(f'quality {name}: adherence {worst:.3f} under {ref["label"]}\'s {ref["adherence"]:.3f} - {MARGIN} on the same prompt and seed')
        else:
            notes.append(f'quality {name}: adherence {worst:.3f} against {ref["label"]}\'s {ref["adherence"]:.3f} on the same prompt and seed')
    base['quality_ref'] = {**refs, **kept}
    if not cells:
        return fails, notes
    adh = float(statistics.median([a for v in cells.values() for a, _ in v]))
    med = round(float(statistics.median([s for v in cells.values() for _, s in v])), 4)
    hist = base.setdefault('quality', [])
    line = f'quality: {len(cells)} cells, adherence median {adh:.3f}, sharpness median {med:.3f}'
    held, failed = soft(cells, hist[-KEEP:])
    line += held
    if failed:
        fails.append(line + ': the renders went soft')
    else:
        notes.append(line)
    hist.append({'sharpness': med, 'adherence': round(adh, 4), 'cells': cells, 'label': label})
    del hist[:-KEEP]
    return fails, notes


if __name__ == '__main__':
    out = sys.argv[1].rstrip('/')
    base: Baseline = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else {}
    fails, notes = check({'out': out, 'baseline': base})
    for n in notes: print('note', n)
    for f in fails: print('FAIL', f)
    print('QUALITY', 'FAIL' if fails else 'PASS')
    sys.exit(1 if fails else 0)
