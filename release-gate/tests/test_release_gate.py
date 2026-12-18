"""Unit tests for the modernized Rust cozy + Strassen release gate tooling."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import cast

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RG = ROOT / 'release-gate'
if str(RG) not in sys.path:
    sys.path.insert(0, str(RG))

import ledger  # noqa: E402
import perf_judge  # noqa: E402
import quality  # noqa: E402
from runs import GateHistory  # noqa: E402

_HAS_NUMPY = importlib.util.find_spec('numpy') is not None

TEMPLATE_PATH = RG / 'templates' / 'v0.1.0-baseline.json'


def _load_quality_suite_check() -> Callable[[GateHistory], tuple[list[str], list[str]]]:
    path = RG / 'suites' / 'quality' / 'check.py'
    spec = importlib.util.spec_from_file_location('quality_suite_check_test', path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return cast(Callable[[GateHistory], tuple[list[str], list[str]]], getattr(mod, 'check'))


def _make_textured_image(path: Path, *, shift: int = 0) -> None:
    """Create a synthetic textured RGB image that passes flat/blank detection and produces deterministic SSIM."""
    im = Image.new('RGB', (128, 128), (30, 40, 60))
    draw = ImageDraw.Draw(im)
    for idx in range(0, 128, 16):
        color = ((idx * 3 + shift) % 256, (255 - idx + shift) % 256, (100 + idx * 2) % 256)
        draw.rectangle([idx, 8, min(127, idx + 12), 118], fill=color, outline=(250, 240, 220))
    draw.ellipse([24 + shift, 24, 96 + shift, 96], fill=(220, 120, 40), outline=(255, 255, 255))
    im.save(path)


def _metric_stats(mean: float) -> dict[str, float | int]:
    return {
        'count': 1,
        'mean': mean,
        'median': mean,
        'p10': mean,
        'p90': mean,
        'min': mean,
        'max': mean,
    }


def _rust_eval_report(
    *,
    verdict: str = 'PASS',
    reasons: list[str] | None = None,
    eval_lane: str = 'quality-benchmark',
    vlm_overall: float | None = 8.0,
    vlm_sc: float | None = 8.0,
    clip_i_sim: float = 0.80,
    dinov2_i: float = 0.84,
    ssim_luma: float | None = None,
    item_status: str = 'ok',
    is_degenerate: bool = False,
    verbatim_copy_suspected: bool = False,
    failure_flags: list[str] | None = None,
) -> dict[str, object]:
    """Build a fixture matching the exact `crates/cozy-eval/src/{report.rs,validity.rs}` EvalReport JSON schema."""
    track = 'edit' if eval_lane == 'paired-parity' else 't2i'
    track_agg: dict[str, object] = {
        'track': track,
        'total': 1,
        'ok': 1 if item_status == 'ok' else 0,
        'passed': 1 if verdict == 'PASS' else 0,
        'pass_rate': 1.0 if verdict == 'PASS' else 0.0,
        'vlm_sc': _metric_stats(vlm_sc) if vlm_sc is not None else None,
        'vlm_overall': _metric_stats(vlm_overall) if vlm_overall is not None else None,
        'face_id': None,
        'subject_sim': None,
        'image_text_sim': None,
        'clip_i_sim': _metric_stats(clip_i_sim),
        'dinov2_i': _metric_stats(dinov2_i),
        'ssim_luma': _metric_stats(ssim_luma) if ssim_luma is not None else None,
        'psnr_db': _metric_stats(38.5) if eval_lane == 'paired-parity' else None,
        'elapsed_s': _metric_stats(4.2),
        'flag_counts': {},
    }
    item: dict[str, object] = {
        'model': 'sdxl',
        'track': track,
        'item_id': 't2i_01_counting_boxes' if track == 't2i' else 'edit_01_bg_beach_sunset',
        'category': 'counting',
        'is_human': False,
        'expect_scene_change': False,
        'status': item_status,
        'elapsed_s': 4.2,
        'signal': {
            'luma_mean': 0.45,
            'luma_std': 0.0001 if is_degenerate else 0.18,
            'laplacian_var': 0.0 if is_degenerate else 0.025,
            'mean_saturation': 0.0 if is_degenerate else 0.31,
            'luma_entropy_bits': 0.0 if is_degenerate else 5.1,
            'is_degenerate': is_degenerate,
        },
        'copy_paste': (
            {
                'ssim_luma': ssim_luma if ssim_luma is not None else 0.95,
                'ssim_rgb': 0.94,
                'ms_ssim': 0.94,
                'norm_l1': 0.02,
                'mse': 0.001,
                'psnr_db': 38.5,
                'frac_changed': 0.01,
                'edge_diff': 0.02,
                'hist_sim': 0.98,
                'verbatim_copy_suspected': verbatim_copy_suspected,
            }
            if (ssim_luma is not None or verbatim_copy_suspected)
            else None
        ),
        'failure_flags': failure_flags or [],
    }
    return {
        'protocol': {
            'schema_version': 1,
            'suite_name': 'quality',
            'eval_lane': eval_lane,
            'changes': [],
            'git_sha': '0123456',
            'runtime_version': '0.1.0',
            'machine': 'rtx-4090-test',
            'gpu_model': 'rtx-4090',
            'execution_lane': 'int8',
            'seed': 42,
            'timestamp_utc': '2026-12-15T00:00:00Z',
            'same_pod': True,
        },
        'protocol_digest': 'sha256:' + ('0' * 64),
        'models': ['sdxl'],
        'tracks': [track],
        'aggregates': {
            'sdxl': {
                'model': 'sdxl',
                'total': 1,
                'ok': 1 if item_status == 'ok' else 0,
                'passed': 1 if verdict == 'PASS' else 0,
                'pass_rate': 1.0 if verdict == 'PASS' else 0.0,
                'vlm_sc': _metric_stats(vlm_sc) if vlm_sc is not None else None,
                'vlm_overall': _metric_stats(vlm_overall) if vlm_overall is not None else None,
                'face_id': None,
                'subject_sim': None,
                'image_text_sim': None,
                'clip_i_sim': _metric_stats(clip_i_sim),
                'dinov2_i': _metric_stats(dinov2_i),
                'elapsed_s': _metric_stats(4.2),
                'diversity': None,
                'flag_counts': {},
                'tracks': {track: track_agg},
            }
        },
        'gate': {
            'verdict': verdict,
            'reasons': reasons or [],
        },
        'items': [item],
    }


class PerfJudgeRegressionTests(unittest.TestCase):
    def test_baseline_gate_passes_within_tolerance(self) -> None:
        template = cast(dict[str, object], json.loads(TEMPLATE_PATH.read_text()))
        candidate_cells: dict[str, dict[str, object]] = {
            'quality-sdxl': {
                'status': 'completed',
                'steady_ms': 152,  # +4.8% vs 145 ms (< 10%)
                'execution_ms': 4450,  # +6.0% vs 4200 ms (< 10%)
                'sm_mhz': 2520,
                'stages': {'encode_prompt': 115.0, 'denoise': 3120.0, 'vae_decode': 420.0},
            },
            'quality-klein': {
                'status': 'completed',
                'steady_ms': 430,  # +4.9%
                'execution_ms': 10200,  # +4.1%
                'sm_mhz': 2520,
                'stages': {'upsampling prompt': 1000.0, 'encode': 390.0, 'denoise': 7150.0, 'vae_decode': 760.0},
            },
            'quality-qwen2': {
                'status': 'completed',
                'steady_ms': 610,  # +3.4%
                'execution_ms': 6650,  # +3.9%
                'sm_mhz': 2520,
                'stages': {'encode': 430.0, 'denoise': 4680.0, 'vae_decode': 635.0},
            },
            'h3': {
                'status': 'completed',
                'steady_ms': 29900,  # +4.9%
                'execution_ms': 345000,  # +4.5%
                'sm_mhz': 2520,
                'stages': {'condition_text': 4300.0, 'denoise': 308000.0, 'decode_video': 18500.0, 'decode_audio': 1420.0},
            },
        }
        report = perf_judge.evaluate_baseline_gate(candidate_cells, template)
        self.assertTrue(report.passed, report.failures)
        self.assertEqual(len(report.failures), 0)

    def test_baseline_gate_fails_loudly_on_gt_10_pct_regression_with_stage_diff(self) -> None:
        template = cast(dict[str, object], json.loads(TEMPLATE_PATH.read_text()))
        candidate_cells: dict[str, dict[str, object]] = {
            'quality-sdxl': {
                'status': 'completed',
                'steady_ms': 190,  # +31.0% vs 145 ms (> 10%)
                'execution_ms': 5350,  # +27.4% vs 4200 ms (> 10%)
                'sm_mhz': 2520,
                'stages': {'encode_prompt': 112.0, 'denoise': 4050.0, 'vae_decode': 420.0},
            },
            'quality-klein': {'status': 'completed', 'steady_ms': 410, 'execution_ms': 9800, 'sm_mhz': 2520},
            'quality-qwen2': {'status': 'completed', 'steady_ms': 590, 'execution_ms': 6400, 'sm_mhz': 2520},
            'h3': {'status': 'completed', 'steady_ms': 28500, 'execution_ms': 330000, 'sm_mhz': 2520},
        }
        report = perf_judge.evaluate_baseline_gate(candidate_cells, template)
        self.assertFalse(report.passed)
        joined = '\n'.join(report.failures)
        self.assertIn('quality-sdxl', joined)
        self.assertIn('denoise 2950->4050ms (+1100ms, +37.3%)', joined)
        self.assertIn('+10%', joined)

    def test_baseline_gate_fails_loudly_on_oom_or_missing_passing_cell(self) -> None:
        baseline: dict[str, object] = {
            'sku': 'rtx-4090',
            'cells': {
                'sdxl': {'good': [{'target': 'sdxl/generate', 'gemm': [], 'attention': [], 'steady_ms': 140, 'status': 'completed'}]},
                'klein': {'good': [{'target': 'flux.3-klein/generate_turbo', 'gemm': [], 'attention': [], 'steady_ms': 400, 'status': 'completed'}]},
            },
        }
        candidate: dict[str, dict[str, object]] = {
            'sdxl': {'status': 'failed', 'reason': 'device_out_of_memory: OOM during denoise'},
        }
        report = perf_judge.evaluate_baseline_gate(candidate, baseline)
        self.assertFalse(report.passed)
        joined = '\n'.join(report.failures)
        self.assertIn('sdxl', joined)
        self.assertIn('device_out_of_memory', joined)
        self.assertIn('klein: missing in candidate', joined)

    def test_empty_baseline_and_missing_metrics_and_passed_false_fail_loudly(self) -> None:
        self.assertIsNotNone(perf_judge.is_oom_or_error({'passed': False}))

        empty_report = perf_judge.evaluate_baseline_gate({'sdxl': {'status': 'completed', 'steady_ms': 100}}, {})
        self.assertFalse(empty_report.passed)
        self.assertTrue(any('no cells mapping' in f for f in empty_report.failures))

        zero_passing_base: dict[str, object] = {
            'cells': {
                'sdxl': {'good': [{'status': 'failed', 'reason': 'prior failure'}]},
            },
        }
        zero_report = perf_judge.evaluate_baseline_gate({'sdxl': {'status': 'completed', 'steady_ms': 100}}, zero_passing_base)
        self.assertFalse(zero_report.passed)
        self.assertTrue(any('zero passing cells' in f for f in zero_report.failures))

        timed_base: dict[str, object] = {
            'cells': {
                'sdxl': {'good': [{'status': 'completed', 'steady_ms': 145, 'execution_ms': 4200}]},
            },
        }
        missing_metrics_report = perf_judge.evaluate_baseline_gate({'sdxl': {'status': 'completed'}}, timed_base)
        self.assertFalse(missing_metrics_report.passed)
        self.assertTrue(any('timing metrics missing' in f for f in missing_metrics_report.failures), missing_metrics_report.failures)


class QualityRegressionTests(unittest.TestCase):
    def test_signal_integrity_and_metric_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            good_a = p / 'good_a.png'
            good_b = p / 'good_b.png'
            blank = p / 'blank.png'
            shifted = p / 'shifted.png'
            _make_textured_image(good_a, shift=0)
            _make_textured_image(good_b, shift=0)
            Image.new('RGB', (128, 128), (0, 0, 0)).save(blank)
            _make_textured_image(shifted, shift=22)

            self.assertEqual(quality.image_signal_issues(quality.rgb(str(good_a))), [])
            blank_issues = quality.image_signal_issues(quality.rgb(str(blank)))
            self.assertTrue(blank_issues, 'blank image must fail signal integrity')
            self.assertGreater(quality.compute_ssim(quality.rgb(str(good_a)), quality.rgb(str(good_b))), 0.99)
            self.assertLess(quality.compute_ssim(quality.rgb(str(good_a)), quality.rgb(str(shifted))), 0.85)

        fails, notes = quality.evaluate_quality_metrics(
            {'vlm_overall_mean': 7.8, 'clip_i_mean': 0.79, 'dinov2_i': 0.84, 'ssim': 0.93},
            {'vlm_overall_mean': 8.0, 'clip_i_mean': 0.80, 'dinov2_i': 0.85, 'ssim': 0.94},
            name='clean',
        )
        self.assertEqual(fails, [], notes)

        drop_fails, _ = quality.evaluate_quality_metrics(
            {'vlm_overall_mean': 6.5, 'clip_i_mean': 0.65, 'dinov2_i': 0.72, 'ssim': 0.70},
            {'vlm_overall_mean': 8.0, 'clip_i_mean': 0.80, 'dinov2_i': 0.85, 'ssim': 0.94},
            name='regressed',
        )
        self.assertEqual(len(drop_fails), 4)
        joined = '\n'.join(drop_fails)
        self.assertIn('VIEScore O', joined)
        self.assertIn('CLIP-I', joined)
        self.assertIn('DINOv2-I', joined)
        self.assertIn('SSIM', joined)

        # Vanished metrics fail closed when fail_on_missing=True.
        vanished_fails, _ = quality.evaluate_quality_metrics(
            {'clip_i_mean': 0.80},
            {'vlm_overall_mean': 8.0, 'clip_i_mean': 0.80},
            name='vanished',
            fail_on_missing=True,
        )
        self.assertTrue(any('vanished' in f for f in vanished_fails), vanished_fails)

    def test_quality_suite_and_real_cozy_eval_schema(self) -> None:
        suite_check = _load_quality_suite_check()
        with tempfile.TemporaryDirectory() as tmp:
            gate_dir = Path(tmp) / 'gate'
            files_dir = gate_dir / 'project' / 'files'
            eval_dir = gate_dir / 'cozy-eval'
            files_dir.mkdir(parents=True)
            eval_dir.mkdir(parents=True)

            img_path = files_dir / ('a' * 64 + '.png')
            _make_textured_image(img_path)
            (gate_dir / 'label').write_text('cozy0.29.0-strassen-test')
            (gate_dir / 'cells.tsv').write_text('quality-sdxl\tsdxl/generate\t1\n')
            (gate_dir / 'quality-sdxl.json').write_text(
                json.dumps(
                    {
                        'number': 1,
                        'status': 'completed',
                        'target': 'sdxl/generate',
                        'output': [{'sha256': 'sha256:' + ('a' * 64)}],
                    }
                )
            )
            good_scores = _rust_eval_report(
                verdict='PASS',
                eval_lane='quality-benchmark',
                vlm_overall=8.1,
                vlm_sc=8.1,
                clip_i_sim=0.80,
                dinov2_i=0.84,
                ssim_luma=0.35,  # scene-change input similarity must NOT trigger paired-parity SSIM fail
            )
            (eval_dir / 'scores.json').write_text(json.dumps(good_scores))

            baseline = json.loads(TEMPLATE_PATH.read_text())
            q_fails, _ = quality.check({'out': str(gate_dir), 'baseline': baseline})
            self.assertEqual(q_fails, [], q_fails)
            s_fails, _ = suite_check({'out': str(gate_dir), 'baseline': baseline})
            self.assertEqual(s_fails, [], s_fails)

            # Paired-parity lane enforces tracks.<track>.ssim_luma.mean against ssim_min / baseline.
            parity_drop_scores = _rust_eval_report(
                verdict='PASS',
                eval_lane='paired-parity',
                vlm_overall=8.0,
                vlm_sc=8.0,
                clip_i_sim=0.80,
                dinov2_i=0.84,
                ssim_luma=0.72,
            )
            (eval_dir / 'scores.json').write_text(json.dumps(parity_drop_scores))
            parity_fails, _ = quality.evaluate_cozy_eval_report(
                str(eval_dir / 'scores.json'),
                cast(dict[str, object], baseline['quality_eval']),
                tolerances=baseline['tolerances'],
            )
            self.assertTrue(any('SSIM' in f for f in parity_fails), parity_fails)

            # INDETERMINATE and DEGENERATE verdicts fail loudly regardless of casing.
            for verdict in ('INDETERMINATE', 'indeterminate', 'DEGENERATE', 'FAIL', 'fail'):
                v_report = _rust_eval_report(verdict=verdict, reasons=[f'verdict={verdict}'])
                (eval_dir / 'scores.json').write_text(json.dumps(v_report))
                vf, _ = quality.evaluate_cozy_eval_report(str(eval_dir / 'scores.json'))
                self.assertTrue(any(verdict.upper() in f for f in vf), f'{verdict}: {vf}')

            # Corrupt output + nested ItemEvalScore flags + metric drops all fail loudly.
            Image.new('RGB', (128, 128), (128, 128, 128)).save(img_path)
            bad_scores = _rust_eval_report(
                verdict='FAIL',
                reasons=['vlm_overall dropped below floor'],
                vlm_overall=5.2,
                vlm_sc=5.2,
                clip_i_sim=0.60,
                dinov2_i=0.65,
                item_status='missing',
                is_degenerate=True,
                verbatim_copy_suspected=True,
                failure_flags=['degenerate_output', 'verbatim_copy'],
            )
            (eval_dir / 'scores.json').write_text(json.dumps(bad_scores))
            bad_q_fails, _ = quality.check({'out': str(gate_dir), 'baseline': baseline})
            joined_q = '\n'.join(bad_q_fails)
            self.assertIn('flat/blank', joined_q)
            self.assertIn('cozy-eval gate verdict=FAIL', joined_q)
            self.assertIn('signal.is_degenerate=true', joined_q)
            self.assertIn('verbatim copy suspected', joined_q)
            self.assertIn('failure_flags=', joined_q)
            bad_s_fails, _ = suite_check({'out': str(gate_dir), 'baseline': baseline})
            self.assertTrue(len(bad_s_fails) >= 5, bad_s_fails)

    def test_corrupt_media_and_empty_quality_suite_fail_loudly(self) -> None:
        suite_check = _load_quality_suite_check()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1. seen == 0 fails loudly in suites/quality/check.py
            empty_gate = t / 'empty_gate'
            empty_gate.mkdir()
            (empty_gate / 'cells.tsv').write_text('sdxl\tsdxl/generate\t1\n')
            empty_fails, _ = suite_check({'out': str(empty_gate), 'baseline': {}})
            self.assertTrue(any('zero quality-*' in f for f in empty_fails), empty_fails)

            # 2. Corrupt/truncated PNG + corrupt .mp4 record crisp FAILs instead of crashing or skipping.
            bad_gate = t / 'bad_media'
            files_dir = bad_gate / 'project' / 'files'
            files_dir.mkdir(parents=True)
            bad_png = files_dir / ('b' * 64 + '.png')
            bad_png.write_bytes(b'\x89PNG\r\n\x1a\ntruncated')
            bad_mp4 = files_dir / ('c' * 64 + '.mp4')
            bad_mp4.write_bytes(b'not-an-mp4')
            (bad_gate / 'cells.tsv').write_text(
                'quality-img\tsdxl/generate\t1\n'
                'quality-vid\tminimax-h3/generate\t2\n'
            )
            (bad_gate / 'prompts.tsv').write_text('quality-img\ta sharp photo\nquality-vid\ta boat\n')
            (bad_gate / 'quality-img.json').write_text(
                json.dumps({'number': 1, 'status': 'completed', 'target': 'sdxl/generate', 'output': [{'sha256': 'sha256:' + ('b' * 64)}]})
            )
            (bad_gate / 'quality-vid.json').write_text(
                json.dumps({'number': 2, 'status': 'completed', 'target': 'minimax-h3/generate', 'output': [{'sha256': 'sha256:' + ('c' * 64)}]})
            )
            q_fails, _ = quality.check({'out': str(bad_gate), 'baseline': {}})
            self.assertTrue(any('quality-img' in f and 'corrupt/unreadable image' in f for f in q_fails), q_fails)
            self.assertTrue(any('quality-vid' in f and 'corrupt/unreadable video' in f for f in q_fails), q_fails)

            s_fails, _ = suite_check({'out': str(bad_gate), 'baseline': {}})
            self.assertTrue(any('quality-img' in f and 'corrupt/unreadable image' in f for f in s_fails), s_fails)
            self.assertTrue(any('quality-vid' in f and 'corrupt/unreadable video' in f for f in s_fails), s_fails)


class PlumbingAndLintTests(unittest.TestCase):
    def test_baselines_dir_has_no_template_collision(self) -> None:
        self.assertTrue(TEMPLATE_PATH.is_file(), f'missing template {TEMPLATE_PATH}')
        # Ensure release-gate/baselines/*.json has no template JSON lacking `groups` for bench.py / gate.sh.
        for json_file in (RG / 'baselines').glob('*.json'):
            data = json.loads(json_file.read_text())
            self.assertIn('groups', data, f'{json_file} collides with bench.py groups schema')

    @unittest.skipUnless(_HAS_NUMPY, 'bench.py requires numpy')
    def test_bench_newest_baseline_and_clock_zero_safe(self) -> None:
        import bench

        best = bench.newest_baseline(None)
        if best is not None:
            self.assertNotEqual(Path(best).resolve(), TEMPLATE_PATH.resolve())

        # Guard ZeroDivisionError in bench.judge when clock_mhz is 0.
        base_cell: bench.Cell = {
            'cold': None, 'warm': {'steady_ms': 100.0, 'clock_mhz': 0.0}, 'spread': {}, 'n': 1, 'runs': [],
            'output': None, 'failed': [], 'faults': [], 'kernels': None, 'transport': None, 'throttles': [],
            'stages': {}, 'series': [], 'builds': [], 'senders': [], 'cold_downloaded': False,
        }
        cand_cell: bench.Cell = {
            'cold': None, 'warm': {'steady_ms': 102.0, 'clock_mhz': 2500.0}, 'spread': {}, 'n': 1, 'runs': [],
            'output': None, 'failed': [], 'faults': [], 'kernels': None, 'transport': None, 'throttles': [],
            'stages': {}, 'series': [], 'builds': [], 'senders': [], 'cold_downloaded': False,
        }
        cdef: bench.CellDef = {
            'name': 'sdxl-8g', 'group': 'rtx-4090x1', 'cap': '', 'warm': '1', 'seed': '1',
            'target': 'sdxl/generate', 'args': '', 'before': '-', 'beats': '', 'like': '', 'route': '',
            'comfyui': '', 'guards': '',
        }
        cand_gate: bench.Gate = {
            'dir': '/tmp/gate',
            'group': 'rtx-4090x1',
            'pod': 'pod-b',
            'label': 'cand',
            'host': None,
            'reference': {},
            'cells': {'sdxl-8g': cand_cell},
            'comfyui': {},
            'invalid': None,
            'only': [],
        }
        verdicts = bench.judge(
            [cdef],
            cand_gate,
            {'pod': 'pod-a', 'label': 'base', 'reference': {}, 'cells': {'sdxl-8g': base_cell}, 'comfyui': {}},
            None, [], [], None, {},
        )
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0].verdict, 'PASS')

    def test_ledger_builtin_skip_and_compare_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gate_dir = t / 'gate'
            gate_dir.mkdir()
            (gate_dir / 'candidate.json').write_text(
                json.dumps({'cozy_sha256': 'a' * 64, 'strassen_sha256': 'b' * 64, 'models': []})
            )
            (gate_dir / 'reported.json').write_text(json.dumps({'cozy': '0.29.0', 'executor_sha256': 'b' * 64}))
            rows_path = t / 'recorded.jsonl'
            row = {
                'id': 'gate:100:sdxl:1',
                'at': '2026-12-15T00:00:00Z',
                'source': {'kind': 'gate', 'run': '100', 'cell': 'sdxl', 'record': 1},
                'workload': {'ask': 'ask-1'},
                'versions': {
                    'machine': {'cozy': '0.29.0', 'executor_sha256': 'b' * 64},
                    'cozy_sha256': 'a' * 64,
                    'strassen_sha256': 'b' * 64,
                    'package': 'builtin:sdxl',
                },
                'outcome': {'verdict': 'PASS'},
                'flaws': [],
            }
            rows_path.write_text(json.dumps(row) + '\n')
            self.assertTrue(ledger.skip(str(gate_dir), str(rows_path), 'sdxl', 'sdxl/generate', 'ask-1', None))

            # Changing strassen_sha256 must prevent skipping.
            (gate_dir / 'candidate.json').write_text(
                json.dumps({'cozy_sha256': 'a' * 64, 'strassen_sha256': 'c' * 64, 'models': []})
            )
            self.assertFalse(ledger.skip(str(gate_dir), str(rows_path), 'sdxl', 'sdxl/generate', 'ask-1', None))

    def test_verify_sh_cozy_promote_contract_and_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_cozy = b'#!/bin/sh\necho cozy 0.29.0\n'
            cozy_sha = hashlib.sha256(fake_cozy).hexdigest()
            g1 = t / 'gate-rtx-4090-quality'
            g2 = t / 'gate-rtx-5090-quality'
            for label, g in (('cozy0.29.0-rtx4090', g1), ('cozy0.29.0-rtx5090', g2)):
                g.mkdir()
                (g / 'verdict.txt').write_text('VERDICT PASS (3 cells)\n')
                (g / 'candidate.json').write_text(
                    json.dumps(
                        {
                            'label': label,
                            'cozy': '0.29.0',
                            'cozy_sha256': cozy_sha,
                            'strassen': 'strassen-v0.29.15',
                            'strassen_sha256': 'b' * 64,
                            'models': [],
                        },
                        sort_keys=True,
                    )
                )

            res = subprocess.run([str(RG / 'verify.sh'), str(g1), str(g2)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            parsed = json.loads(res.stdout)
            self.assertEqual(parsed['cozy_sha256'], cozy_sha)
            self.assertNotIn('label', parsed)

            # Retired --checkouts flag fails loudly.
            chk_res = subprocess.run([str(RG / 'verify.sh'), '--checkouts', str(t), str(g1)], capture_output=True, text=True, check=False)
            self.assertEqual(chk_res.returncode, 2)
            self.assertIn('retired', chk_res.stderr.lower())

            # Mismatched cozy_sha256 across SKU gates must fail loudly.
            bad_cand = json.loads((g2 / 'candidate.json').read_text())
            bad_cand['cozy_sha256'] = 'c' * 64
            (g2 / 'candidate.json').write_text(json.dumps(bad_cand))
            bad_res = subprocess.run([str(RG / 'verify.sh'), str(g1), str(g2)], capture_output=True, text=True, check=False)
            self.assertNotEqual(bad_res.returncode, 0)

    def test_verify_sh_fail_closed_run_checks_and_publish_upload_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            mock_bin = t / 'bin'
            mock_bin.mkdir()
            fixtures = t / 'fixtures'
            fixtures.mkdir()

            # Build a real cozy tarball + sha256.sum for live prerelease verification.
            fake_cozy = b'#!/bin/sh\necho cozy 0.29.0\n'
            cozy_sha = hashlib.sha256(fake_cozy).hexdigest()
            tar_path = fixtures / 'cozy-x86_64-unknown-linux-gnu.tar.gz'
            with tarfile.open(tar_path, 'w:gz') as tf:
                info = tarfile.TarInfo('cozy-x86_64-unknown-linux-gnu/cozy')
                info.size = len(fake_cozy)
                info.mode = 0o755
                tf.addfile(info, io.BytesIO(fake_cozy))
            tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
            sums_text = f'{tar_sha}  cozy-x86_64-unknown-linux-gnu.tar.gz\n'
            (fixtures / 'sha256.sum').write_text(sums_text)
            sums_sha = hashlib.sha256(sums_text.encode()).hexdigest()

            cand = {
                'label': 'cozy0.29.0-rtx4090',
                'cozy': '0.29.0',
                'cozy_sha256': cozy_sha,
                'cozy_sums_sha256': sums_sha,
                'strassen': '',
                'strassen_sha256': '',
                'models': [],
            }
            matrix_json = json.dumps({
                'matrix': [
                    {'sku': 'rtx-4090', 'suite': 'quality', 'key': 'quality'},
                    {'sku': 'rtx-5090', 'suite': 'quality', 'key': 'quality'},
                ]
            })
            (fixtures / 'gate-matrix.json').write_text(matrix_json)

            # Create mock gate artifacts.
            for sku in ('rtx-4090', 'rtx-5090'):
                gdir = fixtures / f'gate-{sku}-quality'
                gdir.mkdir()
                (gdir / 'verdict.txt').write_text('VERDICT PASS (1 cell)\n')
                (gdir / 'baseline-key').write_text(f'{sku}-quality\n')
                (gdir / 'suites').write_text('quality\n')
                (gdir / 'candidate.json').write_text(json.dumps(cand, sort_keys=True))

            # Mock `gh` CLI controlled via MOCK_GH_MODE env var.
            gh_script = mock_bin / 'gh'
            gh_script.write_text(f"""#!/usr/bin/env python3
import json, os, shutil, sys
from pathlib import Path

mode = os.environ["MOCK_GH_MODE"]
fx = Path({str(fixtures)!r})
args = sys.argv[1:]
log = Path({str(t / 'gh.log')!r})
with log.open("a") as f:
    f.write(" ".join(args) + "\\n")

if args[0] == "api":
    endpoint = next(a for a in args[1:] if not a.startswith("-") and "/" in a)
    if endpoint.endswith("/actions/runs/1001"):
        conclusion = "failure" if mode == "failed_run" else "success"
        branch = "proof/unreviewed" if mode == "untrusted_branch" else "rc/0.29.0"
        print(json.dumps({{
            "repository": {{"full_name": "cozy-creator/cozy-creator"}},
            "head_repository": {{"full_name": "cozy-creator/cozy-creator"}},
            "event": "workflow_dispatch",
            "path": ".github/workflows/release-gate.yml",
            "status": "completed",
            "conclusion": conclusion,
            "head_branch": branch,
            "head_sha": "a" * 40,
        }}))
        sys.exit(0)
    if "/compare/" in endpoint:
        status = "diverged" if mode == "bad_ancestry" else "identical"
        if "-q" in args:
            print(status)
        else:
            print(json.dumps({{"status": status}}))
        sys.exit(0)
    if endpoint.endswith("/actions/runs/1001/jobs"):
        print(json.dumps({{"jobs": [
            {{"name": "select", "conclusion": "success"}},
            {{"name": "gate rtx-4090 quality", "conclusion": "success"}},
            {{"name": "gate rtx-5090 quality", "conclusion": "success"}},
        ]}}))
        sys.exit(0)
    sys.exit(1)

if args[0] == "run" and args[1] == "download":
    dest = Path(args[args.index("-D") + 1])
    dest.mkdir(parents=True, exist_ok=True)
    if "-n" in args and args[args.index("-n") + 1] == "gate-matrix":
        shutil.copy2(fx / "gate-matrix.json", dest / "gate-matrix.json")
        sys.exit(0)
    skus = ["rtx-4090"] if mode == "missing_sku" else ["rtx-4090", "rtx-5090"]
    for sku in skus:
        shutil.copytree(fx / f"gate-{{sku}}-quality", dest / f"gate-{{sku}}-quality", dirs_exist_ok=True)
    sys.exit(0)

if args[0] == "release" and args[1] == "view":
    if mode == "publish_upload_fail":
        if "-q" in args:
            print("gate-rtx-4090.json\\nref-rtx-4090.png\\nref-rtx-4090.jpg")
        sys.exit(0)
    tag = args[2]
    if tag.startswith("strassen-"):
        if "-q" in args:
            print("STRASSEN-SHA256SUMS\\nstrassen-runtime-x86_64-unknown-linux-gnu.tar.gz")
        else:
            print(json.dumps({{"assets": [{{"name": "STRASSEN-SHA256SUMS"}}]}}))
        sys.exit(0)
    if "-q" in args:
        print("sha256.sum\\ncozy-x86_64-unknown-linux-gnu.tar.gz")
    else:
        print(json.dumps({{"assets": [{{"name": "sha256.sum"}}]}}))
    sys.exit(0)

if args[0] == "release" and args[1] == "download":
    pat = args[args.index("-p") + 1]
    dest = Path(args[args.index("-D") + 1])
    dest.mkdir(parents=True, exist_ok=True)
    if pat == "sha256.sum" and mode == "tampered_sums":
        (dest / "sha256.sum").write_text("0" * 64 + "  cozy-x86_64-unknown-linux-gnu.tar.gz\\n")
        sys.exit(0)
    shutil.copy2(fx / pat, dest / pat)
    sys.exit(0)

if args[0] == "release" and args[1] == "upload":
    if mode == "publish_upload_fail":
        sys.stderr.write("HTTP 403 read-only token\\n")
        sys.exit(1)
    sys.exit(0)

if args[0] == "release" and args[1] == "delete-asset":
    sys.exit(0)

sys.exit(1)
""")
            gh_script.chmod(0o755)

            base_env = dict(os.environ)
            base_env['PATH'] = f"{mock_bin}:{base_env['PATH']}"

            # 1. Failed workflow run MUST be refused.
            env = {**base_env, 'MOCK_GH_MODE': 'failed_run'}
            res = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, 'failed run must be refused')

            # 2. Untrusted branch (proof/*) MUST be refused.
            env = {**base_env, 'MOCK_GH_MODE': 'untrusted_branch'}
            res = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, 'proof/* branch must be refused')

            # 3. Bad commit ancestry MUST be refused.
            env = {**base_env, 'MOCK_GH_MODE': 'bad_ancestry'}
            res = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, 'diverged commit ancestry must be refused')

            # 4. Missing SKU artifact MUST be refused.
            env = {**base_env, 'MOCK_GH_MODE': 'missing_sku'}
            res = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, 'missing SKU artifact must be refused')
            self.assertIn('expected 2 gate artifacts', res.stderr)

            # 5. Tampered live prerelease sha256.sum MUST be refused.
            env = {**base_env, 'MOCK_GH_MODE': 'tampered_sums'}
            res = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, 'tampered live sha256.sum must be refused')
            self.assertIn('does not match', res.stderr)

            # 6. Fully valid run MUST pass.
            env = {**base_env, 'MOCK_GH_MODE': 'ok'}
            res = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(json.loads(res.stdout)['cozy_sha256'], cozy_sha)

            # 6b. Sidecar-only strassen-v* archive (without retired cozy-runtime binary) verifies against archive sha256 (cl-1393).
            ss_tar = fixtures / 'strassen-runtime-x86_64-unknown-linux-gnu.tar.gz'
            with tarfile.open(ss_tar, 'w:gz') as tf:
                llama_bytes = b'#!/bin/sh\necho cozy-llama 0.29.0\n'
                ti = tarfile.TarInfo('strassen-runtime-x86_64-unknown-linux-gnu/cozy-llama')
                ti.size = len(llama_bytes)
                ti.mode = 0o755
                tf.addfile(ti, io.BytesIO(llama_bytes))
            ss_tar_sha = hashlib.sha256(ss_tar.read_bytes()).hexdigest()
            ss_sums_text = f'{ss_tar_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n'
            (fixtures / 'STRASSEN-SHA256SUMS').write_text(ss_sums_text)
            cand_ss = dict(cand, strassen='strassen-v0.29.15', strassen_sha256=ss_tar_sha)
            for sku in ('rtx-4090', 'rtx-5090'):
                (fixtures / f'gate-{sku}-quality' / 'candidate.json').write_text(json.dumps(cand_ss, sort_keys=True))
            res_ss = subprocess.run([str(RG / 'verify.sh'), '--tag', 'v0.29.0', '1001'], env=env, capture_output=True, text=True)
            self.assertEqual(res_ss.returncode, 0, res_ss.stderr)
            self.assertEqual(json.loads(res_ss.stdout)['strassen_sha256'], ss_tar_sha)
            for sku in ('rtx-4090', 'rtx-5090'):
                (fixtures / f'gate-{sku}-quality' / 'candidate.json').write_text(json.dumps(cand, sort_keys=True))

            # 7. publish.sh with failing upload MUST fail non-zero and NEVER call delete-asset.
            pub_out = t / 'pub-gate'
            (pub_out / 'baseline').mkdir(parents=True)
            (pub_out / 'verdict.txt').write_text('VERDICT PASS (1 cell)\n')
            (pub_out / 'baseline' / 'gate-rtx-4090.json').write_text('{}')
            (pub_out / 'baseline' / 'ref-rtx-4090.png').write_bytes(b'png')
            (t / 'gh.log').unlink(missing_ok=True)
            env = {**base_env, 'MOCK_GH_MODE': 'publish_upload_fail'}
            pub_res = subprocess.run([str(RG / 'publish.sh'), str(pub_out), 'rtx-4090'], env=env, capture_output=True, text=True)
            self.assertNotEqual(pub_res.returncode, 0, 'publish.sh must fail when upload fails')
            gh_calls = (t / 'gh.log').read_text()
            self.assertIn('release upload', gh_calls)
            self.assertNotIn('delete-asset', gh_calls, 'stale assets must never be deleted before upload succeeds')

    def test_verify_sh_strassen_rc_dev_never_falls_back_to_cozy_commit(self) -> None:
        # Directly exercise verify.sh --release `at()` when candidate strassen='strassen-rc-dev':
        # must fail closed (missing immutable strassen ref) rather than silently borrowing cozy_commit.
        verify_src = (RG / 'verify.sh').read_text()
        at_body = verify_src.split('  at() {\n', 1)[1].split('\n  }\n', 1)[0]
        cmd = (
            'at() {\n' + at_body + '\n}\n'
            + 'first=\'{"cozy":"0.29.0","cozy_commit":"9d786bfa","strassen":"strassen-rc-dev"}\'\n'
            + 'res=$(at st "$first")\n'
            + '[ -z "$res" ] || { echo "unexpected fallback: $res" >&2; exit 9; }\n'
            + 'cr=$(at cr "$first")\n'
            + '[ "$cr" = "9d786bfa" ] || { echo "expected cozy_commit, got: $cr" >&2; exit 8; }\n'
            + 'tag=$(at st \'{"strassen":"strassen-v0.29.15"}\')\n'
            + '[ "$tag" = "strassen-v0.29.15" ] || { echo "expected strassen tag, got: $tag" >&2; exit 7; }\n'
        )
        res = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + cmd], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_wheels_sh_bare_semver_artifact_filtering_and_tag_built(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            mock_bin = t / 'bin'
            mock_bin.mkdir()
            work_dir = t / 'work'
            work_dir.mkdir()

            # Build mock release archive (`cozy-x86_64-unknown-linux-gnu.tar.gz`) and mock strassen-publish archive
            # containing symlinks, libllama.so.0, and libstrassen_kernels_sm89.so.
            cozy_tgz = t / 'cozy-x86_64-unknown-linux-gnu.tar.gz'
            with tarfile.open(cozy_tgz, 'w:gz') as tf:
                info = tarfile.TarInfo('cozy-x86_64-unknown-linux-gnu/cozy')
                payload = b'#!/bin/sh\necho cozy 0.29.0\n'
                info.size = len(payload)
                info.mode = 0o755
                tf.addfile(info, io.BytesIO(payload))

            ss_tgz = t / 'strassen-runtime-x86_64-unknown-linux-gnu.tar.gz'
            with tarfile.open(ss_tgz, 'w:gz') as tf:
                for fname, data in (
                    ('strassen-runtime-x86_64-unknown-linux-gnu/cozy-runtime', b'rt'),
                    ('strassen-runtime-x86_64-unknown-linux-gnu/cozy-llama', b'llama'),
                    ('strassen-runtime-x86_64-unknown-linux-gnu/libvarena.so', b'var'),
                    ('strassen-runtime-x86_64-unknown-linux-gnu/libllama.so.0', b'forbidden-llama'),
                    ('strassen-runtime-x86_64-unknown-linux-gnu/libstrassen_kernels_sm89.so', b'forbidden-sidecar'),
                ):
                    ti = tarfile.TarInfo(fname)
                    ti.size = len(data)
                    ti.mode = 0o755
                    tf.addfile(ti, io.BytesIO(data))
                sym = tarfile.TarInfo('strassen-runtime-x86_64-unknown-linux-gnu/cozy-llm')
                sym.type = tarfile.SYMTYPE
                sym.linkname = 'cozy-llama'
                tf.addfile(sym)

            cozy_sha = hashlib.sha256(cozy_tgz.read_bytes()).hexdigest()
            cozy_sha_file = t / 'cozy-x86_64-unknown-linux-gnu.tar.gz.sha256'
            cozy_sha_file.write_text(f'{cozy_sha}  cozy-x86_64-unknown-linux-gnu.tar.gz\n')

            mock_gh = mock_bin / 'gh'
            mock_gh.write_text(
                f"""#!/bin/bash
set -eu
if [ "$1" = release ] && [ "$2" = download ]; then
  tag=$3; shift 3; dir=. pat=""
  while [ $# -gt 0 ]; do
    case $1 in
      -D) dir=$2; shift 2 ;;
      -p) pat=$2; shift 2 ;;
      *) shift ;;
    esac
  done
  if [ "$tag" = v0.29.0 ]; then
    if [[ $pat == *.sha256 ]]; then
      cp "{cozy_sha_file}" "$dir/cozy-x86_64-unknown-linux-gnu.tar.gz.sha256"
    else
      cp "{cozy_tgz}" "$dir/cozy-x86_64-unknown-linux-gnu.tar.gz"
    fi
    exit 0
  fi
  exit 1
elif [ "$1" = run ] && [ "$2" = download ]; then
  dir=.
  while [ $# -gt 0 ]; do
    case $1 in -D) dir=$2; shift 2 ;; *) shift ;; esac
  done
  cp "{ss_tgz}" "$dir/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"
  exit 0
fi
exit 1
"""
            )
            mock_gh.chmod(mock_gh.stat().st_mode | stat.S_IEXEC)
            env = dict(os.environ, PATH=f'{mock_bin}:{os.environ["PATH"]}', GITHUB_ACTIONS='true')

            # 1. Bare semver `0.29.0` resolves via `gh release download v0.29.0`, NOT `gh run download 0.29.0`.
            semi = subprocess.run(
                [str(RG / 'wheels.sh'), '0.29.0', 'artifact:999/strassen-runtime'],
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(semi.returncode, 0, semi.stderr)
            out_lines = semi.stdout.splitlines()
            self.assertEqual(out_lines[0], '--engine')
            self.assertTrue(Path(out_lines[1]).is_file())
            self.assertEqual(out_lines[2], '--strassen')
            packed = Path(out_lines[3])
            self.assertTrue(packed.is_file())
            with gzip.open(packed, 'rb') as gz, tarfile.open(fileobj=gz, mode='r:') as tf:
                members = tf.getmembers()
                names = {m.name for m in members}
                # Standalone cozy-runtime is retired (cl-1359 / cl-1393) and must be excluded from --strassen bundles.
                self.assertEqual(names, {'cozy-llama', 'cozy-llm', 'libvarena.so'})
                self.assertTrue(all(m.isreg() and not m.issym() for m in members))

            # 2. Invalid cozy candidate fails loudly (exit 2).
            bad = subprocess.run([str(RG / 'wheels.sh'), 'bogus-ref', ''], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)

            # 3. machines.sh `tag_built` fails loudly when GitHub release is missing.
            tb = subprocess.run(
                ['bash', '-c', f'source "{RG / "machines.sh"}" && tag_built strassen strassen-v99.0.0'],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(tb.returncode, 0)

    def test_varena_ab_tag_no_unbound_arg_collapse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out_dir = t / 'out'
            out_dir.mkdir()
            b_eng = t / 'cozy-base'
            c_eng = t / 'cozy-cand'
            for label, p in (('0.29.0', b_eng), ('0.29.1', c_eng)):
                p.write_text(f'#!/bin/sh\necho cozy {label}\n')
                p.chmod(p.stat().st_mode | stat.S_IEXEC)

            # Source varena-ab.sh under `set -uo pipefail` with tag strassen (empty AB_BASE_ES/AB_CAND_ES)
            # and verify REAL ab_arm -> ab_on executes all 5 args cleanly without $5 unbound collapse.
            state_file = t / 'machine-state.json'
            state_file.write_text(
                json.dumps(
                    {
                        'status': {
                            'version': '0.0.0',
                            'executor_backend': 'strassen',
                            'executor_sha256': '',
                            'started_at_ms': 1,
                            'gpus': [{'memory_limit_bytes': 0}],
                        }
                    }
                )
            )
            harness = t / 'test_varena.sh'
            harness.write_text(
                f"""#!/bin/bash
set -uo pipefail
HERE="{RG}"
OUT="{out_dir}"
CLI=mock-cli
M=mock-pod
R=100
expect() {{ echo "EXPECT:$*"; }}
log() {{ echo "LOG:$*"; }}
pkg() {{ echo "$1/$2"; }}
cell() {{ echo "CELL:$1:$2"; }}
pod_derived() {{ echo "derived 0 memo 0 peaks 0 kernels 0 jit 0 cached_gib 0"; }}
pod_derived_zero() {{ return 0; }}
sleep() {{ :; }}
AB_BASE_ENGINE="{b_eng}"
AB_ENGINE="{c_eng}"
AB_BASE_STRASSEN=strassen-v0.29.14
AB_STRASSEN=strassen-v0.29.15
AB_SKIP=" ab-h3-off ab-qwen4mp-off ab-sdxl-off ab-klein-off ab-ideogram-off ab-h3-8 ab-qwen4mp-8 ab-sdxl-8 ab-klein-8 ab-h3-6 ab-qwen4mp-6 ab-sdxl-6 ab-klein-6 "
mock-cli() {{
  local eng="" lim="0"
  [ "${{1:-}}" = "--json" ] && shift
  if [ "${{1:-}}" = machine ] && [ "${{2:-}}" = update ]; then
    shift 3
    while [ $# -gt 0 ]; do
      case $1 in
        --engine) eng=$2; shift 2 ;;
        --gpu-memory-limit)
          if [ "$2" = off ]; then lim=0; else lim=$(( ${{2%GiB}} << 30 )); fi
          shift 2 ;;
        *) shift ;;
      esac
    done
    local ver="0.29.0"
    [ "$eng" = "{c_eng}" ] && ver="0.29.1"
    python3 - "{state_file}" "$ver" "$lim" <<'PY'
import json, sys
path, ver, lim = sys.argv[1], sys.argv[2], int(sys.argv[3])
cur = json.loads(open(path).read())
cur['status']['version'] = ver
cur['status']['started_at_ms'] = int(cur['status']['started_at_ms']) + 1
cur['status']['gpus'][0]['memory_limit_bytes'] = lim
open(path, 'w').write(json.dumps(cur))
PY
    echo '{{"ok":true}}'
    return 0
  fi
  if [ "${{1:-}}" = machine ] && [ "${{2:-}}" = show ]; then
    cat "{state_file}"
    return 0
  fi
  return 0
}}
. "{RG / 'varena-ab.sh'}"
ab_arm base 6 sdxl ab-sdxl-6 -released
"""
            )
            res = subprocess.run(['bash', str(harness)], capture_output=True, text=True, check=False, cwd=str(out_dir))
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn('CELL:ab-sdxl-6-0-released:sdxl/generate', res.stdout)
            self.assertIn('CELL:ab-peers-sdxl-0:sdxl/generate', res.stdout)
            self.assertNotIn('unbound variable', res.stderr)
            self.assertNotIn('EXPECT:varena-ab FAIL', res.stdout)
            self.assertNotIn('did not go on', res.stdout)

    def test_retired_python_flags_and_wheels_fail_loudly(self) -> None:
        for flag in ('--runtime', '--runtime-wheel', '--tensorfs', '--tensorfs-wheel', '--packages'):
            res = subprocess.run(
                [str(RG / 'gate.sh'), 'rtx-4090', '--suite', 'quality', flag, 'legacy.whl'],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2, f'{flag}: {res.stderr}')
            self.assertIn('retired', res.stderr.lower())

        for arg_pair in (('cozy_runtime-0.50.0.whl', ''), ('released', 'tensorfs-0.28.0.whl')):
            res = subprocess.run([str(RG / 'wheels.sh'), *arg_pair], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 2)
            self.assertIn('retired', res.stderr.lower())

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_bin = t / 'cozy'
            fake_bin.write_text('#!/bin/sh\necho cozy 0.29.0\n')
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

            fake_strassen_dir = t / 'strassen'
            fake_strassen_dir.mkdir()
            (fake_strassen_dir / 'cozy-llama').write_text('#!/bin/sh\nexit 0\n')

            res = subprocess.run([str(RG / 'wheels.sh'), str(fake_bin), 'strassen-v0.29.15'], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.splitlines(), ['--engine', str(fake_bin), '--strassen', 'strassen-v0.29.15'])

            # gate.sh --preflight succeeds offline at $0 on local Rust cozy + Strassen artifact dir without invoking cargo.
            clean_env = {k: v for k, v in os.environ.items() if k not in ('CI', 'GITHUB_ACTIONS')}
            gate_out = t / 'preflight-gate'
            pre = subprocess.run(
                [str(RG / 'gate.sh'), 'rtx-4090', '--suite', 'quality', '--out', str(gate_out), '--preflight', '--engine', str(fake_bin), '--strassen', str(fake_strassen_dir)],
                capture_output=True,
                text=True,
                env=clean_env,
                check=False,
            )
            self.assertEqual(pre.returncode, 0, pre.stdout + pre.stderr)
            self.assertIn('VERDICT PASS', pre.stdout)
            self.assertTrue((gate_out / 'candidate' / 'strassen-bundle.tar.gz').is_file())

        def_res = subprocess.run([str(RG / 'defaults.sh'), '--packages'], capture_output=True, text=True, check=False)
        self.assertEqual(def_res.returncode, 2)
        self.assertIn('retired', def_res.stderr.lower())

        pro_res = subprocess.run([str(RG / 'promote.sh'), '--phases', 'pypi', '123'], capture_output=True, text=True, check=False)
        self.assertEqual(pro_res.returncode, 2)
        self.assertIn('retired', pro_res.stderr.lower())

    def test_workflows_and_errexit_lint_valid(self) -> None:
        lint = subprocess.run([str(RG / 'errexit-lint.sh')], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(lint.returncode, 0, lint.stdout + lint.stderr)

        rg_wf = cast(dict[object, object], yaml.safe_load((ROOT / '.github' / 'workflows' / 'release-gate.yml').read_text()))
        on_section = cast(dict[str, object], rg_wf[True] if True in rg_wf else rg_wf['on'])
        inputs = cast(dict[str, object], cast(dict[str, object], on_section['workflow_dispatch'])['inputs'])
        self.assertIn('cozy', inputs)
        self.assertIn('strassen', inputs)
        for legacy_key in ('runtime_wheel', 'tensorfs_wheel', 'packages_ref'):
            self.assertNotIn(legacy_key, inputs)

        nightly_txt = (ROOT / '.github' / 'workflows' / 'rc-nightly.yaml').read_text()
        self.assertNotIn('cozy-creator/cozy-runtime', nightly_txt)
        self.assertNotIn('cozy-creator/packages', nightly_txt)
        self.assertNotIn('strassen=strassen-rc-dev', nightly_txt)
        self.assertNotIn('cli imports cpu', nightly_txt)
        nightly_wf = cast(dict[object, object], yaml.safe_load(nightly_txt))
        self.assertIn('jobs', nightly_wf)
        nightly_on = cast(dict[str, object], nightly_wf[True] if True in nightly_wf else nightly_wf['on'])
        nightly_inputs = cast(dict[str, dict[str, object]], cast(dict[str, object], nightly_on['workflow_dispatch'])['inputs'])
        self.assertEqual(nightly_inputs['gpu_suites']['default'], 'quality')

        # cl-1393: escaped.tsv no longer requires retired Python Transformers graphs-dynamic-cache.
        self.assertNotIn('graphs-dynamic-cache', (RG / 'escaped.tsv').read_text())

        # cl-1393: ensure_local_dev idempotently puts top-level `dev = true` at the top of config.toml without duplicates.
        with tempfile.TemporaryDirectory() as dev_tmp:
            dev_home = Path(dev_tmp) / 'cozy-home'
            dev_home.mkdir()
            cfg = dev_home / 'config.toml'
            cfg.write_text('dev = false\n[calcifer]\nport = 8181\n')
            dev_env = dict(os.environ, COZY_HOME=str(dev_home))
            for _ in range(2):
                dev_res = subprocess.run(
                    ['bash', '-c', f'source "{RG / "machines.sh"}" && ensure_local_dev'],
                    env=dev_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(dev_res.returncode, 0, dev_res.stderr)
            lines = cfg.read_text().splitlines()
            self.assertEqual(lines[0], 'dev = true')
            self.assertEqual(sum(1 for ln in lines if ln.strip().startswith('dev')), 1)
            self.assertIn('[calcifer]', lines)

        promote_txt = (ROOT / '.github' / 'workflows' / 'cozy-promote.yaml').read_text()
        self.assertIn('release-gate/verify.sh --release --tag "$TAG"', promote_txt)
        self.assertNotIn('https://*)', promote_txt)
        self.assertIn('environment: promote', promote_txt)
        self.assertIn('.cozy_sha256', promote_txt)

        # xs-249: promote.sh refuses --record <URL> and bare URLs loudly.
        rec_res = subprocess.run(
            [str(RG / 'promote.sh'), '--record', 'https://example.com', '/tmp/nonexistent'],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(rec_res.returncode, 2)
        self.assertIn('retired', rec_res.stderr.lower())

        url_res = subprocess.run(
            [str(RG / 'promote.sh'), 'https://example.com'],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(url_res.returncode, 2)

        # xs-248: expanded pinned-actions guard passes across all workflows and composite actions.
        pin_res = subprocess.run(
            [str(ROOT / 'scripts' / 'ci' / 'pinned-actions.sh')],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(pin_res.returncode, 0, pin_res.stdout + pin_res.stderr)

        # Ensure zero removed built-in targets or legacy unbound variables remain in active suite scripts/TSVs.
        active_files = list((RG / 'suites').glob('*/cells.sh')) + [
            RG / 'suites' / 'bench' / 'cells.tsv',
            RG / 'suites' / 'varena' / 'differential' / 'cell.sh',
            RG / 'escaped.tsv',
            RG / 'escaped-paths.tsv',
        ]
        for path in active_files:
            content = path.read_text()
            self.assertNotIn('qwen-image/', content, str(path))
            self.assertNotIn('ideogram-4/', content, str(path))
            self.assertNotIn('seedvr2/', content, str(path))


if __name__ == '__main__':
    unittest.main()
