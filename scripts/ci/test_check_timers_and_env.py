#!/usr/bin/env python3
"""Unit tests for the xs-254 timer and env CI guard (`scripts/ci/check-timers-and-env.py`)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

SCRIPT_PATH = Path(__file__).resolve().parent / "check-timers-and-env.py"


def _load_guard() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_timers_and_env", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_timers_and_env"] = mod
    spec.loader.exec_module(mod)
    return mod


GUARD = _load_guard()


def _write_repo(
    root: Path,
    files: dict[str, str],
    env_txt: str = "# empty\n",
    timers_txt: str = "# empty\n",
) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (root / "env.txt").write_text(env_txt, encoding="utf-8")
    (root / "timers.txt").write_text(timers_txt, encoding="utf-8")


class CheckTimersAndEnvTests(unittest.TestCase):
    def test_unregistered_env_var_fails_closed_then_passes_when_listed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        "pub fn read_cfg() -> Option<String> {\n"
                        '    std::env::var("FOO").ok()\n'
                        "}\n"
                    )
                },
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertTrue(any("UNLISTED env site" in e and "FOO" in e for e in errors), errors)

            (root / "env.txt").write_text(
                "crates/demo/src/lib.rs | read_cfg | env::var | FOO | config | demo config var\n",
                encoding="utf-8",
            )
            errors_after, env_count, timer_count = GUARD.check_repo(root)
            self.assertEqual(errors_after, [])
            self.assertEqual(env_count, 1)
            self.assertEqual(timer_count, 0)

    def test_aliased_use_env_var_and_option_env_are_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        "use std::env::var as sneak_var;\n"
                        "pub fn probe() -> Option<String> {\n"
                        '    let _ = option_env!("BUILD_FLAG");\n'
                        '    sneak_var("SNEAKY").ok()\n'
                        "}\n"
                    )
                },
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertTrue(any("option_env!" in e and "BUILD_FLAG" in e for e in errors), errors)
            self.assertTrue(any("env::var" in e and "SNEAKY" in e for e in errors), errors)

    def test_set_var_outside_tests_is_always_forbidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        "pub fn mutate() {\n"
                        '    unsafe { std::env::set_var("FOO", "1"); }\n'
                        "}\n"
                    )
                },
                env_txt="crates/demo/src/lib.rs | mutate | env::set_var | FOO | config | illegal\n",
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertTrue(any("FORBIDDEN env::set_var" in e for e in errors), errors)
            self.assertTrue(any("cannot be allowlisted" in e for e in errors), errors)

    def test_unregistered_timers_and_deadlines_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        "use std::time::{Duration, Instant};\n"
                        "pub async fn fetch(rx: std::sync::mpsc::Receiver<()>) {\n"
                        "    let _ = tokio::time::timeout(Duration::from_secs(30), async {}).await;\n"
                        "    let _ = rx.recv_timeout(Duration::from_millis(250));\n"
                        "    let start = Instant::now();\n"
                        "    if start.elapsed() >= Duration::from_secs(5) {}\n"
                        "    let _deadline = Instant::now() + Duration::from_secs(10);\n"
                        "}\n"
                    )
                },
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertEqual(len(errors), 4, errors)
            self.assertTrue(any("tokio::timeout | 30s" in e for e in errors), errors)
            self.assertTrue(any("recv_timeout | 250ms" in e for e in errors), errors)
            self.assertTrue(any("elapsed_cmp | 5s" in e for e in errors), errors)
            self.assertTrue(any("instant_deadline | 10s" in e for e in errors), errors)

            (root / "timers.txt").write_text(
                "\n".join(
                    [
                        "crates/demo/src/lib.rs | fetch | tokio::timeout | 30s | a | single-call silence",
                        "crates/demo/src/lib.rs | fetch | recv_timeout | 250ms | n | poll cadence slice",
                        "crates/demo/src/lib.rs | fetch | elapsed_cmp | 5s | e | post-evidence grace",
                        "crates/demo/src/lib.rs | fetch | instant_deadline | 10s | b | caller timeout",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            errors_after, _, timer_count = GUARD.check_repo(root)
            self.assertEqual(errors_after, [])
            self.assertEqual(timer_count, 4)

    def test_cfg_test_blocks_test_files_comments_and_strings_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        '// std::env::var("COMMENTED") and tokio::time::timeout(Duration::from_secs(1), f)\n'
                        '/* nested /* std::env::set_var("NESTED", "1") */ std::env::var("BLOCK") */\n'
                        'pub const DOC: &str = "std::env::var(\\"STR\\") tokio::time::timeout(...)";\n'
                        'pub const RAW: &str = r#"std::env::set_var("RAW", "1")"#;\n'
                        "#[cfg(test)]\n"
                        "mod tests {\n"
                        "    #[test]\n"
                        "    fn t() {\n"
                        '        unsafe { std::env::set_var("TEST_VAR", "1"); }\n'
                        '        let _ = std::env::var("TEST_VAR");\n'
                        "        let _ = tokio::time::timeout(std::time::Duration::from_secs(1), async {});\n"
                        "    }\n"
                        "}\n"
                    ),
                    "crates/demo/tests/integration.rs": (
                        'fn t() { let _ = std::env::var("ITEST"); }\n'
                    ),
                    "crates/demo/src/foo_tests.rs": (
                        'fn t() { let _ = std::env::var("MODTEST"); }\n'
                    ),
                },
            )
            errors, env_count, timer_count = GUARD.check_repo(root)
            self.assertEqual(errors, [])
            self.assertEqual(env_count, 0)
            self.assertEqual(timer_count, 0)

    def test_moving_lines_within_file_causes_zero_churn_and_stale_entries_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        "\n\n\n// moved far down in file\n"
                        "pub fn helper(_buf: [u8; 32]) -> Option<String> {\n"
                        '    std::env::var("PATH").ok()\n'
                        "}\n"
                    )
                },
                env_txt=(
                    "crates/demo/src/lib.rs | helper | env::var | PATH | standard | OS PATH lookup\n"
                    "crates/demo/src/lib.rs | deleted_fn | env::var | OLD | config | removed\n"
                ),
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("STALE entry", errors[0])
            self.assertIn("deleted_fn", errors[0])

    def test_needs_review_placeholder_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/lib.rs": (
                        "pub fn f() -> Option<String> {\n"
                        '    std::env::var("PATH").ok()\n'
                        "}\n"
                    )
                },
                env_txt="crates/demo/src/lib.rs | f | env::var | PATH | standard | NEEDS_REVIEW\n",
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertTrue(any("NEEDS_REVIEW" in e for e in errors), errors)

    def test_write_preserves_reasons_across_file_moves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_repo(
                root,
                {
                    "crates/demo/src/moved.rs": (
                        "pub fn unique_reader() -> Option<String> {\n"
                        '    std::env::var("PATH").ok()\n'
                        "}\n"
                    )
                },
                env_txt="crates/demo/src/old.rs | unique_reader | env::var | PATH | standard | preserved across move\n",
            )
            GUARD.write_allowlists(root)
            content = (root / "env.txt").read_text(encoding="utf-8")
            self.assertIn(
                "crates/demo/src/moved.rs | unique_reader | env::var | PATH | standard | preserved across move",
                content,
            )
            errors, _, _ = GUARD.check_repo(root)
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
