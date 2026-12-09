#!/usr/bin/env python3
"""spin_chirality CLI 与 P21 自包含性回归测试。

运行：
    python tests/test_spin_chirality_cli.py
"""
from __future__ import annotations

import builtins
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_SUITE = Path(__file__).resolve().parents[1] / "hybrid_moa_vl_operator_suite"
sys.path.insert(0, str(_SUITE))

from spin_chirality import __main__ as cli  # noqa: E402
from spin_chirality import ks_lanczos, ks_omega, operator  # noqa: E402


class SpinChiralityCliTests(unittest.TestCase):
    def _run_main(self, report: dict, *argv: str) -> tuple[int, str]:
        stdout = io.StringIO()
        with patch.object(cli, "run_physics_audit", return_value=report):
            with contextlib.redirect_stdout(stdout):
                code = cli.main(list(argv))
        return code, stdout.getvalue()

    def test_package_has_no_unexpected_hard_dependency(self) -> None:
        hard, _soft, bad, _n_files = operator._scan_package_sources()
        unexpected = sorted(hard - operator._HARD_IMPORT_ALLOWED)
        self.assertEqual(unexpected, [], f"P21 硬依赖白名单外导入: {unexpected}")
        self.assertEqual(bad, [], f"P21 发现外部 I/O: {bad}")

    def test_require_full_lists_skipped_items_and_fails(self) -> None:
        report = {
            "P1 模拟通过": {"worst": 1.0e-8, "skipped": False},
            "P2 模拟跳过": {"worst": 0.0, "skipped": True},
        }
        code, output = self._run_main(report, "--require-full")
        self.assertEqual(code, 1)
        self.assertIn("1 项被跳过", output)
        self.assertIn("P2 模拟跳过", output)

    def test_no_skip_is_alias_for_require_full(self) -> None:
        report = {
            "P1 模拟通过": {"worst": 1.0e-8, "skipped": False},
            "P2 模拟跳过": {"worst": 0.0, "skipped": True},
        }
        code, output = self._run_main(report, "--no-skip")
        self.assertEqual(code, 1)
        self.assertIn("1 项被跳过", output)
        self.assertIn("P2 模拟跳过", output)

    def test_default_allows_skipped_items(self) -> None:
        report = {
            "P1 模拟通过": {"worst": 1.0e-8, "skipped": False},
            "P2 模拟跳过": {"worst": 0.0, "skipped": True},
        }
        code, output = self._run_main(report)
        self.assertEqual(code, 0)
        self.assertIn("跳过 1 项", output)

    def test_require_full_without_skips_uses_residual_threshold(self) -> None:
        passing = {"P1 模拟通过": {"worst": 9.58e-7, "skipped": False}}
        failing = {"P1 模拟失败": {"worst": 1.0e-5, "skipped": False}}
        self.assertEqual(self._run_main(passing, "--require-full")[0], 0)
        self.assertEqual(self._run_main(failing, "--require-full")[0], 1)

    def test_unknown_argument_fails(self) -> None:
        report = {"P1 模拟通过": {"worst": 0.0, "skipped": False}}
        code, _output = self._run_main(report, "--unknown")
        self.assertEqual(code, 2)


class KsOmegaSelfCheckTests(unittest.TestCase):
    _P35_METRIC = "ω(0) vs P35 的 gap 之差（N=8, x=1）_magnitude"

    def test_p35_gap_runtime_error_fails_self_check(self) -> None:
        with patch.object(
            ks_lanczos, "gap_lanczos", side_effect=RuntimeError("P35 gap failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "P35 gap failed"):
                ks_omega.check_omega()

    def test_missing_optional_p35_module_is_skipped(self) -> None:
        real_import = builtins.__import__

        def import_without_p35(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 1 and "ks_lanczos" in (fromlist or ()):
                raise ModuleNotFoundError(
                    "No module named 'spin_chirality.ks_lanczos'",
                    name="spin_chirality.ks_lanczos",
                )
            return real_import(name, globals, locals, fromlist, level)

        with patch.object(builtins, "__import__", side_effect=import_without_p35):
            report = ks_omega.check_omega()
        self.assertNotIn(self._P35_METRIC, report)
        self.assertEqual(report.get("skipped_no_ks_lanczos"), 0.0)

    def test_p35_internal_dependency_error_fails_self_check(self) -> None:
        real_import = builtins.__import__

        def import_with_broken_p35(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 1 and "ks_lanczos" in (fromlist or ()):
                raise ModuleNotFoundError(
                    "No module named 'p35_required_dependency'",
                    name="p35_required_dependency",
                )
            return real_import(name, globals, locals, fromlist, level)

        with patch.object(builtins, "__import__", side_effect=import_with_broken_p35):
            with self.assertRaisesRegex(ModuleNotFoundError, "p35_required_dependency"):
                ks_omega.check_omega()

    def test_normal_self_check_keeps_p35_metric_and_p42_criteria(self) -> None:
        report = ks_omega.check_omega()
        self.assertIn(self._P35_METRIC, report)
        residuals = [
            value for key, value in report.items() if not key.endswith("_magnitude")
        ]
        self.assertLess(max(residuals), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
