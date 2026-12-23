#!/usr/bin/env python3
"""spin_chirality CLI 与 P21 自包含性回归测试。

运行：
    python tests/test_spin_chirality_cli.py
"""
from __future__ import annotations

import builtins
import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin_operator  # noqa: E402
from tests.physics_checks.spin_chirality import __main__ as cli  # noqa: E402
from tests.physics_checks.spin_chirality import ks_lanczos, ks_omega, lattice4d  # noqa: E402
from tests.physics_checks.spin_chirality import physics_audit as operator  # noqa: E402


@unittest.skipUnless(lattice4d.HAS_SCIPY, "需要 SciPy")
class LatticeIndexTests(unittest.TestCase):
    def test_small_schur_index_matches_full_spectrum(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                n = 2
                links = lattice4d.flsg_links(n, 2.5, sign)
                h = lattice4d.gamma5_matrix(n) @ lattice4d.build_kernel(n, links)
                exact = np.count_nonzero(np.linalg.eigvalsh(h.toarray()) < 0) - 4 * n**4
                result = lattice4d.index_by_schur(n, thr=0.0, sign=sign)
                self.assertTrue(result["bracket_ok"])
                self.assertEqual(result["index"], exact)

    def test_large_core_is_checked_before_dense_allocation(self):
        # 8⁴ 个站点的完整复数矩阵单份需 16 GiB。拦截转换，避免回归测试耗尽内存。
        with patch.object(lattice4d.sp.csr_matrix, "toarray", side_effect=AssertionError("超大矩阵")):
            with self.assertRaisesRegex(ValueError, "核心"):
                lattice4d.index_by_schur(8, thr=0.0)


class SpinChiralityCliTests(unittest.TestCase):
    @staticmethod
    def _full_report():
        return {f"P{i} 模拟": {"detail": {"err": 0.}, "worst": 0., "skipped": False}
                for i in range(1, 46)}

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
        report = self._full_report()
        for err, code in ((9.58e-7, 0), (1e-5, 1), (-1e-5, 1)):
            report["P1 模拟"].update(worst=abs(err), detail={"err": err})
            self.assertEqual(self._run_main(report, "--require-full")[0], code)

    def test_strict_requires_each_expected_id_exactly_once(self):
        complete = self._full_report()
        missing = dict(complete)
        row = missing.pop("P42 模拟")
        for flag in ("--require-full", "--no-skip"):
            self.assertEqual(self._run_main(dict(reversed(list(complete.items()))), flag)[0], 0)
            for invalid in ({}, missing, {**missing, "P43 重复": row}, {**missing, "P46": row},
                            {**complete, "P42 重复": row}, {**complete, "unknown": row}):
                with self.subTest(flag=flag, count=len(invalid)):
                    self.assertEqual(self._run_main(invalid, flag)[0], 1)

    def test_strict_checks_registry_even_when_report_keys_hide_duplicates(self):
        registry = operator._AUDIT_CHECKS
        for rows in (registry[:-1], (*registry, registry[0]), (*registry[:-1], registry[0])):
            with patch.object(operator, "_AUDIT_CHECKS", rows):
                self.assertEqual(self._run_main(self._full_report(), "--require-full")[0], 1)

    def test_strict_rechecks_details_independently_of_worst(self):
        report = self._full_report()
        for detail in ({}, {"info_magnitude": 22.}, {"skipped_no_ks_lanczos": 0.},
                       {"err": 0., "skipped_no_ks_lanczos": 0.}, {"err": -1e-5},
                       {"good": 0., "bad": float("nan")}, {"err": float("inf")}):
            with self.subTest(detail=detail):
                report["P42 模拟"]["detail"] = detail
                self.assertEqual(self._run_main(report, "--require-full")[0], 1)
        report["P42 模拟"] = {"worst": 0., "skipped": False}
        self.assertEqual(self._run_main(report, "--require-full")[0], 1)
        report["P42 模拟"].update(detail={"err": 0.}, exception="boom")
        self.assertEqual(self._run_main(report, "--require-full")[0], 1)

    def test_unknown_argument_fails(self) -> None:
        report = {"P1 模拟通过": {"worst": 0.0, "skipped": False}}
        code, _output = self._run_main(report, "--unknown")
        self.assertEqual(code, 2)

    def test_strict_rejects_malformed_summary(self):
        for value in (None, "0", False):
            report = self._full_report()
            report["P42 模拟"]["worst"] = value
            with self.subTest(value=value):
                self.assertEqual(self._run_main(report, "--require-full")[0], 1)

    def test_nonfinite_report_fails_in_any_order(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            for order in ((0., value), (value, 0.)):
                report = {f"P{i}": {"worst": v} for i, v in enumerate(order)}
                for args in ((), ("--require-full",)):
                    self.assertEqual(self._run_main(report, *args)[0], 1)


class AuditDecisionTests(unittest.TestCase):
    def test_no_evidence_cannot_pass_as_zero_error(self):
        for result in ({}, {"display_magnitude": 1.}, {"err": False}, {"err": "0"}):
            with self.subTest(result=result):
                self.assertEqual(self.run_p42(result)[0], 1)
        self.assertEqual(self.run_p42({"skipped_no_ks_lanczos": 0.})[0], 0)

    def run_p42(self, result, *args):
        output = io.StringIO()
        with patch.object(operator, "_AUDIT_CHECKS", [("P42", "_check_ks_omega")]), \
                patch.object(ks_omega, "check_omega", return_value=result), \
                contextlib.redirect_stdout(output):
            code = cli.main(list(args))
        return code, output.getvalue()

    def test_bad_residual_survives_partial_skip(self):
        for value in (1e-5, 1e-3, float("nan"), float("-inf")):
            for args in ((), ("--require-full",)):
                result = {"good": 0., "bad": value, "skipped_no_ks_lanczos": 0.}
                code, text = self.run_p42(result, *args)
                self.assertEqual(code, 1)
                self.assertIn("bad", text)
                self.assertIn("P42", text)

    def test_nan_cannot_hide_behind_smaller_residual(self):
        for pair in ((0., float("nan")), (float("nan"), 0.)):
            self.assertEqual(self.run_p42(dict(zip(("a", "b"), pair)))[0], 1)

    def test_only_allowed_subchecks_can_skip(self):
        result = {"err": 1e-8, "skipped_no_ks_lanczos": 0., "info_magnitude": 8.}
        self.assertEqual(self.run_p42(result)[0], 0)
        self.assertEqual(self.run_p42(result, "--require-full")[0], 1)
        self.assertEqual(self.run_p42({"skipped_unknown": 0.})[0], 1)

    def test_internal_import_errors_fail_default_cli(self):
        for error in (ImportError("broken"), ModuleNotFoundError("broken", name="p35_required_dependency")):
            stdout = io.StringIO()
            with patch.object(operator, "_AUDIT_CHECKS", [("P42", "_check_ks_omega")]), \
                    patch.object(ks_omega, "check_omega", side_effect=error), \
                    contextlib.redirect_stdout(stdout):
                self.assertEqual(cli.main([]), 1)
            self.assertIn("broken", stdout.getvalue())

    @unittest.skipUnless(spin_operator.HAS_TORCH, "需要 PyTorch")
    def test_torch_only_keeps_analytic_sequence_checks(self):
        # 重新加载算子本体以复验定义阶段的依赖条件，不能只改运行时布尔值。
        spec = importlib.util.spec_from_file_location("spin_chirality._torch_only", spin_operator.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"triton": None, spec.name: module}):
            spec.loader.exec_module(module)
        self.assertTrue(module.HAS_TORCH)
        self.assertFalse(module.HAS_TRITON)
        expected = {"P12", "P13", "P14", "P44", "P45"}
        subset = tuple(
            (name, fn) for name, fn in operator._AUDIT_CHECKS if name.split()[0] in expected
        )
        with patch.object(operator, "operator", module), \
                patch.object(operator, "_AUDIT_CHECKS", subset):
            report = operator.run_physics_audit(verbose=False)
        self.assertEqual({name.split()[0] for name in report}, expected)
        for name, entry in report.items():
            with self.subTest(check=name):
                self.assertNotIn("exception", entry)
                self.assertLess(entry["worst"], 1e-5)
                check = name.split()[0]
                self.assertEqual(entry["skipped"], check in {"P12", "P14", "P44"})
                if entry["skipped"]:
                    self.assertIn("skipped_no_triton", entry["detail"])
                if check == "P44":
                    # 仅缺少显卡部分，不能丢掉主机上已完成的时变伴随梯度对照。
                    self.assertIn("tv_grad_analytic_vs_ref", entry["detail"])
                if check in {"P13", "P45"}:
                    self.assertTrue(entry["detail"])

    def test_missing_torch_gradcheck_is_explicit(self):
        with patch.object(spin_operator, "HAS_TORCH", False), \
                patch.object(operator, "_AUDIT_CHECKS", [("P8", "_check_gradcheck")]):
            entry = operator.run_physics_audit(False)["P8"]
        self.assertTrue(entry["skipped"])
        self.assertEqual(entry["worst"], 0.)


class OmegaCoverageTests(unittest.TestCase):
    """用小矩阵替代昂贵的对角化，保留真实的 P42 比较、归约和拟合。"""

    def run_with_fault(self, fault="", x_bad=.2):
        def grid(n):
            return 2 * np.pi * np.arange(n // 4 + 1) / n

        def dense(n, _x):
            size = n // 2
            labels = np.array([(i, size) for i in range(size)])
            return grid(n), np.ones(n // 4 + 1), np.eye(size), [], {}, np.eye(size), labels

        def spectrum(n, x):
            k = grid(n)
            w = np.array(ks_omega.OMEGA_SCAN[x]) if n == 16 else np.ones_like(k)
            if n == 16 and x == x_bad:
                if fault == "short":
                    k, w = k[:-1], w[:-1]
                if fault == "order":
                    k = k[::-1]
                if fault == "nan":
                    w[-1] = np.nan
                if fault == "outlier":
                    w[-1] += 1.
            if n == 8 and fault == "dense_short":
                w = w[:-1]
            if n == 12 and fault == "dense_nan":
                w[1] = np.nan
            return k, w, n // 2

        def gap(n, x):
            v = ks_omega.GAP_2D[x][ks_omega.GAP_2D_NS.index(n)]
            if fault == "gap_nan" and (n, x) == (12, .2):
                return np.nan
            if fault == "gap_outlier" and (n, x) == (18, .25):
                return v + 1.
            return v

        weights = np.array([0., 1., .1])
        with patch.object(ks_omega, "_dense_reference", dense), \
                patch.object(ks_omega, "dispersion", spectrum), \
                patch.object(ks_omega, "gap_2d", gap), \
                patch.object(ks_omega, "_field_weights", return_value=(None, weights, 0.)), \
                patch.object(ks_lanczos, "gap_lanczos", return_value={"gap": 1.}):
            report = ks_omega.check_omega()
        return max(abs(v) for k, v in report.items() if not k.endswith("_magnitude"))

    def test_omega_grid_matches_folded_momenta(self):
        np.testing.assert_allclose(ks_omega.SCAN_K, np.arange(5) * np.pi / 8, rtol=0, atol=1e-9)
        with patch.object(ks_omega, "SCAN_K", [0., .2, .5, 1., 1.]):
            with self.assertRaises(ValueError):
                self.run_with_fault()

    def test_omega_rejects_truncation_wrong_momenta_and_nonfinite_values(self):
        self.assertLess(self.run_with_fault(), 1e-5)
        for fault in ("short", "order", "nan", "dense_short", "dense_nan", "gap_nan"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.run_with_fault(fault)

    def test_omega_recomputes_previously_unchecked_rows(self):
        self.assertGreater(self.run_with_fault("outlier", .4), 1e-5)
        self.assertGreater(self.run_with_fault("gap_outlier"), 1e-5)

    def test_omega_rejects_invalid_sectors_before_folding(self):
        for values in ([1.], [0., np.nan], [[0.], [1.]]):
            with self.subTest(values=values), \
                    patch.object(ks_omega, "_lanczos", return_value=np.array(values)), \
                    self.assertRaises(ValueError):
                ks_omega.dispersion(8, 1.)
        # 最后一个扇区与第二个折叠到同一动量，不能由前者的有效读数掩盖后者。
        good = np.array([0., 1.])
        bad = np.array([np.nan, 1.])
        with patch.object(ks_omega, "_lanczos", side_effect=[good, good, good, bad]), \
                self.assertRaises(ValueError):
            ks_omega.dispersion(8, 1.)

    def test_gap_requires_single_zero_momentum_value(self):
        for invalid in (([1.], [0.5], 1), ([0.], [np.nan], 1), ([0.], [0.5, 0.6], 1),
                        ([0.], [0.5], 2)):
            with self.subTest(invalid=invalid), \
                    patch.object(ks_omega, "dispersion", return_value=invalid), \
                    self.assertRaises(ValueError):
                ks_omega.gap_2d(8, 1.)

    def test_joint_fit_rejects_incomplete_row(self):
        data = {**ks_omega.GAP_2D, .25: ks_omega.GAP_2D[.25][:-1]}
        with self.assertRaises(ValueError):
            ks_omega.joint_fit(data)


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
                    "No module named 'tests.physics_checks.spin_chirality.ks_lanczos'",
                    name="tests.physics_checks.spin_chirality.ks_lanczos",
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
