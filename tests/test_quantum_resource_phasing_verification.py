#!/usr/bin/env python3
"""quantum_resource_phasing_operators 验证套件严格/宽松模式回归测试。"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import (  # noqa: E402
    quantum_resource_phasing_operators as qrp,
)


class QuantumResourcePhasingVerificationTests(unittest.TestCase):
    def _run_suite(self, **kwargs) -> tuple[int, str]:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            qrp.run_quantum_resource_phasing_verification_suite(**kwargs)
        return 0, stdout.getvalue()

    def _run_cli(self, *argv: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = qrp.main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_default_strict_fails_without_torch(self) -> None:
        with patch.object(qrp, "HAS_TORCH", False):
            with self.assertRaisesRegex(ImportError, "PyTorch is required"):
                self._run_suite()

    def test_lenient_without_torch_reports_partial_only(self) -> None:
        with patch.object(qrp, "HAS_TORCH", False):
            _code, output = self._run_suite(strict=False)
        self.assertIn("Partial verification passed", output)
        self.assertIn("Torch checks skipped", output)
        self.assertNotIn("All quantum resource phasing operator checks passed.", output)

    @unittest.skipUnless(qrp.HAS_TORCH, "PyTorch is required for the full-suite regression")
    def test_strict_suite_with_torch_runs_full_checks(self) -> None:
        audit = {
            "p1_min_eig": 0.0,
            "p1_max_purity": 1.0,
            "p1_t2_margin": 0.0,
            "p2_norm_drift": 0.0,
            "p2_vn_drift": 0.0,
            "p2_qsl_margin": 0.0,
            "p3_strang_order": 2.0,
            "p3_err_fine": 0.0,
            "p3_gibbs_err": 0.0,
            "p4_io_dcl1_max": 0.0,
            "p4_io_dcrel_max": 0.0,
            "p4_rabi_crel": 1.0,
            "p5_dpi_max_increase": 0.0,
            "p6_kraus_err": 0.0,
        }
        benchmark = {
            "legacy": {"test_mse": 1.0, "test_r2": 0.0},
            "incoherent_io": {"test_mse": 1.0, "test_r2": 0.0},
            "full_lindblad": {"test_mse": 0.1, "test_r2": 0.95},
        }
        with patch.object(qrp, "HAS_TRITON", False), patch.object(
            qrp, "measure_lindblad_bloch_physics_audit", return_value=audit
        ), patch.object(qrp, "run_quantum_ramsey_tomography_benchmark", return_value=benchmark):
            _code, output = self._run_suite()
        self.assertIn("All quantum resource phasing operator checks passed.", output)
        self.assertIn("PyTorch custom-autograd gradcheck: PASS", output)
        self.assertIn("External Benchmark", output)

    def test_cli_default_strict_fails_without_torch(self) -> None:
        with patch.object(qrp, "HAS_TORCH", False):
            code, stdout, stderr = self._run_cli()
        self.assertEqual(code, 1)
        self.assertIn("PyTorch is required", stdout + stderr)
        self.assertNotIn("All quantum resource phasing operator checks passed.", stdout)

    def test_cli_allow_skip_reports_partial_without_torch(self) -> None:
        with patch.object(qrp, "HAS_TORCH", False):
            code, stdout, stderr = self._run_cli("--allow-skip")
        self.assertEqual(code, 0)
        self.assertIn("Partial verification passed", stdout)
        self.assertIn("Torch checks skipped", stdout)
        self.assertNotIn("All quantum resource phasing operator checks passed.", stdout)
        self.assertEqual(stderr, "")

    def test_cli_unknown_argument_fails(self) -> None:
        code, _stdout, stderr = self._run_cli("--unknown")
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
