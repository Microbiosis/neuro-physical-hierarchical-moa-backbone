"""V-03 至 V-05 的固定扰动、合成目标与日志验收。"""
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests.audit import operator_independence_verification as audit


class OperatorAuditTests(unittest.TestCase):
    def test_recomputed_scores_reject_changed_or_incomplete_records(self):
        from formal.operator_scores import measure_scores, verify_logged_scores

        main, control = measure_scores()
        self.assertEqual(len(main), 14)
        self.assertGreater(min(row[2] for row in main.values()), 0.020)
        self.assertLess(abs(control[2]), 0.001)
        path = Path(__file__).resolve().parents[1] / "docs" / "operator_independence_2026-12-28.log"
        log = path.read_text(encoding="utf-8-sig")
        verify_logged_scores(log.splitlines(), main, control)
        repeated = next(line for line in log.splitlines() if "删除 [08:" in line)
        full = next(line for line in log.splitlines() if "合成目标的完整模型四折 R2" in line)
        reduced = next(line for line in log.splitlines() if "删除 [08:" in line)
        control_line = next(line for line in log.splitlines() if "负对照" in line)
        full_value = float(full.split("=")[-1])
        reduced_value = float(reduced.split("R2=")[1].split()[0])
        control_value = float(control_line.split("R2=")[1].split()[0])
        control_delta = float(control_line.split("Delta R2 = ")[1].split()[0])
        for changed in (
            log.replace(full, full.replace(f"{full_value:.8f}", f"{full_value + 1e-8:.8f}")),
            log.replace(reduced, reduced.replace(f"{reduced_value:.8f}", f"{reduced_value + 1e-8:.8f}")),
            log.replace(control_line, control_line.replace(f"{control_value:.8f}", "nan")),
            log.replace(control_line, control_line.replace(f"{control_delta:+.8e}", "-1.8e-7")),
            log.replace("删除 [01:", "丢失 [01:"),
            log + "\n" + repeated,
            log.split("[Dimension V]")[0],
        ):
            self.assertNotEqual(log, changed)
            with self.assertRaises(ValueError):
                verify_logged_scores(changed.splitlines(), main, control)

    def test_fixed_perturbation_and_synthetic_target_control(self):
        # 不执行隔离子进程，保留相同随机种子和全部 14 路真实解析算子。
        buf = io.StringIO()
        with patch.object(audit, "STANDALONE_OPERATOR_FILES", ()), contextlib.redirect_stdout(buf):
            audit.run_five_dimensional_operator_independence_verification()
        report = buf.getvalue()
        self.assertNotIn("dY_i / dTheta", report)
        self.assertNotIn("IRREPLACEABLE", report)
        self.assertNotIn("orthogonal", report.lower())
        self.assertIn("扰动 +5", report)
        response = next(line for line in report.splitlines() if "扰动 +5" in line)
        self.assertAlmostEqual(float(response.split(" = ")[-1]), 0.08156249, delta=5e-7)
        self.assertIn("合成目标", report)
        control = next(line for line in report.splitlines() if "负对照" in line)
        delta = float(control.split("Delta R2 = ")[1].split()[0])
        self.assertAlmostEqual(delta, -5.62152288e-8, delta=1e-10)

    def test_spin_self_tests_check_every_result_before_recording_success(self):
        check = audit._check_spin_output
        check('{"first": 0.0, "value_magnitude": 123}\n{"second": 2e-10}', expected=2)
        with self.assertRaises(ValueError):
            check('{"first": 0}', expected=2)
        for payload in ('', '{}', '{"view_magnitude": 17}', '{"skipped_no_x": 0}',
                        '{"bad": 1e-5}', '{"bad": -1}', '{"bad": NaN}', '{"bad": Infinity}',
                        '{"first": 0}\n{"hidden": -1e-4}', '{"first": 0}\n[PASS]'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                check(payload)

    def test_log_requires_source_revision_unique_paths_and_method(self):
        a = "[ISOLATED PASS] moa_operators/moa_operators.py | standalone-import+self-test"
        b = "[ISOLATED PASS] payload/viral_host_operator.py | family-import+self-test"
        rev = "[SOURCE SHA256] abc"
        expected = ("moa_operators/moa_operators.py", "payload/viral_host_operator.py")
        check = audit._validate_isolation_log
        self.assertTrue(check([rev, b, a], "abc", expected))
        for lines in ([rev, a, a], [rev, a], [rev, b, b, a], [a, b],
                      [rev, a, b.replace("viral_host_operator.py", "c.py")],
                      [rev, a, b.replace("family-import", "standalone-import")],
                      [rev, a.replace("standalone-import", "family-import"), b],
                      [rev, a, b.replace("family-import", "unknown")],
                      [rev, a, "[ISOLATED SKIP] b.py | 缺依赖"]):
            with self.subTest(rows=lines):
                with self.assertRaises(ValueError):
                    check(lines, "abc", expected)
        with self.assertRaises(ValueError):
            check([rev, a, b], "def", expected)
        with self.assertRaises(ValueError):
            check([rev, a, b], "abc", (expected[0], expected[0]))

    def test_self_test_plan_is_checked_per_path(self):
        tested = ("moa_operators/moa_operators.py", "spin_chirality/operator.py",
                  "payload/viral_host_operator.py")
        imported = ("payload/payload_core.py", "payload/viral_operator.py")
        expected = tested + imported
        for marked in (tested, (), expected, (tested[0], tested[1], imported[0])):
            rows = ["[SOURCE SHA256] abc"]
            for path in expected:
                method = "standalone-import" if path in tested[:2] else "family-import"
                if path in marked:
                    method += "+self-test"
                rows.append(f"[ISOLATED PASS] {path} | {method}")
            with self.subTest(marked=marked):
                if marked == tested:
                    self.assertTrue(audit._validate_isolation_log(rows, "abc", expected))
                else:
                    with self.assertRaises(ValueError):
                        audit._validate_isolation_log(rows, "abc", expected)

    def test_child_failure_cannot_be_reported_as_pass(self):
        path = "moa_operators/moa_operators.py"
        for message in ("[FAIL] 0 passed", "[PASS] A\n[FAIL] B", "0 passed", "BYPASS",
                        "[PASS] A\n[ERROR] B", "[PASS] A\n1 failed"):
            replies = [subprocess.CompletedProcess([], 0, s, "") for s in ("", message)]
            output = io.StringIO()
            with self.subTest(message=message), \
                    patch.object(audit, "STANDALONE_OPERATOR_FILES", (path,)), \
                    patch.object(audit.subprocess, "run", side_effect=replies) as child, \
                    contextlib.redirect_stdout(output):
                with self.assertRaises((ValueError, AssertionError)):
                    audit.run_five_dimensional_operator_independence_verification()
                self.assertEqual(child.call_count, 2)
                self.assertNotIn("[ISOLATED PASS]", output.getvalue())

    def test_explicit_success_markers_and_payload_summary(self):
        for message in ("[PASS]", "OK  [PASS < 1e-6]", "ALL CHECKS PASSED.",
                        "[PASS] A\n[PASS] B\n判据 2 条，失败 0 条"):
            with self.subTest(message=message):
                audit._check_cli_output(message)
        for message in ("[PASS] A\n判据 2 条，失败 0 条", "[PASS] A\n判据 1 条，失败 1 条",
                        "[PASS] A\n判据 0 条，失败 0 条"):
            with self.subTest(message=message), self.assertRaises(ValueError):
                audit._check_cli_output(message)

    def test_verify_archived_file_rejects_stale_sources(self):
        with tempfile.TemporaryDirectory() as work, patch.object(audit, "STANDALONE_OPERATOR_FILES", ("a.py",)):
            path = Path(work, "log.txt")
            path.write_text("[SOURCE SHA256] abc\n[ISOLATED PASS] a.py | standalone-import\n", encoding="utf-8")
            with patch.object(audit, "_suite_revision", return_value="abc"):
                self.assertTrue(audit.verify_isolation_archive(path))
            with patch.object(audit, "_suite_revision", return_value="changed"):
                with self.assertRaises(ValueError):
                    audit.verify_isolation_archive(path)


if __name__ == "__main__":
    unittest.main()
