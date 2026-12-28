"""B9 验收、归档与报告真实性回归。"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

AUDIT_DIR = REPO_ROOT / "tests" / "production_audit"
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

import replay  # noqa: E402
import dispatch  # noqa: E402
import run_review  # noqa: E402
import smoke_test  # noqa: E402
from tests import check_wpdu_archive  # noqa: E402
from tests.audit import operator_independence_verification as independence  # noqa: E402
from tests.plugin_acceptance import test_nbsc_omega as nbsc_acceptance  # noqa: E402
from tests.atg_audit import labels as atg_labels  # noqa: E402
from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (  # noqa: E402
    cpu_gpu_self_bootstrapping_operators as boot,
)
from viz import check_gpu_launch as gpu_check  # noqa: E402


def test_issue_107_108_replay_uses_valid_masks_and_checks_padding() -> None:
    data = replay.replay("cpu")
    for case in data["cases"].values():
        assert case["logits"]["valid"]["max"] < 1e-9
        assert case["changed_rows"] == 0
        assert case["changed_tokens"] == 0


def test_issue_109_training_requires_loss_decrease(monkeypatch) -> None:
    monkeypatch.setattr(torch.optim.SGD, "step", lambda self, *args, **kwargs: None)
    result = replay.train("cpu", torch.float32, 0.05)
    assert result["pass"] is False


def test_issue_110_language_job_requires_expected_kernel() -> None:
    assert not dispatch._kernel_expectation_met("language", {"unrelated_kernel": 1})
    assert dispatch._kernel_expectation_met("language", {"_flash_fwd_kernel": 1})


def test_issue_111_nonfinite_gradients_fail_check() -> None:
    class BadModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x * self.weight

    module = BadModule()
    x = torch.ones(1, requires_grad=True)
    out = module(x) * float("inf")
    assert not gpu_check._finite_output_and_gradients(module, x, out)


def test_issue_112_parameter_gradient_coverage_is_required() -> None:
    class PartialModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.params = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(5)])

        def forward(self, x):
            return self.params[0] * x

    module = PartialModule()
    module(torch.ones(1)).sum().backward()
    with pytest.raises(AssertionError, match="gradient|梯度|覆盖"):
        nbsc_acceptance.gradient_report(module)


def test_issue_113_empty_self_check_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty|result|空"):
        smoke_test._validate_self_check_result("probe", None)
    with pytest.raises(ValueError, match="empty|result|空"):
        smoke_test._validate_self_check_result("probe", {})


def test_issue_116_bootstrap_verification_checks_backward_drift() -> None:
    report = {
        "is_native_binary": True,
        "binary_fixed_point_match": True,
        "stage1_to_stage2_bwd_diff": 1.0,
    }
    assert not boot._bootstrap_verified(report)


def test_issue_117_unexecuted_backend_has_no_timing() -> None:
    metrics = boot._backend_metrics(1.0, None, False)
    assert metrics["triton_ms"] is None
    assert metrics["speedup"] is None


def test_issue_119_optimized_python_still_runs_critical_check() -> None:
    code = "import smoke_test; smoke_test._require(False, 'forced failure')"
    result = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0


def test_issue_120_review_revision_tracks_script_changes(tmp_path: Path) -> None:
    first = tmp_path / "a.py"
    second = tmp_path / "b.py"
    first.write_text("print(1)\n", encoding="utf-8")
    second.write_text("print(2)\n", encoding="utf-8")
    before = independence._review_revision(tmp_path)
    second.write_text("print(3)\n", encoding="utf-8")
    after = independence._review_revision(tmp_path)
    assert before != after


def test_issue_114_review_default_archive_is_current() -> None:
    archive = REPO_ROOT / run_review.ARCHIVE
    assert independence.verify_isolation_archive(archive)


def test_issue_114_wpdu_archive_checker_accepts_current_archive() -> None:
    check_wpdu_archive.main()


def test_issue_115_validation_mutation_does_not_change_training_fold() -> None:
    rng = np.random.default_rng(115)
    x = rng.standard_normal((8, 4, 3))
    outputs = [rng.standard_normal(x.shape) for _ in range(3)]
    noise = rng.standard_normal((8, 4, 3))
    weights = np.array([0.2, -0.4, 0.6])
    fit, valid = independence._cv_fold_indices(32, 4)[0]

    before = independence._fold_local_score_data(
        x, outputs, weights, noise, fit, valid
    )
    changed_x = x.copy()
    changed_outputs = [output.copy() for output in outputs]
    changed_noise = noise.copy()
    changed_x.reshape(32, 3)[valid] += 10.0
    for output in changed_outputs:
        output.reshape(32, 3)[valid] -= 7.0
    changed_noise.reshape(32, 3)[valid] += 5.0
    after = independence._fold_local_score_data(
        changed_x, changed_outputs, weights, changed_noise, fit, valid
    )

    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert not np.allclose(before[2], after[2])
    assert not np.allclose(before[3], after[3])


def test_issue_118_whole_layer_composition_checks_nonzero_generators() -> None:
    rows = atg_labels.modality()
    assert rows.get("zero", {}).get("composition_max_error", float("inf")) < 1e-12
    assert rows.get("equal_nonzero", {}).get("composition_max_error", float("inf")) < 1e-12
    assert rows.get("one_sided", {}).get("composition_max_error", float("inf")) < 1e-12
    assert rows.get("discrete_one_sided", {}).get("composition_max_error", 0.0) > 1e-3
