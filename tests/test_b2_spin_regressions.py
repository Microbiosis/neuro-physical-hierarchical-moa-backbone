"""B2 自旋算子时间维、空序列与拟合写回回归。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin  # noqa: E402


def _static_params(n_groups: int = 2) -> dict[str, np.ndarray]:
    return {
        "theta_L": np.linspace(0.1, 0.2, n_groups),
        "theta_R": np.linspace(-0.1, -0.2, n_groups),
        "axis_L": np.tile(np.array([[0.0], [0.0], [1.0]]), (1, n_groups)),
        "axis_R": np.tile(np.array([[0.0], [0.0], [1.0]]), (1, n_groups)),
        "B": np.zeros((3, n_groups)),
        "mu": np.ones(n_groups),
        "mass": np.zeros(n_groups),
        "gamma": np.zeros(n_groups),
    }


def test_issue_069_one_dimensional_time_angle_is_not_static() -> None:
    params = _static_params(2)
    params["theta_L"] = np.array([0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="theta_L|time|shape|ambiguous"):
        spin.propagator_sequence_numpy(params, dt=0.1, n_groups=2)


def test_issue_070_time_dimension_must_match_sequence_length() -> None:
    config = spin.SpinChiralityConfig(dim=8, dt=0.1, absorption=False)
    operator = spin.SpinChiralityOperator(config, dtype=torch.complex128)
    u = torch.randn(2, 4, 8, dtype=torch.complex128)
    propagator = spin.propagator_torch(operator, dtype=u.dtype)

    with pytest.raises(ValueError, match="time|length|shape"):
        operator.forward_sequence(u, M_seq=propagator[:1])


def test_issue_071_empty_sequence_is_rejected_consistently() -> None:
    config = spin.SpinChiralityConfig(dim=8, dt=0.1, absorption=False)
    operator = spin.SpinChiralityOperator(config, dtype=torch.complex128)
    u = torch.empty(2, 0, 8, dtype=torch.complex128)

    with pytest.raises(ValueError, match="empty|sequence|length"):
        operator.forward_sequence(u)


def test_issue_072_fit_report_matches_written_parameter() -> None:
    config = spin.SpinChiralityConfig(
        dim=4,
        dt=2.0,
        absorption=False,
        gauge_mode="generator",
    )
    operator = spin.RealSpinChiralityOperator(
        config,
        representation="chiral4",
        dtype=torch.float64,
    )
    x = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]], dtype=torch.float64)
    y = torch.tensor(
        [[[math.cos(1.0), -math.sin(1.0), 1.0, 0.0]]],
        dtype=torch.float64,
    )

    result = operator.fit_procrustes(x, y, update=True)
    assert float(result["theta_L"][0]) == pytest.approx(float(operator.theta_L[0].detach()))
