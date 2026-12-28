"""自旋 chiral4 场与旋转轴转换回归。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin  # noqa: E402


def test_issue_068_chiral4_longitudinal_field_contract_matches_numpy() -> None:
    config = spin.SpinChiralityConfig(dim=4, dt=0.1, absorption=False)
    model = spin.RealSpinChiralityOperator(
        config,
        representation="chiral4",
        dtype=torch.float64,
    )
    x = torch.randn(1, 2, 4, dtype=torch.float64)
    with torch.no_grad():
        model.inner.B[:, 2] = 1.0
    params = {
        name: param.detach().cpu().numpy()
        for name, param in model.inner.named_parameters()
    }
    expected = spin.real_spin_chirality_numpy_forward(
        x.numpy(),
        params,
        dt=config.dt,
        representation="chiral4",
        absorption=config.absorption,
        gauge_mode=config.gauge_mode,
        splitting_order=config.splitting_order,
    )
    torch.testing.assert_close(model(x), torch.from_numpy(expected))


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_issue_073_rotation_axis_supports_autograd_tensors(device: str) -> None:
    u1 = torch.tensor([1.0 + 0.0j], dtype=torch.complex128, device=device)
    u2 = torch.tensor([0.0 + 0.0j], dtype=torch.complex128, device=device)
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=device, requires_grad=True)

    out1, out2 = spin.apply_su2_spinor(u1, u2, axis, 0.3)
    (out1.real.sum() + out2.real.sum()).backward()
    assert axis.grad is not None
    assert torch.isfinite(axis.grad).all()
