"""B2 物理算子前向、反向与边界回归。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import (  # noqa: E402
    adaptive_checkpointed_adjoint_megakernels as adaptive,
)
from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import (  # noqa: E402
    high_order_pde_ode_megakernels as high,
)
from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import (  # noqa: E402
    physical_wave_dynamics_operators as wave,
)


def test_issue_017_disabled_branch_is_not_executed(monkeypatch) -> None:
    layer = wave.UnifiedPhysicalWaveDynamicsLayer(
        wave.PhysicalWaveDynamicsConfig(d_model=8, enable_schwinger_zpe=False)
    )
    monkeypatch.setattr(
        layer.op_zpe,
        "forward",
        lambda _x: np.full((2, 4, 8), np.nan, dtype=np.float64),
    )

    y, _ = layer.forward(np.ones((2, 4, 8), dtype=np.float64))
    assert np.isfinite(y).all()


def test_issue_018_disabled_gate_has_zero_gradient() -> None:
    layer = wave.UnifiedPhysicalWaveDynamicsLayer(
        wave.PhysicalWaveDynamicsConfig(d_model=8, enable_schwinger_zpe=False)
    )
    x = np.ones((2, 4, 8), dtype=np.float64)
    layer.forward(x)
    _, grads = layer.backward(np.ones_like(x))

    assert float(grads["zpe_tunnel_gate"]) == 0.0


def test_issue_019_high_order_layer_returns_gate_gradients() -> None:
    layer = high.UnifiedHighOrderPhysicsMegakernelLayer(8)
    x = np.ones((2, 4, 8), dtype=np.float64)
    layer.forward(x)
    _, grads = layer.backward(np.ones_like(x))

    for name in ("gate_verlet", "gate_cn", "gate_rk2", "gate_dbi"):
        assert name in grads
        assert np.isfinite(grads[name]).all()


@pytest.mark.parametrize(
    "module_type",
    [
        wave.SchwingerZPEWavePacketModule,
        wave.SymplecticDampedHarmonicModule,
        high.StormerVerletSymplecticModule,
        adaptive.CheckpointedAdaptiveStormerVerletModule,
    ],
)
def test_issue_022_cpu_eps_zpe_changes_output(module_type) -> None:
    low = module_type(8, eps_zpe=1e-4).double()
    high_eps = module_type(8, eps_zpe=0.2).double()
    high_eps.load_state_dict(low.state_dict())
    x = torch.randn(2, 4, 8, dtype=torch.float64)

    assert not torch.allclose(low(x), high_eps(x))


@pytest.mark.parametrize(
    "module_type",
    [
        wave.SchwingerZPEWavePacketModule,
        high.StormerVerletSymplecticModule,
    ],
)
def test_issue_023_cpu_bfloat16_input_is_supported(module_type) -> None:
    module = module_type(8).to(dtype=torch.bfloat16)
    x = torch.ones(2, 4, 8, dtype=torch.bfloat16)

    y = module(x)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()


@pytest.mark.parametrize(
    "operator_type",
    [
        wave.ReactionDiffusionField2DOp,
        high.CrankNicolsonIMEX2DMegakernelOp,
        adaptive.AdaptiveCrankNicolsonIMEX2DOp,
    ],
)
def test_issue_024_empty_sequence_is_rejected(operator_type) -> None:
    operator = operator_type(8)
    with pytest.raises(ValueError, match="empty|sequence|length"):
        operator.forward(np.empty((2, 0, 8), dtype=np.float64))


def test_issue_025_zero_segment_length_is_rejected_consistently() -> None:
    operator = adaptive.CheckpointedAdaptiveStormerVerletOp(8)
    with pytest.raises(ValueError, match="seg_len|positive"):
        operator.forward(np.ones((2, 4, 8), dtype=np.float64), seg_len=0)

    module = adaptive.CheckpointedAdaptiveStormerVerletModule(8).double()
    with pytest.raises(ValueError, match="seg_len|positive"):
        module(torch.ones(2, 4, 8, dtype=torch.float64), seg_len=0)
