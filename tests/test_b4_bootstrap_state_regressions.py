"""B4 自举、状态续算与低精度诊断回归。"""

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

from hybrid_moa_vl_operator_suite.baryogenesis_parity_operators import (  # noqa: E402
    baryogenesis_parity_operators as parity,
)
from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (  # noqa: E402
    cpu_gpu_self_bootstrapping_operators as boot,
)
from hybrid_moa_vl_operator_suite.local_self_modifying_operators import (  # noqa: E402
    local_self_modifying_operators as local,
)
from hybrid_moa_vl_operator_suite.nbsc_omega_operator import (  # noqa: E402
    nbsc_omega_operator as nbsc,
)
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import (  # noqa: E402
    quantum_resource_phasing_operators as quantum,
)
from hybrid_moa_vl_operator_suite.spinal_cord_pathway_operators import (  # noqa: E402
    spinal_cord_pathway_operators as spinal,
)


def test_issue_043_equal_isa_weight_translation_stays_finite() -> None:
    torch.manual_seed(0)
    shape = (1, 2, 4)
    x8, xa, xv, pg, ci = [torch.randn(shape) for _ in range(5)]
    theta = torch.zeros(4)
    kappa8 = torch.zeros(4)
    kappaa = torch.zeros(4)
    weights = torch.full((3, 4), 100.0)
    alpha = torch.zeros(4)
    beta = torch.zeros(4)
    eta = torch.zeros(4)

    out = boot.FusedCPUGPUSelfBootstrappingFunction.apply(
        x8,
        xa,
        xv,
        pg,
        ci,
        theta,
        kappa8,
        kappaa,
        weights,
        alpha,
        beta,
        eta,
        0.35,
        0.30,
        0.25,
        0.20,
        0.30,
        0.15,
        0.40,
    )
    assert torch.isfinite(out).all()


def test_issue_047_invalid_fixed_point_configs_are_rejected() -> None:
    with pytest.raises(ValueError, match="num_pairs|positive"):
        boot.ImplicitFixedPointRooflineConfig(d_model=8, num_pairs=0)
    with pytest.raises(ValueError, match="alpha_init|0.*1"):
        boot.ImplicitFixedPointRooflineConfig(d_model=8, alpha_init=0.0)


def test_issue_048_legacy_six_tuple_state_is_rejected() -> None:
    config = parity.ChiralBoltzmannConfig(d_model=8)
    model = parity.ChiralBoltzmannBaryogenesisBlock(config).double()
    x = torch.randn(2, 16, 8, dtype=torch.float64)
    _, state, _ = model(x[:, :7], return_state=True)

    with pytest.raises(ValueError, match="6|legacy|step|状态"):
        model(x[:, 7:], state=state[:6])


def test_issue_049_shared_state_broadcast_matches_explicit_expansion() -> None:
    config = local.LocalSelfModConfig(
        d_model=8,
        num_local_groups=2,
        local_rank=2,
    )
    model = local.LocalNonlinearSelfModifyingOp(config).double()
    x = torch.randn(2, 3, 8, dtype=torch.float64)
    shared = model.init_state(1).double()
    expanded = shared.expand(2, -1, -1, -1).contiguous()

    shared_out, shared_state, _ = model(x, state=shared, return_state=True)
    expanded_out, expanded_state, _ = model(x, state=expanded, return_state=True)
    torch.testing.assert_close(shared_out, expanded_out)
    torch.testing.assert_close(shared_state, expanded_state)


def test_issue_050_zero_terminal_state_diagnostic_is_finite_in_half() -> None:
    config = parity.ChiralBoltzmannConfig(d_model=8)
    model = parity.ChiralBoltzmannBaryogenesisBlock(config).half()
    with torch.no_grad():
        model.in_proj.bias.zero_()
    out, diagnostics = model(torch.zeros(1, 4, 8, dtype=torch.float16))

    assert torch.isfinite(out).all()
    assert math.isfinite(diagnostics["chiral_lr_imbalance"])


def test_issue_051_half_attention_entropy_is_finite() -> None:
    config = quantum.QuantumResourcePhasingConfig(d_model=8, n_heads=2)
    model = quantum.QuantumResourcePhasingOp(config).half()
    out, diagnostics = model(torch.randn(1, 4, 8, dtype=torch.float16))

    assert torch.isfinite(out).all()
    assert math.isfinite(diagnostics["mean_pair_attention_entropy"])


def test_issue_051_invalid_mixing_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mixing_mode"):
        quantum.QuantumResourcePhasingConfig(d_model=8, n_heads=2, mixing_mode="causl")


def test_issue_052_antiphase_corr_matches_pearson(monkeypatch) -> None:
    config = spinal.SpinalCPGReflexODEConfig(d_model=8, phi_beta=1.0)
    model = spinal.SpinalCPGReflexODEBlock(config).double()
    yf = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64).view(1, 4, 1).repeat(1, 1, 4)
    ye = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64).view(1, 4, 1).repeat(1, 1, 4)
    uf = torch.log(torch.expm1(yf))
    ue = torch.log(torch.expm1(ye))
    zeros = torch.zeros_like(uf)
    monkeypatch.setattr(
        model,
        "evolve_spinal_ode",
        lambda *_args, **_kwargs: (uf, ue, zeros, zeros, zeros),
    )

    _, diagnostics = model(torch.zeros(1, 4, 8, dtype=torch.float64), use_triton=False)
    assert diagnostics["mean_antiphase_corr"] == pytest.approx(-1.0)


def test_issue_053_half_precision_decay_accumulates() -> None:
    operator = nbsc.NBSCOperator(segments=4).half()
    state = operator.initial_state(1)
    state = state._replace(plasticity=torch.ones_like(state.plasticity))
    drive = torch.zeros(1, operator.neuron_count, dtype=torch.float16)
    load = torch.zeros(1, operator.segments, dtype=torch.float16)

    for _ in range(100):
        state = operator(state, drive, load).state
    assert float(state.plasticity.detach().mean()) < 1.0
