"""自旋反演、因果性与设备端归约回归。"""
import importlib

import numpy as np
import pytest
import torch

from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin


@pytest.mark.parametrize("mode,order", [("protocol", 1), ("generator", 2),
                                        ("generator", 1), ("protocol", 2)])
def test_dirac8_inversion(mode, order):
    rng = np.random.default_rng(534)
    dt = 0.53
    groups = 4
    config = spin.SpinChiralityConfig(8 * groups, dt=dt, gauge_mode=mode, splitting_order=order)
    model = spin.RealSpinChiralityOperator(config, dtype=torch.float64)
    params = {key: rng.normal(size=(3, groups)) for key in ("axis_L", "axis_R", "B")}
    params.update({key: rng.normal(size=groups) * 6 for key in ("theta_L", "theta_R", "mu")})
    params.update(mass=np.array([0., np.pi / (2 * dt), -6., 7.]), gamma=rng.random(groups))
    x = rng.normal(size=(2, 17, 8 * groups))
    y = spin.real_spin_chirality_numpy_forward(
        x, params, dt, gauge_mode=mode, splitting_order=order, representation="dirac8"
    )
    initial = [p.detach().clone() for p in model.parameters()]
    result = model.fit_procrustes(x, y, update=False)
    assert all(torch.equal(a, b) for a, b in zip(initial, model.parameters()))
    assert result["residual_fro"].max() < 1e-11
    np.testing.assert_allclose(result["gamma"], params["gamma"], atol=1e-12)
    model.fit_procrustes(torch.tensor(x), torch.tensor(y), update=True)
    torch.testing.assert_close(model(torch.tensor(x)), torch.tensor(y), atol=1e-11, rtol=0)


def test_numba_cpu_view():
    from hybrid_moa_vl_operator_suite.local_self_modifying_operators import local_self_modifying_operators as mod
    x = torch.randn(3, 4, requires_grad=True)
    assert np.shares_memory(mod._numba_view(x), x.detach().numpy())
    assert mod._numba_view(x.T).flags.c_contiguous


NEURAL = [
    ("corticospinal_chaotic", "CorticospinalChaoticConfig", "CorticospinalChaoticPathwayOp"),
    ("corticospinal_chaotic", "DelayedCorticospinalODEConfig", "DelayedCorticospinalChaoticODEBlock"),
    ("dissociative_trauma_neuro", "DissociativeTraumaConfig", "DissociativeTraumaNeuroOp"),
    ("dissociative_trauma_neuro", "CorticolimbicBistableMemoryConfig", "CorticolimbicBistableMemoryBlock"),
    ("neuro_nonlinear", "NeuroNonlinearConfig", "NonlinearDendriticNeuroOp"),
    ("neuro_nonlinear", "TwoCompartmentDendriticFHNConfig", "TwoCompartmentDendriticFHNBlock"),
    ("sleep_subconscious_neuro", "SleepSubconsciousConfig", "SleepSubconsciousNeuroOp"),
    ("spinal_cord_pathway", "SpinalCordPathwayConfig", "SpinalCordPathwayOp"),
    ("spinal_cord_pathway", "SpinalCPGReflexODEConfig", "SpinalCPGReflexODEBlock"),
    ("tulpa_neuro", "TulpaNeuroConfig", "TulpaNeuroCognitiveOp"),
    ("tulpa_neuro", "ActiveInferenceMultiAgentConfig", "ActiveInferenceMultiAgentBlock"),
    ("local_self_modifying", "LocalSelfModConfig", "LocalNonlinearSelfModifyingOp"),
]


@pytest.mark.parametrize("name,config,op", NEURAL)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_prefix_and_parameter_gradients(name, config, op, device):
    torch.manual_seed(642)
    mod = importlib.import_module(f"hybrid_moa_vl_operator_suite.{name}_operators.{name}_operators")
    kwargs = {"causal": True} if name == "sleep_subconscious_neuro" else {}
    model = getattr(mod, op)(getattr(mod, config)(d_model=32, **kwargs)).to(device)
    x = torch.randn(2, 7, 32, device=device, requires_grad=True)
    target = torch.randn_like(x)

    def run():
        y, diag = model(x)
        assert isinstance(diag, dict)
        return y, torch.autograd.grad((y * target).sum(), (x, *model.parameters()))

    y, grads = run()
    assert all(g.isfinite().all() for g in grads)
    if device == "cuda":
        assert all(torch.equal(g, h) for g, h in zip(grads, run()[1]))
    x2 = x.detach().clone()
    x2[:, 4:] += 3
    torch.testing.assert_close(model(x2)[0][:, :4], y[:, :4], rtol=0, atol=0)


@pytest.mark.skipif(not (torch.cuda.is_available() and spin.HAS_TRITON), reason="需要 CUDA 与 Triton")
@pytest.mark.parametrize("varying", [True, False])
def test_spin_deterministic_adjoint(varying):
    torch.manual_seed(91)
    u = torch.randn(3, 11, 12, dtype=torch.complex128, device="cuda")
    shape = (11, 3, 4, 4) if varying else (3, 4, 4)
    m = torch.randn(shape, dtype=u.dtype, device=u.device) / 4
    go = torch.randn_like(u)
    y = spin.sequence_triton_forward(u, m, 0.3)
    expected = spin.sequence_adjoint_real(
        spin._c2r_vec(go), spin._c2r_vec(u), spin._c2r_vec(y), spin._c2r_mat(m), 0.3
    )
    first = spin.sequence_triton_backward(go, u, y, m, 0.3)
    second = spin.sequence_triton_backward(go, u, y, m, 0.3)
    for actual, repeated, ref in zip(first, second, expected):
        assert torch.equal(actual, repeated)
        torch.testing.assert_close(actual.reshape_as(ref), ref, atol=1e-11, rtol=1e-11)

