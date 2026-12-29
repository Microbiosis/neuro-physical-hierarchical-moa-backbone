"""量子与场算子测试，验证真实张量路径和极端偏振。"""
import importlib

import pytest
import torch

from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import vacuum_zpe_fluctuation_operators as zpe


@pytest.mark.parametrize("mode", ["smooth_mollified", "piecewise_fp16"])
def test_fp16_writeback(mode):
    tau = 2.0 ** -14
    x = torch.tensor([0., tau, -tau, tau * 2], dtype=torch.float16, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    opts = dict(polarization_mode=mode, fp16_safe_grad_clamp=mode == "piecewise_fp16")
    for v in (*zpe._stokes_unit_coeffs(x, y, **opts), zpe._stokes_half_phase(x, y, **opts)):
        gradients = torch.autograd.grad(v, (x, y), torch.full_like(v, 1000), retain_graph=True)
        assert all(g.isfinite().all() for g in gradients)
    assert gradients[1][1].abs() == torch.finfo(torch.float16).max


def test_smooth_stokes_is_unit_and_differentiable():
    tau = 2.0 ** -14
    x = torch.tensor([-tau, -tau, 0., tau, 0.], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0., tau / 2, tau, tau, 0.], dtype=torch.float64, requires_grad=True)
    opts = {"polarization_mode": "smooth_mollified"}

    def stokes(a, b):
        c, s = zpe._stokes_unit_coeffs(a, b, **opts)
        phase = zpe._stokes_half_phase(a, b, **opts)
        return c, s, phase

    c, s, phase = stokes(x, y)
    torch.testing.assert_close(c.square() + s.square(), torch.ones_like(c))
    torch.testing.assert_close(c, (2 * phase).cos())
    torch.testing.assert_close(s, (2 * phase).sin())
    assert torch.autograd.gradcheck(stokes, (x, y), eps=1e-10, atol=1e-5)


MODELS = [
    ("baryogenesis_parity", "ParityBaryogenesisConfig", "ParityBaryogenesisAsymmetryOp"),
    ("baryogenesis_parity", "ChiralBoltzmannConfig", "ChiralBoltzmannBaryogenesisBlock"),
    ("quantum_resource_phasing", "QuantumResourcePhasingConfig", "QuantumResourcePhasingOp"),
    ("quantum_resource_phasing", "LindbladBlochResourceConfig", "LindbladBlochResourceBlock"),
    ("quantum_tidal", "QuantumTidalConfig", "QuantumTidalFluctuationOp"),
    ("quantum_tidal", "SplitStepSchrodingerConfig", "SplitStepSchrodingerTidalBlock"),
    ("supermembrane_spacetime", "SupermembraneSpacetimeConfig", "SupermembraneSpacetimeOp"),
    ("supermembrane_spacetime", "SymplecticRelativisticBraneConfig", "SymplecticRelativisticBraneBlock"),
    ("vacuum_zpe_fluctuation", "VacuumZPEFluctuationConfig", "VacuumZPEFluctuationOp"),
    ("vacuum_zpe_fluctuation", "GaussianQuantumOpticsConfig", "GaussianQuantumOpticsZPEBlock"),
]


@pytest.mark.parametrize("name,config,op", MODELS)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_prefix_and_gradients(name, config, op, device):
    torch.manual_seed(244)
    mod = importlib.import_module(f"hybrid_moa_vl_operator_suite.{name}_operators.{name}_operators")
    opts = {}
    if op in ("SplitStepSchrodingerTidalBlock", "SymplecticRelativisticBraneBlock"):
        opts.update(causal=True, n_steps=1)
    if op == "VacuumZPEFluctuationOp":
        opts.update(causal=True)
    if op == "GaussianQuantumOpticsZPEBlock":
        opts.update(polarization_mode="smooth_mollified")
    model = getattr(mod, op)(getattr(mod, config)(d_model=24, **opts)).to(device)
    x = torch.randn(2, 7, 24, device=device, requires_grad=True)
    target = torch.randn_like(x)

    def run():
        y, diag = model(x)
        assert isinstance(diag, dict)
        return y, torch.autograd.grad((y * target).sum(), (x, *model.parameters()))

    y, grads = run()
    assert all(g.isfinite().all() for g in grads)
    if device == "cuda":
        assert all(torch.equal(a, b) for a, b in zip(grads, run()[1]))
    changed = x.detach().clone()
    changed[:, 4:] += 5
    torch.testing.assert_close(model(changed)[0][:, :4], y[:, :4], atol=0, rtol=0)

