"""回归检查使用真实张量、梯度及前缀扰动。"""
import numpy as np
import pytest
import torch
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    compositional_synergy_operator as cs,
    hybrid_interleaved_operator as hi,
    snn_lnn_hybrid_operator as sn,
    riemannian_msa_diagnostics as msa,
)

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
def test_metric_keeps_graph_and_device(device):
    scale = torch.tensor([1., 4.], dtype=torch.float64, device=device, requires_grad=True)
    pts = torch.randn(3, 2, device=device, dtype=scale.dtype)
    metrics = msa.PullbackMSADiagnostic()(lambda x: x, lambda x: scale*x, pts)
    dist = metrics["msa_distance"]
    assert dist.device == pts.device and dist.dtype == torch.float64
    torch.testing.assert_close(dist, scale.new_tensor(.75))
    torch.testing.assert_close(torch.autograd.grad(dist, scale)[0], scale.new_tensor([-.25, .0625]))
    a, b = (torch.diag(scale.new_tensor(vals)) for vals in ([1., 4., 0.], [1., 1., 0.]))
    ds, rank, gap = msa.common_subspace_spectral_ratio_torch(a, b)
    assert rank == 2 and gap == 0
    torch.testing.assert_close(ds, scale.new_tensor(.5))


def test_prefix_is_causal_and_bounded():
    cfg = hi.HybridInterleavedConfig(embed_dim=4, block_size=4, causal_intra_block=True)
    block = hi.HybridInterleavedBlock(cfg)
    x = torch.randn(1, 7, 4, dtype=torch.complex64, requires_grad=True)
    y = block(x)
    changed = x.detach().clone()
    changed[:, 2:] += 20
    assert torch.equal(y.output[:, :2], block(changed).output[:, :2])
    torch.testing.assert_close(y.unitary_branch.abs().norm(dim=-1), x.abs().norm(dim=-1))
    assert torch.autograd.grad(y.output[:, :2].real.sum(), x)[0][:, 2:].count_nonzero() == 0
    arr = x.detach().numpy()[0, :4]
    v = np.ones((1, 4, 2), dtype=np.complex128)
    def run(z):
        return hi.hybrid_interleaved_forward_np(z, v, z, z, z, np.array(.3), cfg)
    np.testing.assert_array_equal(run(arr).output[:2], run(changed.numpy()[0, :4]).output[:2])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("interface", ["complex", "real_imag"])
def test_precision_and_gradients(device, dtype, amp, interface):
    dt = torch.float32 if amp else dtype
    for cls, cfg in (
        (hi.HybridInterleavedBlock, hi.HybridInterleavedConfig(embed_dim=4, interface=interface)),
        (cs.CompositionalSynergyBlock, cs.CompositionalSynergyConfig(
            embed_dim=4, interface=interface, differentiable_mcwf=True)),
        (sn.SNNLNNHybridBlock, sn.SNNLNNHybridConfig(embed_dim=4)),
    ):
        module = cls(cfg).to(device=device, dtype=dt)
        x = torch.randn(2, 5, 4, 2, device=device, dtype=dt)
        if cls == sn.SNNLNNHybridBlock:
            x = x[..., 0]
        elif interface == "complex":
            x = torch.view_as_complex(x.float())
        x.requires_grad_()
        with torch.autocast(device, enabled=amp, dtype=dtype):
            result = module(x)
            loss = result.output.abs().square().mean()
        loss.backward()
        assert torch.isfinite(result.output).all() and torch.isfinite(x.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)


def test_real_blocks_and_alignment():
    from tests.audit.operator_independence_verification import verify_first_principles_torch_blocks_independence
    from tests.exp_cross_modal_msa_vs_cosine import train_tensor_alignment

    stats = verify_first_principles_torch_blocks_independence()
    assert stats["forward"]["rank"] == stats["backward"]["rank"] == 12
    assert stats["off_diagonal_max"] == 0 and stats["diagonal_min"] > 0
    assert stats["forward"]["within_thresholds"]
    assert stats["backward"]["within_thresholds"]
    for kind in ("raw_forward", "raw_backward", "forward", "backward"):
        row = stats[kind]
        assert row["within_thresholds"] == (row["max_abs_cosine"] < .85 and row["max_vif"] < 5.)
    assert stats["residual_forward"]["within_thresholds"]
    assert stats["residual_backward"]["within_thresholds"]
    calibrated = verify_first_principles_torch_blocks_independence(calibrate=True)
    assert len(calibrated["calibration"]) == 3
    for key in ("forward", "backward"):
        assert calibrated[key]["rank"] == 12
        assert calibrated[key]["max_abs_cosine"] < .85
        assert calibrated[key]["max_vif"] < 5.
    assert calibrated["off_diagonal_max"] == 0 and calibrated["diagonal_min"] > 0
    result = train_tensor_alignment("cpu")
    assert result["loss_after"] < result["loss_before"]
    assert result["msa_after"] < result["msa_before"]


@pytest.mark.parametrize("name", ["viral_ecology", "viral_lineage", "viral_recombination", "viral_spatial"])
def test_rk2_continuous_step(name):
    import copy
    from importlib import import_module
    module = import_module("hybrid_moa_vl_operator_suite.payload." + name)
    if name == "viral_ecology":
        state = module.make_world()
        module.seed_payload(state)
        keys = ("guard", "state")
    else:
        state = module.initial_world()
        keys = ("payload", "output")
    for method in ("bad", "RK4"):
        with pytest.raises(ValueError, match="method"):
            module.step(copy.deepcopy(state), method=method)
    baseline = module.step(copy.deepcopy(state))
    legacy = module.step(copy.deepcopy(state), method="euler")
    for key in keys:
        np.testing.assert_array_equal(legacy[key], baseline[key])
    large = module.step(copy.deepcopy(state), dt=4., method="rk2")
    for key in keys:
        assert np.isfinite(large[key]).all() and (large[key] >= 0).all()
    assert np.max(large["guard"]) <= 1


def test_disarm_expectation_and_variance():
    # 离散化均匀随机数的三个区间，直接积分两种估计量。
    class Fixed:
        def __init__(self, u):
            self.u = u

        def uniform(self, low, high, size):
            return np.full(size, self.u)

    logits = np.array([-.25])
    p, derivative = cs.fast_sigmoid_mollifier_np(logits, 2.)
    points = sorted([0., p[0], 1. - p[0], 1.])
    estimates, reinforce = [], []
    for left, right in zip(points, points[1:]):
        u = (left + right) / 2
        estimates.append(cs.disarm_antithetic_grad_np(logits, 2., lambda b: b[0], Fixed(u))[0])
        reinforce.append(float(u < p[0]) * derivative[0] / p[0])
    weights = np.diff(points)
    np.testing.assert_allclose(weights @ estimates, derivative[0], atol=1e-14)
    assert weights @ np.square(estimates) < weights @ np.square(reinforce)
    empirical = cs.disarm_antithetic_grad_np(logits, 2., lambda b: b[0], np.random.default_rng(0), 12000)
    np.testing.assert_allclose(empirical, derivative, atol=.015)


def test_heun_convergence_and_large_step_decay():
    from hybrid_moa_vl_operator_suite.payload.payload_core import heun_step

    def solve(count, duration):
        state = {"y": np.array([1.])}
        for _ in range(count):
            state = heun_step(state, lambda y: {"y": -y}, duration / count)
        return state["y"][0]

    errors = [abs(solve(n, 1.) - np.exp(-1.)) for n in (8, 16, 32)]
    assert all(3.8 < a / b < 4.5 for a, b in zip(errors, errors[1:]))
    assert 0 < solve(1, 8.) < solve(1, 4.) < 1


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("interface", ["complex", "real_imag"])
@pytest.mark.parametrize("amp", [False, True])
def test_world_and_particle_precision(device, dtype, interface, amp):
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import schrodinger_wpdu_operators as wp

    torch.manual_seed(2026)
    dt = torch.float32 if amp else dtype
    world = wp.MultimodalSchrodingerWorldModel(wp.WorldModelConfig(
        img_size=8, patch_size=4, vocab_size=16, n_layers=1, d_model=8,
        codebook_size=8, d_codebook=4, complex_format=interface,
    )).to(device=device, dtype=dt)
    img = torch.randn(2, 3, 8, 8, device=device, dtype=dt, requires_grad=True)
    tokens = torch.tensor([[1, 2, 3], [3, 2, 1]], device=device)
    particle = wp.WPDUOperator(wp.WPDUConfig(
        d_model=8, codebook_size=8, d_codebook=4,
    )).to(device=device, dtype=dt)
    x = torch.randn(2, 5, 8, device=device, dtype=dt, requires_grad=True)
    with torch.autocast(device, dtype=dtype, enabled=amp):
        result = world(img, tokens)
        out = particle(x)
        loss = (result.next_img.float().square().mean() + result.logits.float().square().mean()
                + result.vq_loss + result.duality_loss + out.y.float().square().mean() + out.vq_loss)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(img.grad).all() and torch.isfinite(x.grad).all()
    for module in [world, particle]:
        for key, parameter in module.named_parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all(), key
