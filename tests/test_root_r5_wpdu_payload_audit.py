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
    if amp and device == "cpu" and dtype == torch.float16:
        pytest.skip("CPU 自动混合精度仅检查 BF16")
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
