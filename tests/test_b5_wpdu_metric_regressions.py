"""B5 WPDU 损失、组合计算与度量诊断回归。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    compositional_synergy_operator as synergy,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    cross_modal_semigroup as cross_modal,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    hybrid_interleaved_operator as interleaved,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    riemannian_msa_diagnostics as riemann,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    schrodinger_wpdu_operators as wpdu,
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("channels", [255, 256])
def test_issue_054_half_precision_256_channel_loss_is_finite(dtype, channels: int) -> None:
    torch.manual_seed(0)
    base = torch.randn(1, 4, 1, 2, dtype=torch.float32)
    ref_x = base.expand(1, 4, channels, 2).contiguous()
    ref_loss, ref_metrics = wpdu.wave_particle_duality_loss(ref_x, complex_format="real_imag")

    psi = ref_x.to(dtype).detach().requires_grad_(True)
    loss, metrics = wpdu.wave_particle_duality_loss(psi, complex_format="real_imag")

    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in metrics.values())
    atol = 1e-3 if dtype == torch.float16 else 1e-2
    torch.testing.assert_close(loss.float(), ref_loss, rtol=0.0, atol=atol)
    torch.testing.assert_close(metrics["V2_plus_D2"].float(), ref_metrics["V2_plus_D2"], rtol=0.0, atol=atol)
    loss.backward()
    assert psi.grad is not None and torch.isfinite(psi.grad).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("complex_format", ["complex", "real_imag"])
def test_issue_055_zero_wave_backward_is_finite(device: str, dtype, complex_format: str) -> None:
    if complex_format == "complex":
        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        psi = torch.zeros(1, 4, 8, dtype=complex_dtype, device=device, requires_grad=True)
    else:
        psi = torch.zeros(1, 4, 8, 2, dtype=dtype, device=device, requires_grad=True)

    loss, _ = wpdu.wave_particle_duality_loss(psi, complex_format=complex_format)
    loss.backward()
    assert psi.grad is not None
    assert torch.isfinite(psi.grad).all()


def test_issue_056_invalid_sinkhorn_parameters_are_rejected() -> None:
    logits = torch.zeros(3, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="logit_bound|positive"):
        wpdu.sinkhorn_doubly_stochastic(logits, logit_bound=0.0)
    with pytest.raises(ValueError, match="n_iters|positive"):
        wpdu.sinkhorn_doubly_stochastic(logits, n_iters=0)


def test_issue_058_mcwf_preserves_tiny_nonzero_input() -> None:
    psi = np.array([1e-20 + 0.0j], dtype=np.complex128)
    kraus = np.eye(1, dtype=np.complex128)[None]
    out, _, _ = synergy.mcwf_single_step_np(
        psi,
        kraus,
        np.random.default_rng(0),
    )
    assert np.isfinite(out).all()
    assert float(np.linalg.norm(out)) == pytest.approx(1e-20, rel=1e-12)


def test_issue_062_integer_butterfly_input_is_promoted() -> None:
    out = synergy.butterfly_cascade_apply_np(
        np.array([1, 0], dtype=np.int64),
        np.zeros((1, 1), dtype=np.float64),
    )
    np.testing.assert_allclose(out, np.array([0.5, 0.5]))


def test_issue_063_metric_scale_invariance() -> None:
    eye = np.eye(2, dtype=np.float64)
    distance, rank, mismatch = riemann.common_subspace_spectral_ratio_np(eye, 1e-12 * eye)
    assert distance == pytest.approx(0.0, abs=1e-12)
    assert rank == 2
    assert mismatch == 0


def test_issue_064_independent_metric_is_rejected() -> None:
    indefinite = np.diag([1.0, -1.0])
    with pytest.raises(ValueError, match="positive|semi-definite|PSD"):
        riemann.common_subspace_spectral_ratio_np(indefinite, indefinite)


def test_issue_065_zero_rank_tolerance_is_rejected() -> None:
    with pytest.raises(ValueError, match="rank_tol|positive"):
        cross_modal.CrossModalSemigroupConfig(shared_dim=2, rank_tol=0.0)


def test_issue_066_invalid_msa_weights_are_rejected() -> None:
    prob_fn = lambda p: 1.0 / (1.0 + np.exp(-p))
    points = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    for weights in (np.array([np.nan, 1.0]), np.array([np.inf, 1.0])):
        with pytest.raises(ValueError, match="weights|finite"):
            riemann.snn_fisher_rao_msa_np(prob_fn, prob_fn, points, weights=weights)
    with pytest.raises(ValueError, match="points|non-empty"):
        riemann.snn_fisher_rao_msa_np(prob_fn, prob_fn, np.empty((0, 2)))


@pytest.mark.parametrize(
    "block_type",
    [
        synergy.CompositionalSynergyBlock,
        interleaved.HybridInterleavedBlock,
    ],
)
def test_issue_067_real_imag_interface_requires_two_components(block_type) -> None:
    if block_type is synergy.CompositionalSynergyBlock:
        config = synergy.CompositionalSynergyConfig(embed_dim=4, interface="real_imag")
    else:
        config = interleaved.HybridInterleavedConfig(embed_dim=4, interface="real_imag")
    block = block_type(config)
    x = torch.randn(1, 2, 4, 3)

    with pytest.raises(ValueError, match="last|2|component|real_imag"):
        block(x)
