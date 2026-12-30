"""Regression tests for Audit 123 Group E (#68-#71, #72-wpdu, #73-#84)."""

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

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    compositional_synergy_operator as synergy,
    cross_modal_semigroup as cross_modal,
    hybrid_interleaved_operator as interleaved,
    riemannian_msa_diagnostics as riemann,
    schrodinger_wpdu_operators as wpdu,
    snn_lnn_hybrid_operator as snn_lnn,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Item 68: Zero wave norm_drift backward must stay finite
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("complex_format", ["complex", "real_imag"])
@pytest.mark.parametrize("layout_shape", [(2, 5, 4), (2, 3, 3, 4)])
def test_item_068_zero_wave_norm_drift_backward_is_finite(
    device: str, complex_format: str, layout_shape: tuple[int, ...]
) -> None:
    cfg = wpdu.UnitarySchrodingerConfig(d_model=4, n_steps=2, complex_format=complex_format)
    op = wpdu.UnitarySchrodingerOperator(cfg).to(device)
    if complex_format == "complex":
        psi = torch.zeros(*layout_shape, dtype=torch.complex64, device=device, requires_grad=True)
    else:
        psi = torch.zeros(*layout_shape, 2, dtype=torch.float32, device=device, requires_grad=True)

    out = op(psi)
    assert out.norm_drift.item() == 0.0
    (out.norm_drift + out.psi.abs().sum()).backward()
    assert psi.grad is not None and torch.isfinite(psi.grad).all()
    for p in op.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# Item 69: real_imag fp16 / bf16 paths work without complex/solve errors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout_shape", [(2, 5, 4), (2, 3, 5, 4)])
def test_item_069_real_imag_half_and_bf16_forward_backward(
    device: str, dtype: torch.dtype, layout_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(69)
    cfg = wpdu.UnitarySchrodingerConfig(d_model=4, n_steps=2, complex_format="real_imag")
    op = wpdu.UnitarySchrodingerOperator(cfg).to(device=device, dtype=dtype)
    psi = torch.randn(*layout_shape, 2, device=device, dtype=dtype, requires_grad=True)
    ctx = torch.randn(*layout_shape, device=device, dtype=dtype)

    out = op(psi, potential_ctx=ctx)
    assert out.psi.dtype == dtype
    assert torch.isfinite(out.psi).all()
    assert torch.isfinite(out.norm_drift)
    norm_scale = max(float(psi.detach().float().norm().item()), 1.0)
    assert float(out.norm_drift.item()) / norm_scale < (2e-2 if dtype == torch.bfloat16 else 5e-3)

    (out.psi.float().square().mean() + out.norm_drift.float()).backward()
    assert psi.grad is not None and torch.isfinite(psi.grad).all()


# ---------------------------------------------------------------------------
# Item 70: real_imag requires trailing dim 2 in split_wave & duality loss
# ---------------------------------------------------------------------------
def test_item_070_real_imag_rejects_non_two_trailing_dim() -> None:
    bad_three = torch.randn(1, 4, 5, 3)
    with pytest.raises(ValueError, match="trailing dim 2|real_imag"):
        wpdu.split_wave(bad_three, "real_imag")
    with pytest.raises(ValueError, match="trailing dim 2|real_imag"):
        wpdu.wave_particle_duality_loss(bad_three, complex_format="real_imag")
    bad_complex = torch.randn(1, 4, 5, 2, dtype=torch.complex64)
    with pytest.raises(ValueError, match="real-valued|real_imag"):
        wpdu.split_wave(bad_complex, "real_imag")


# ---------------------------------------------------------------------------
# Item 71: Sinkhorn does not bias nonzero row/column sums with + eps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("eps", [1e-6, 0.05, 0.2, 5.0])
def test_item_071_sinkhorn_preserves_doubly_stochastic_for_large_eps(eps: float) -> None:
    torch.manual_seed(71)
    logits = torch.randn(4, 3, 3, dtype=torch.float64)
    m = wpdu.sinkhorn_doubly_stochastic(logits, n_iters=50, logit_bound=2.0, eps=eps)
    torch.testing.assert_close(m.sum(dim=-1), torch.ones(4, 3, dtype=torch.float64), atol=1e-10, rtol=0.0)
    torch.testing.assert_close(m.sum(dim=-2), torch.ones(4, 3, dtype=torch.float64), atol=1e-10, rtol=0.0)
    assert (m >= 0.0).all()


# ---------------------------------------------------------------------------
# Item 72 (schrodinger_wpdu part): negative n_steps rejected
# ---------------------------------------------------------------------------
def test_item_072_wpdu_rejects_negative_n_steps() -> None:
    with pytest.raises(ValueError, match="n_steps|non-negative"):
        wpdu.UnitarySchrodingerConfig(d_model=4, n_steps=-1)
    with pytest.raises(ValueError, match="n_steps|non-negative"):
        wpdu.UnitarySchrodingerConfig(d_model=4, n_steps=True)  # type: ignore[arg-type]

    # Mutating cfg.n_steps after construction must also be caught at forward time.
    op = wpdu.UnitarySchrodingerOperator(wpdu.UnitarySchrodingerConfig(d_model=4, n_steps=0))
    psi = torch.randn(1, 4, 4, dtype=torch.complex64)
    out0 = op(psi)
    torch.testing.assert_close(out0.psi, psi)
    op.cfg.n_steps = -2
    with pytest.raises(ValueError, match="n_steps|non-negative"):
        op(psi)


# ---------------------------------------------------------------------------
# Item 73: tiny nonzero wave does not underflow MCWF probs to zero / uniform
# ---------------------------------------------------------------------------
def test_item_073_mcwf_tiny_nonzero_wave_preserves_born_probs() -> None:
    k0 = math.sqrt(0.9) * np.eye(2, dtype=np.complex128)
    k1 = math.sqrt(0.1) * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    kraus = np.stack([k0, k1], axis=0)

    # 1e-200 squared is 1e-400 -> underflows to 0.0 in float64 without peak scaling.
    psi_tiny = np.array([1e-200 + 0.0j, 0.0j], dtype=np.complex128)
    out_np, _, probs = synergy.mcwf_single_step_np(psi_tiny, kraus, np.random.default_rng(73))
    np.testing.assert_allclose(probs, np.array([0.9, 0.1]), atol=1e-12, rtol=0.0)
    assert np.isfinite(out_np).all()
    assert float(np.linalg.norm(out_np)) == pytest.approx(1e-200, rel=1e-12)

    # Torch path: 1e-25 in complex64 -> squared is 1e-50 -> underflows to 0.0 in fp32.
    cfg = synergy.CompositionalSynergyConfig(
        embed_dim=2, low_rank=1, kraus_rank=2, dissipation_mode="mcwf"
    )
    block = synergy.CompositionalSynergyBlock(cfg)
    with torch.no_grad():
        block.stage3_kraus.k_real[0].copy_(torch.tensor(k0.real, dtype=torch.float32))
        block.stage3_kraus.k_real[1].copy_(torch.tensor(k1.real, dtype=torch.float32))
        block.stage3_kraus.k_imag.zero_()

    psi_t = torch.zeros(1, 2000, 2, dtype=torch.complex64)
    psi_t[..., 0] = 1e-25
    psi_t.requires_grad_(True)
    torch.manual_seed(73)
    samples, rho = block._open_channel(psi_t)
    assert rho is None
    assert torch.isfinite(samples).all()
    # Branch 0 preserves channel 0; branch 1 flips to channel 1. True probs = [0.9, 0.1], not [0.5, 0.5].
    frac_ch0 = float((samples[0, :, 0].abs() > samples[0, :, 1].abs()).float().mean().item())
    assert frac_ch0 > 0.85, f"Expected Born prob ~0.9 (not uniform 0.5), got {frac_ch0}"
    torch.testing.assert_close(
        samples.detach().abs().amax(dim=-1),
        psi_t.detach().abs().amax(dim=-1),
        rtol=1e-5,
        atol=0.0,
    )
    (samples.abs().sum()).backward()
    assert psi_t.grad is not None and torch.isfinite(psi_t.grad).all()

    # Exact zero state still returns zero and finite gradients.
    psi_zero = torch.zeros(1, 4, 2, dtype=torch.complex64, requires_grad=True)
    out_z, _ = block._open_channel(psi_zero)
    assert float(out_z.abs().max().item()) == 0.0
    out_z.abs().sum().backward()
    assert psi_zero.grad is not None and torch.isfinite(psi_zero.grad).all()


# ---------------------------------------------------------------------------
# Item 74: tiny nonzero vector density trace matches between NumPy & Torch
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["kraus", "lindblad", "stinespring"])
def test_item_074_tiny_nonzero_density_trace_matches_numpy_and_torch(mode: str) -> None:
    cfg = synergy.CompositionalSynergyConfig(
        embed_dim=2, low_rank=1, kraus_rank=2, dissipation_mode=mode
    )
    block = synergy.CompositionalSynergyBlock(cfg).double()
    u = block.stage1_unitary
    mixer = block.stage2_mixer
    channel = block.stage3_kraus

    # Magnitude 1e-60 is below the old fixed 1e-30 NumPy norm floor.
    x_np = np.full((3, 2), 1e-60 + 0.0j, dtype=np.complex128)
    ref = synergy.compositional_synergy_step_np(
        x_np,
        np.fft.fftfreq(len(x_np))[:, None] ** 2 * u.k_scale.detach().numpy(),
        u.v_pot.detach().numpy(),
        (u.q_real + 1j * u.q_imag).detach().numpy(),
        (u.m_real + 1j * u.m_imag).detach().numpy(),
        mixer.b3_logits.detach().numpy(),
        mixer.butterfly_logits.detach().numpy(),
        (channel.k_real + 1j * channel.k_imag).detach().numpy(),
        cfg,
    )
    out = block(torch.tensor(x_np[None], dtype=torch.complex128))
    assert ref.density_trace == pytest.approx(1.0, abs=1e-12)
    assert out.density_trace == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        out.density_matrix[0].detach().numpy(), ref.density_matrix, atol=1e-12, rtol=0.0
    )

    # Contract 060 preserved: exact zero mean wave still has trace 0.
    zero_mean_np = np.array([[1e-60 + 0j, 0j], [-1e-60 + 0j, 0j]], dtype=np.complex128)
    _, rho_zero = block._open_channel(torch.tensor(zero_mean_np[None], dtype=torch.complex128))
    assert float(rho_zero[0].diagonal().real.sum().item()) == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Item 75: half-precision energy statistics do not overflow for input = 300
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_item_075_snn_lnn_half_precision_energy_no_overflow(dtype: torch.dtype) -> None:
    cfg = snn_lnn.SNNLNNHybridConfig(embed_dim=4)
    block = snn_lnn.SNNLNNHybridBlock(cfg).to(dtype=dtype)
    # 300^2 = 90000 overflows FP16 (max 65504).
    x = torch.full((2, 6, 4), 300.0, dtype=dtype, requires_grad=True)
    out = block(x)
    assert out.output.dtype == dtype
    assert torch.isfinite(out.output).all()
    assert math.isfinite(out.energy_ratio)
    expected_ref = 2 * 6 * 4 * (300.0**2)
    expected_out = float(out.output.detach().float().square().sum().item())
    assert out.energy_ratio == pytest.approx(expected_out / expected_ref, rel=1e-3)
    assert out.energy_ratio > 0.0
    out.output.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------
# Item 76: snn_lnn_hybrid_stack_np uses cfg fields
# ---------------------------------------------------------------------------
def test_item_076_snn_lnn_stack_np_uses_config() -> None:
    rng = np.random.default_rng(76)
    x = rng.normal(size=(6, 4)) * 2.0
    params = [
        {
            "butterfly_logits": rng.normal(size=(2, 2)),
            "snn_contraction": 0.9,
        }
    ]
    # embed_dim mismatch rejected.
    with pytest.raises(ValueError, match="embed_dim"):
        snn_lnn.snn_lnn_hybrid_stack_np(x, params, snn_lnn.SNNLNNHybridConfig(embed_dim=8))

    # box_radius and init_fusion_bias visibly affect simplified stack while contracting l2.
    cfg_small = snn_lnn.SNNLNNHybridConfig(
        embed_dim=4, box_radius=0.2, snn_threshold=0.3, init_fusion_bias=2.0
    )
    cfg_large = snn_lnn.SNNLNNHybridConfig(embed_dim=4, box_radius=5.0, init_fusion_bias=2.0)
    y_small, e_small = snn_lnn.snn_lnn_hybrid_stack_np(x, params, cfg_small)
    y_large, e_large = snn_lnn.snn_lnn_hybrid_stack_np(x, params, cfg_large)
    assert not np.allclose(y_small, y_large)
    assert e_small[-1] <= e_small[0] + 1e-12
    assert e_large[-1] <= e_large[0] + 1e-12

    # Rollout dict path honors dt / hard_event_gate / snn_threshold from cfg.
    r_params = [
        {
            "butterfly_logits": rng.normal(size=(2, 2)),
            "tau": np.full(4, 0.8),
            "w_cond": rng.normal(size=(4, 4)) * 0.2,
            "w_pot": rng.normal(size=(4, 4)) * 0.2,
        }
    ]
    y_dt1, e_dt1 = snn_lnn.snn_lnn_hybrid_stack_np(
        x, r_params, snn_lnn.SNNLNNHybridConfig(embed_dim=4, dt=0.1)
    )
    y_dt2, e_dt2 = snn_lnn.snn_lnn_hybrid_stack_np(
        x, r_params, snn_lnn.SNNLNNHybridConfig(embed_dim=4, dt=0.8)
    )
    assert not np.allclose(y_dt1, y_dt2)
    assert e_dt1[-1] <= e_dt1[0] + 1e-12
    assert e_dt2[-1] <= e_dt2[0] + 1e-12


# ---------------------------------------------------------------------------
# Item 77: InfoState.metric validates symmetry and PSD
# ---------------------------------------------------------------------------
def test_item_077_infostate_rejects_negative_or_asymmetric_metric() -> None:
    state = np.ones(2, dtype=np.float64)
    # Valid PSD (including rank-deficient zero eigenvalue and tiny roundoff noise).
    cross_modal.InfoState(state=state, metric=np.diag([1.0, 0.0]))
    cross_modal.InfoState(state=state, metric=np.diag([1.0, -1e-14]))
    cross_modal.InfoState(state=state, metric=np.zeros((2, 2)))

    # Invalid negative definite, indefinite, tiny negative definite, asymmetric.
    for bad_metric in (
        -np.eye(2),
        np.diag([1.0, -1e-3]),
        -1e-12 * np.eye(2),
        np.array([[1.0, 0.5], [0.0, 1.0]]),
    ):
        with pytest.raises(ValueError, match="positive semi-definite|symmetric"):
            cross_modal.InfoState(state=state, metric=bad_metric)


# ---------------------------------------------------------------------------
# Item 78: NaN private fiber is not swallowed by max(0, NaN)
# ---------------------------------------------------------------------------
def test_item_078_cross_modal_align_loss_rejects_nan_fiber() -> None:
    g = np.eye(2, dtype=np.float64)
    bad_fiber = np.array([1.0, np.nan], dtype=np.float64)
    with pytest.raises(ValueError, match="fiber_a|finite"):
        cross_modal.cross_modal_align_loss_np(g, g, fiber_a=bad_fiber)
    with pytest.raises(ValueError, match="fiber_b|finite"):
        cross_modal.cross_modal_align_loss_np(g, g, fiber_b=bad_fiber)


# ---------------------------------------------------------------------------
# Item 79: hybrid_interleaved_forward_np rejects NaN gamma
# ---------------------------------------------------------------------------
def test_item_079_hybrid_interleaved_rejects_nan_gamma() -> None:
    cfg = interleaved.HybridInterleavedConfig(embed_dim=2, block_size=2, woodbury_rank=1, top_k=1)
    psi = np.ones((2, 2), dtype=np.complex128)
    vf = np.zeros((1, 2, 1), dtype=np.complex128)
    for bad_gamma in (np.array([np.nan, 0.5]), np.array([np.inf, 0.5]), np.array([-0.1, 0.5])):
        with pytest.raises(ValueError, match="gamma|finite"):
            interleaved.hybrid_interleaved_forward_np(psi, vf, psi, psi, psi, bad_gamma, cfg)


# ---------------------------------------------------------------------------
# Item 80: common_subspace_spectral_ratio_np respects rank_tol < 1e-10
# ---------------------------------------------------------------------------
def test_item_080_common_subspace_uses_single_rank_tol() -> None:
    # Second eigenvalue ratio in pencil mu_2 = 5e-11 / (1 + 5e-11) ~ 5e-11 lies in (1e-12, 1e-10).
    g1 = np.diag([1.0, 5e-11])
    g2 = np.diag([1.0, 1.0])
    _, common_rank_fine, mismatch_fine = riemann.common_subspace_spectral_ratio_np(
        g1, g2, rank_tol=1e-12
    )
    assert mismatch_fine == 0
    assert common_rank_fine == 2

    _, common_rank_coarse, _ = riemann.common_subspace_spectral_ratio_np(
        g1, g2, rank_tol=1e-10
    )
    assert common_rank_coarse == 1


# ---------------------------------------------------------------------------
# Item 81: finite weights whose raw sum overflows do not collapse to zeros
# ---------------------------------------------------------------------------
def test_item_081_msa_weights_overflow_safe_normalization() -> None:
    def f1(p: np.ndarray) -> np.ndarray:
        return p

    def f2(p: np.ndarray) -> np.ndarray:
        return np.array([p[0], 4.0 * p[1]])

    pts = np.array([[0.2, 0.3], [0.5, -0.4]], dtype=np.float64)
    huge_w = np.array([1e308, 1e308], dtype=np.float64)
    res_huge = riemann.metric_similarity_analysis_np(f1, f2, pts, weights=huge_w)
    res_unit = riemann.metric_similarity_analysis_np(f1, f2, pts, weights=np.array([1.0, 1.0]))
    assert res_huge.msa_distance == pytest.approx(res_unit.msa_distance, rel=1e-12, abs=1e-12)
    assert res_huge.msa_distance > 0.5
    assert res_huge.msa_similarity < 0.5

    def p1(p: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-p))

    def p2(p: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.array([p[0], 3.0 * p[1]])))

    fr_huge = riemann.snn_fisher_rao_msa_np(p1, p2, pts, weights=huge_w)
    fr_unit = riemann.snn_fisher_rao_msa_np(p1, p2, pts, weights=np.array([1.0, 1.0]))
    assert fr_huge.msa_distance == pytest.approx(fr_unit.msa_distance, rel=1e-12, abs=1e-12)
    assert fr_huge.msa_distance > 0.3


# ---------------------------------------------------------------------------
# Item 82: NaN / Inf rejected in Riemannian MSA config and helper guards
# ---------------------------------------------------------------------------
def test_item_082_riemannian_msa_rejects_nan_and_inf() -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            riemann.MSADiagnosticConfig(fd_eps=bad)
        with pytest.raises(ValueError, match="finite"):
            riemann.MSADiagnosticConfig(spd_ridge=bad)
        with pytest.raises(ValueError, match="finite"):
            riemann.MSADiagnosticConfig(dt_eps=bad)
        with pytest.raises(ValueError, match="finite"):
            riemann.spectral_ratio_distance_np(np.eye(2), np.eye(2), ridge=bad)
        with pytest.raises(ValueError, match="finite"):
            riemann.pullback_metric_from_jacobian_np(np.eye(2), ridge=bad)
        with pytest.raises(ValueError, match="finite"):
            riemann.common_subspace_spectral_ratio_np(np.eye(2), np.eye(2), rank_tol=bad)
        with pytest.raises(ValueError, match="finite"):
            riemann.PullbackMSADiagnostic(spd_ridge=bad)


# ---------------------------------------------------------------------------
# Item 83: PullbackMSADiagnostic handles BF16 inputs cleanly
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_item_083_pullback_msa_diagnostic_supports_bf16(device: str) -> None:
    diag = riemann.PullbackMSADiagnostic(spd_ridge=0.0)
    pts = torch.tensor([[0.2, -0.3], [0.5, 0.4]], device=device, dtype=torch.bfloat16)
    res = diag(lambda x: x, lambda x: x * torch.tensor([1.0, 4.0], device=device, dtype=x.dtype), pts)
    assert math.isfinite(res["msa_distance"])
    assert math.isfinite(res["msa_similarity"])
    assert float(res["msa_distance"]) == pytest.approx(0.75, abs=0.05)


# ---------------------------------------------------------------------------
# Item 84: rank_tol, fiber_floor (cross_modal) and dt_eps (riemannian) wired
# ---------------------------------------------------------------------------
def test_item_084_cross_modal_and_riemannian_unused_config_fields_wired() -> None:
    # cross_modal: rank_tol & fiber_floor wired via config and layer.align_loss
    g1 = np.diag([1.0, 5e-11])
    g2 = np.diag([1.0, 1.0])
    fiber = np.array([1e-2, 0.0], dtype=np.float64)  # energy = 1e-4

    cfg_fine = cross_modal.CrossModalSemigroupConfig(
        shared_dim=2, rank_tol=1e-12, fiber_floor=1e-3
    )
    cfg_coarse = cross_modal.CrossModalSemigroupConfig(
        shared_dim=2, rank_tol=1e-10, fiber_floor=1e-5
    )
    loss_fine = cross_modal.cross_modal_align_loss_np(g1, g2, fiber_a=fiber, config=cfg_fine)
    loss_coarse = cross_modal.cross_modal_align_loss_np(g1, g2, fiber_a=fiber, config=cfg_coarse)
    assert loss_fine["common_rank"] == 2.0
    assert loss_coarse["common_rank"] == 1.0
    assert loss_fine["fiber_collapse_penalty"] == pytest.approx(1e-3 - 1e-4, abs=1e-12)
    assert loss_coarse["fiber_collapse_penalty"] == 0.0

    layer = cross_modal.CrossModalSemigroupLayer(cfg_fine)
    assert layer.align_loss(g1, g2, fiber_a=fiber) == loss_fine

    # riemannian: dt_eps wired into input-time pullback helpers and compare_snn_lnn_geometry_np
    def dyn_fn(p: np.ndarray, t: float) -> np.ndarray:
        return p + t * np.array([1.0, 2.0])

    # cfg.dt_eps > time_t triggers central-difference bound check.
    cfg_bad_dt = riemann.MSADiagnosticConfig(dt_eps=0.5)
    with pytest.raises(ValueError, match="dt_eps"):
        riemann.input_time_pullback_metric_np(dyn_fn, np.zeros(2), time_t=0.2, cfg=cfg_bad_dt)
    with pytest.raises(ValueError, match="dt_eps"):
        riemann.graph_input_time_pullback_metric_np(dyn_fn, np.zeros(2), time_t=0.2, cfg=cfg_bad_dt)

    cfg_ok_dt = riemann.MSADiagnosticConfig(dt_eps=1e-4, spd_ridge=0.0)
    g_it = riemann.input_time_pullback_metric_np(dyn_fn, np.zeros(2), time_t=0.2, cfg=cfg_ok_dt)
    g_git = riemann.graph_input_time_pullback_metric_np(
        dyn_fn, np.zeros(2), time_t=0.2, cfg=cfg_ok_dt
    )
    assert g_it.shape == (3, 3) and g_git.shape == (3, 3)

    pts = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float64)
    with pytest.raises(ValueError, match="dt_eps"):
        riemann.compare_snn_lnn_geometry_np(
            pts,
            tau_uniform=1.0,
            tau_aniso=np.array([0.5, 1.5]),
            w_cond=np.eye(2) * 0.2,
            w_pot=np.eye(2) * 0.2,
            dt=0.2,
            cfg=cfg_bad_dt,
        )
    report = riemann.compare_snn_lnn_geometry_np(
        pts,
        tau_uniform=1.0,
        tau_aniso=np.array([0.5, 1.5]),
        w_cond=np.eye(2) * 0.2,
        w_pot=np.eye(2) * 0.2,
        dt=0.2,
        cfg=cfg_ok_dt,
    )
    assert "lnn_vs_hybrid_input_time_msa_dist" in report
    assert 0.0 <= report["lnn_vs_hybrid_input_time_msa_dist"] <= 1.0


def test_followup_03_complex_format_half_bf16_and_autocast() -> None:
    """complex_format='complex' promotes fp16/bf16 and complex32 safely."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for dt in (torch.float16, torch.bfloat16):
        cfg = wpdu.SchrodingerWPDUConfig(d_model=8, complex_format="complex")
        if dev == "cuda":
            m_amp = wpdu.SchrodingerWPDUBlock(cfg).to(dev)
            x_amp = torch.randn(2, 4, 8, device=dev, dtype=torch.float32, requires_grad=True)
            with torch.autocast("cuda", dtype=dt):
                out_amp = m_amp(x_amp)
            out_amp.y.float().sum().backward()
            assert out_amp.psi.dtype == torch.complex64
            assert torch.isfinite(out_amp.y).all() and torch.isfinite(x_amp.grad).all()

        m_dir = wpdu.SchrodingerWPDUBlock(cfg).to(device=dev, dtype=dt)
        x_dir = torch.randn(2, 4, 8, device=dev, dtype=dt, requires_grad=True)
        out_dir = m_dir(x_dir)
        out_dir.y.float().sum().backward()
        assert out_dir.y.dtype == dt and out_dir.psi.dtype == torch.complex64
        assert torch.isfinite(out_dir.y).all() and torch.isfinite(x_dir.grad).all()

    if dev == "cuda":
        import warnings

        c = wpdu.CayleyUnitaryLinear(4, complex_format="complex").to(dev)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            half = torch.randn(2, 4, device=dev, dtype=torch.float16)
            psi_c32 = torch.complex(half, half)
            out_c32 = c(psi_c32)
            assert out_c32.dtype == torch.complex32
            rot = wpdu._phase_rotate_wave(
                psi_c32.unsqueeze(1),
                torch.zeros(2, 1, 4, device=dev, dtype=torch.float16),
                "complex",
            )
            fk = wpdu._fft_ortho_wave(rot, "complex", "1d")
            fi = wpdu._ifft_ortho_wave(fk, "complex", "1d")
            assert rot.dtype == torch.complex32 and fk.dtype == torch.complex32 and fi.dtype == torch.complex32


def test_followup_11_wpdu_subpackage_exports_all_blocks() -> None:
    """WPDU subpackage __all__ exports all 4 torch block classes."""
    from hybrid_moa_vl_operator_suite import schrodinger_wpdu_operators as pkg

    expected = (
        "CompositionalSynergyBlock",
        "HybridInterleavedBlock",
        "PullbackMSADiagnostic",
        "SNNLNNHybridBlock",
    )
    for name in expected:
        assert name in pkg.__all__
        cls = getattr(pkg, name)
        assert isinstance(cls, type)
