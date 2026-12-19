"""Formal-to-numerical regression tests for Riemannian MSA & Theoretical Remedies.

Verifies theorems from ``RiemannianMSAGeometry.lean``,
``RiemannianMSAOriAxioms.lean``, and ``RiemannianMSAThryRemedies.lean``:
1. Spectral ratio bounds, separation, symmetry, conformal invariance, and
   triangle inequality on SPD triples.
2. Pullback metric exact isometry invariance under unitary/orthogonal Stage 1
   operators and coordinate reparametrization.
3. Global weighted MSA pseudodistance properties over sampled manifold points.
4. Uniform SNN silent-regime decay conformal invariance (``d_MSA = 0``) vs.
   anisotropic warping exact detection (``d_SR = 1 - a / b > 0``).
5. Remedy #1: Zero-ridge common-support subspace projection preserves exact
   conformal invariance even on rank-deficient PSD metrics (contrasting with
   fixed ridge failure).
6. Remedy #2: Graph-embedded input-time pullback metric remains strictly SPD
   at exact LNN equilibrium attractors (``dh/dt = 0``), and input-driven LNN
   pullback sensitivity converges to ``f / (1/tau + f) > 0``.
7. Remedy #3: SNN Bernoulli Fisher–Rao metric is strictly SPD and matches
   exact threshold information ``G_FR(0) = beta^2``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    MSADiagnosticConfig,
    common_subspace_spectral_ratio_np,
    compare_snn_lnn_geometry_np,
    fast_sigmoid_mollifier_np,
    graph_input_time_pullback_metric_np,
    input_time_pullback_metric_np,
    liquid_attractor_np,
    liquid_exact_step_np,
    low_rank_expm_apply_np,
    metric_similarity_analysis_np,
    pullback_metric_from_jacobian_np,
    snn_bernoulli_fisher_rao_metric_np,
    snn_fisher_rao_msa_np,
    spectral_ratio_distance_np,
    spectral_ratio_similarity_np,
)


def _random_spd(rng: np.random.Generator, dim: int) -> np.ndarray:
    a = rng.normal(size=(dim, dim))
    return a.T @ a + 0.5 * np.eye(dim)


def test_spectral_ratio_pseudodistance_axioms() -> None:
    """Verify bounds, separation, symmetry, conformal invariance & triangle."""
    rng = np.random.default_rng(101)
    for _ in range(15):
        g1 = _random_spd(rng, 5)
        g2 = _random_spd(rng, 5)
        g3 = _random_spd(rng, 5)

        d12, lmin, lmax = spectral_ratio_distance_np(g1, g2)
        d21, _, _ = spectral_ratio_distance_np(g2, g1)
        d23, _, _ = spectral_ratio_distance_np(g2, g3)
        d13, _, _ = spectral_ratio_distance_np(g1, g3)

        assert 0.0 <= d12 < 1.0
        assert abs(d12 - (1.0 - np.sqrt(lmin / lmax))) < 1e-13
        assert abs(d12 - d21) < 1e-13
        assert d13 <= d12 + d23 + 1e-12

        d_scaled, _, _ = spectral_ratio_distance_np(3.7 * g1, 0.4 * g2)
        assert abs(d_scaled - d12) < 1e-13

        d_same, _, _ = spectral_ratio_distance_np(g1, 2.5 * g1)
        assert d_same < 1e-13
        assert abs(spectral_ratio_similarity_np(g1, 2.5 * g1) - 1.0) < 1e-13


def test_unitary_isometry_and_coordinate_invariance() -> None:
    """Verify exact complex unitary Stage 1 isometry & coordinate invariance."""
    rng = np.random.default_rng(202)
    dim = 6
    raw_u = rng.normal(size=(dim, 3)) + 1j * rng.normal(size=(dim, 3))
    u_basis, _ = np.linalg.qr(raw_u)
    m_herm = np.diag([0.7, -1.2, 0.4]).astype(np.complex128)

    def _base_map(p: np.ndarray) -> np.ndarray:
        return np.sin(p) + 0.5 * p

    def _unitary_post_map(p: np.ndarray) -> np.ndarray:
        psi = _base_map(p).astype(np.complex128)
        return low_rank_expm_apply_np(psi, u_basis, m_herm, dt=0.45)

    pts = rng.uniform(-1.0, 1.0, size=(8, dim))
    res = metric_similarity_analysis_np(
        _base_map,
        _unitary_post_map,
        pts,
        cfg=MSADiagnosticConfig(fd_eps=1e-5, spd_ridge=0.0),
    )
    assert res.msa_distance < 1e-8
    assert res.msa_similarity > 1.0 - 1e-8

    g1 = _random_spd(rng, dim)
    g2 = _random_spd(rng, dim)
    t_mat = rng.normal(size=(dim, dim)) + 2.0 * np.eye(dim)
    d_orig, _, _ = spectral_ratio_distance_np(g1, g2)
    d_coord, _, _ = spectral_ratio_distance_np(
        t_mat.T @ g1 @ t_mat,
        t_mat.T @ g2 @ t_mat,
    )
    assert abs(d_orig - d_coord) < 1e-12


def test_global_weighted_msa_pseudodistance() -> None:
    """Verify weighted global MSA symmetry and triangle inequality."""
    rng = np.random.default_rng(303)
    pts = rng.uniform(-0.8, 0.8, size=(10, 4))
    weights = rng.uniform(0.5, 2.0, size=(10,))
    w1 = rng.normal(size=(4, 6))
    w2 = rng.normal(size=(4, 6))
    w3 = rng.normal(size=(4, 6))

    def _f1(p: np.ndarray) -> np.ndarray:
        return np.tanh(p @ w1) + 0.3 * (p @ w1)

    def _f2(p: np.ndarray) -> np.ndarray:
        return np.sin(p @ w2) + 0.5 * (p @ w2)

    def _f3(p: np.ndarray) -> np.ndarray:
        return np.tanh(0.8 * (p @ w3)) + 0.4 * (p @ w1)

    cfg = MSADiagnosticConfig(fd_eps=1e-5, spd_ridge=0.0)
    r12 = metric_similarity_analysis_np(_f1, _f2, pts, weights=weights, cfg=cfg)
    r21 = metric_similarity_analysis_np(_f2, _f1, pts, weights=weights, cfg=cfg)
    r23 = metric_similarity_analysis_np(_f2, _f3, pts, weights=weights, cfg=cfg)
    r13 = metric_similarity_analysis_np(_f1, _f3, pts, weights=weights, cfg=cfg)

    assert 0.0 <= r12.msa_distance <= 1.0
    assert abs(r12.msa_distance - r21.msa_distance) < 1e-12
    assert r13.msa_distance <= r12.msa_distance + r23.msa_distance + 1e-11


def test_silent_conformal_invariance_and_anisotropic_detection() -> None:
    """Verify uniform silent decay d=0 vs. anisotropic warping d=1-a/b."""
    a, b = 0.35, 0.85
    g_id = pullback_metric_from_jacobian_np(np.eye(2))
    g_aniso = pullback_metric_from_jacobian_np(np.diag([a, b]))
    d_aniso, _, _ = spectral_ratio_distance_np(g_aniso, g_id)
    assert abs(d_aniso - (1.0 - a / b)) < 1e-13

    rng = np.random.default_rng(404)
    dim = 6
    pts = rng.uniform(-0.8, 0.8, size=(8, dim))
    tau_aniso = np.linspace(0.3, 3.0, dim)
    w_cond = rng.normal(size=(dim, dim)) * 0.4
    w_pot = rng.normal(size=(dim, dim)) * 0.4

    report = compare_snn_lnn_geometry_np(
        points=pts,
        tau_uniform=1.2,
        tau_aniso=tau_aniso,
        w_cond=w_cond,
        w_pot=w_pot,
        dt=0.4,
        box_radius=1.0,
    )
    assert report["silent_uniform_msa_dist"] < 1e-9
    expected_aniso = 1.0 - np.exp(-0.4 / 0.3) / np.exp(-0.4 / 3.0)
    assert abs(report["silent_aniso_msa_dist"] - expected_aniso) < 1e-6
    assert 0.0 < report["lnn_vs_hybrid_msa_dist"] < 1.0


def test_remedy1_zero_ridge_common_subspace_conformal_invariance() -> None:
    """Verify Remedy #1: zero-ridge common-support projection vs. ridge bias."""
    # Rank-2 anisotropic PSD metric embedded in R^4.
    g_psd = np.diag([1.0, 9.0, 0.0, 0.0])
    c_scale = 4.0

    # Fixed ridge breaks conformal invariance (OriAxioms Theorem 4).
    d_ridge, _, _ = spectral_ratio_distance_np(c_scale * g_psd, g_psd, ridge=0.1)
    assert d_ridge > 1e-2

    # Zero-ridge common-support subspace projection restores exact d_SR = 0.
    d_sub, common_r, mismatch = common_subspace_spectral_ratio_np(
        c_scale * g_psd,
        g_psd,
    )
    assert common_r == 2
    assert mismatch == 0
    assert d_sub < 1e-14


def test_remedy2_graph_time_pullback_at_attractor_and_input_drive() -> None:
    """Verify Remedy #2: graph-embedded SPD at attractor & non-vanishing drive."""
    dim = 4
    tau = np.array([0.8, 1.2, 1.6, 2.0], dtype=np.float64)
    f_cond = np.array([0.5, 1.0, 1.5, 0.8], dtype=np.float64)
    pot_a = np.array([0.4, -0.5, 0.6, -0.3], dtype=np.float64)
    h_star = liquid_attractor_np(tau, f_cond, pot_a)

    def _dyn_at_eq(p: np.ndarray, t: float) -> np.ndarray:
        return liquid_exact_step_np(p, tau, f_cond, pot_a, dt=t)

    # Raw input-time pullback at equilibrium h_star has G_tt = 0 (singular!).
    g_raw = input_time_pullback_metric_np(_dyn_at_eq, h_star, time_t=0.5, ridge=0.0)
    assert abs(float(g_raw[-1, -1])) < 1e-14
    assert float(np.min(np.linalg.eigvalsh(g_raw))) < 1e-12

    # Graph-embedded input-time pullback is strictly SPD with zero ridge!
    g_graph = graph_input_time_pullback_metric_np(
        _dyn_at_eq,
        h_star,
        time_t=0.5,
        time_anchor_alpha=1.0,
    )
    assert float(np.min(np.linalg.eigvalsh(g_graph))) > 1e-3
    assert abs(float(g_graph[-1, -1]) - 1.0) < 1e-12

    # Input-driven sensitivity w.r.t. A converges to f / (1/tau + f) > 0.
    def _drive_map(a_vec: np.ndarray) -> np.ndarray:
        return liquid_exact_step_np(np.zeros(dim), tau, f_cond, a_vec, dt=40.0)

    g_drive = pullback_metric_from_jacobian_np(
        np.diag(f_cond / ((1.0 / tau) + f_cond)),
        ridge=0.0,
    )
    g_drive_num = pullback_metric_from_jacobian_np(
        np.diag(
            [
                float((_drive_map(pot_a + 1e-5 * np.eye(dim)[i])[i]
                       - _drive_map(pot_a - 1e-5 * np.eye(dim)[i])[i]) / 2e-5)
                for i in range(dim)
            ],
        ),
        ridge=0.0,
    )
    d_drv, _, _ = spectral_ratio_distance_np(g_drive, g_drive_num, ridge=0.0)
    assert d_drv < 1e-7


def test_remedy3_snn_bernoulli_fisher_rao_statistical_manifold() -> None:
    """Verify Remedy #3: Bernoulli Fisher-Rao SPD & exact beta^2 at threshold."""
    beta = 5.0

    def _prob_1d(u: np.ndarray) -> np.ndarray:
        probs, _ = fast_sigmoid_mollifier_np(u, beta)
        return probs

    g_fr_0 = snn_bernoulli_fisher_rao_metric_np(_prob_1d, np.array([0.0]), eps=1e-7)
    assert abs(float(g_fr_0[0, 0]) - beta**2) < 1e-4

    # Compare two multi-channel SNN firing models on their statistical manifolds.
    rng = np.random.default_rng(505)
    pts = rng.uniform(-0.6, 0.6, size=(8, 4))
    w1 = np.eye(4) + 0.2 * rng.normal(size=(4, 4))
    w2 = np.diag([1.0, 2.0, 0.6, 1.5]) @ w1

    def _snn1(u: np.ndarray) -> np.ndarray:
        probs, _ = fast_sigmoid_mollifier_np(u @ w1, beta=4.0)
        return probs

    def _snn2(u: np.ndarray) -> np.ndarray:
        probs, _ = fast_sigmoid_mollifier_np(u @ w2, beta=6.0)
        return probs

    res_same = snn_fisher_rao_msa_np(_snn1, _snn1, pts)
    res_diff = snn_fisher_rao_msa_np(_snn1, _snn2, pts)
    assert res_same.msa_distance < 1e-12
    assert 0.0 < res_diff.msa_distance < 1.0


def main() -> None:
    """Run all seven Riemannian MSA & theoretical remedy regression tests."""
    tests = [
        (
            "Spectral Ratio bounds, symmetry, conformal invariance & triangle",
            test_spectral_ratio_pseudodistance_axioms,
        ),
        (
            "Complex unitary Stage 1 isometry & coordinate invariance",
            test_unitary_isometry_and_coordinate_invariance,
        ),
        (
            "Global weighted MSA pseudodistance",
            test_global_weighted_msa_pseudodistance,
        ),
        (
            "Silent conformal invariance vs. anisotropic SNN-LNN warping",
            test_silent_conformal_invariance_and_anisotropic_detection,
        ),
        (
            "Remedy #1: Zero-ridge common-support subspace conformal invariance",
            test_remedy1_zero_ridge_common_subspace_conformal_invariance,
        ),
        (
            "Remedy #2: Graph-embedded SPD at LNN attractor & non-vanishing drive",
            test_remedy2_graph_time_pullback_at_attractor_and_input_drive,
        ),
        (
            "Remedy #3: SNN Bernoulli Fisher-Rao statistical manifold MSA",
            test_remedy3_snn_bernoulli_fisher_rao_statistical_manifold,
        ),
    ]
    for name, fn in tests:
        fn()
        print(f"  PASS  {name}")
    print(f"All {len(tests)}/{len(tests)} Riemannian MSA & remedy tests passed.")


if __name__ == "__main__":
    main()
