"""Formal-to-numerical regression tests for CompositionalSynergyOperator.

Verifies every mathematical invariant proved in:
- ``ExactRemediationsVerification.lean``
- ``AdvancedMathToolsAnalysis.lean``
- ``CompositionalSynergyVerification.lean``
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    CompositionalSynergyConfig,
    anneal_mollifier_beta,
    birkhoff_b3_matrix_np,
    butterfly_cascade_apply_np,
    butterfly_cascade_matrix_np,
    compositional_synergy_stack_np,
    disarm_antithetic_grad_np,
    doubly_stochastic_error_np,
    fast_sigmoid_mollifier_np,
    kraus_channel_apply_np,
    krylov_expm_apply_np,
    lindblad_dephasing_np,
    low_rank_expm_apply_np,
    mcwf_single_step_np,
    stiefel_kraus_operators_np,
    stinespring_cnot_apply_np,
    unistochastic_matrix_np,
    yoshida_4th_order_weights,
    yoshida_split_step_np,
)


def test_stage1_yoshida_and_low_rank_expm_exactness() -> None:
    """Verify Yoshida 4th-order weights, unitarity, and low-rank exact group law."""
    rng = np.random.default_rng(42)
    w1, w0 = yoshida_4th_order_weights()
    assert abs(2.0 * w1 + w0 - 1.0) < 1e-14
    assert abs(2.0 * (w1**3) + (w0**3)) < 1e-14
    assert w0 < 0.0

    # Yoshida 4th-order unitarity and O(dt^4) scaling vs exact exp(-i dt (T + V)).
    n_pos, dim = 8, 6
    psi = rng.normal(size=(n_pos, dim)) + 1j * rng.normal(size=(n_pos, dim))
    k_kin = rng.uniform(0.1, 1.5, size=(n_pos, dim))
    v_pot = rng.uniform(-1.0, 1.0, size=(n_pos, dim))
    out_y = yoshida_split_step_np(psi, k_kin, v_pot, dt=0.2)
    assert abs(np.sum(np.abs(out_y) ** 2) - np.sum(np.abs(psi) ** 2)) < 1e-12

    # Verify O(dt^4) error order on a 1D column against exact exp(-i dt (T + V)).
    fft_mat = np.fft.fft(np.eye(n_pos), axis=0, norm="ortho")
    t_mat = fft_mat.conj().T @ np.diag(k_kin[:, 0]) @ fft_mat
    v_mat = np.diag(v_pot[:, 0])
    h_joint = t_mat + v_mat
    psi0 = psi[:, 0]
    errs = []
    for dt in (0.1, 0.05):
        exact = expm(-1.0j * dt * h_joint) @ psi0
        approx = yoshida_split_step_np(
            psi0[:, None],
            k_kin[:, :1],
            v_pot[:, :1],
            dt=dt,
        )[:, 0]
        errs.append(float(np.linalg.norm(approx - exact)))
    order = math.log2(errs[0] / errs[1])
    assert order > 3.8, f"Expected 4th-order Yoshida scaling, got order={order:.2f}"

    # Low-rank exact exp: matches dense expm and group law U(t1+t2)=U(t1)U(t2).
    q_raw = rng.normal(size=(16, 4)) + 1j * rng.normal(size=(16, 4))
    m_raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q_orth, _ = np.linalg.qr(q_raw, mode="reduced")
    m_herm = 0.5 * (m_raw + m_raw.conj().T)
    h_lr = q_orth @ m_herm @ q_orth.conj().T
    vec = rng.normal(size=(5, 16)) + 1j * rng.normal(size=(5, 16))

    t1, t2 = 0.3, 0.45
    u_sum = low_rank_expm_apply_np(vec, q_raw, m_raw, t1 + t2)
    u_comp = low_rank_expm_apply_np(
        low_rank_expm_apply_np(vec, q_raw, m_raw, t2),
        q_raw,
        m_raw,
        t1,
    )
    u_dense = vec @ expm(-1.0j * (t1 + t2) * h_lr).T
    assert float(np.max(np.abs(u_sum - u_comp))) < 1e-13
    assert float(np.max(np.abs(u_sum - u_dense))) < 1e-13

    # Lanczos Krylov exactness on invariant subspace.
    h_small = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
    h_small = 0.5 * (h_small + h_small.conj().T)
    v_small = rng.normal(size=(10,)) + 1j * rng.normal(size=(10,))
    k_out = krylov_expm_apply_np(lambda x: h_small @ x, v_small, dt=0.4, krylov_dim=10)
    k_exact = expm(-1.0j * 0.4 * h_small) @ v_small
    assert float(np.linalg.norm(k_out - k_exact)) < 1e-12


def test_stage2_multiscale_birkhoff_butterfly_and_unistochastic() -> None:
    """Verify zero-iter B_3, Butterfly cascade, and unistochastic contraction."""
    rng = np.random.default_rng(7)
    b3_mat = birkhoff_b3_matrix_np(rng.normal(size=(6,)))
    assert doubly_stochastic_error_np(b3_mat) < 1e-14

    dim = 16
    logits = rng.normal(size=(4, dim // 2))
    but_mat = butterfly_cascade_matrix_np(dim, logits)
    assert doubly_stochastic_error_np(but_mat) < 1e-14

    # Matrix-free butterfly matches explicit matrix product & contracts l^2.
    x = rng.normal(size=(7, dim))
    y_mat = x @ but_mat.T
    y_free = butterfly_cascade_apply_np(x, logits)
    assert float(np.max(np.abs(y_mat - y_free))) < 1e-13
    assert float(np.sum(y_free**2)) <= float(np.sum(x**2)) + 1e-12

    # Unistochastic |U_{ij}|^2 exact double stochasticity.
    raw_u = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    u_mat, _ = np.linalg.qr(raw_u)
    uni_mat = unistochastic_matrix_np(u_mat)
    assert doubly_stochastic_error_np(uni_mat) < 1e-14


def test_stage3_kraus_mcwf_lindblad_stinespring_and_ordering_guard() -> None:
    """Verify Stiefel Kraus CPTP, MCWF ensemble, Lindblad, and Stinespring."""
    rng = np.random.default_rng(123)
    dim, r_k = 6, 3
    raw_k = rng.normal(size=(r_k, dim, dim)) + 1j * rng.normal(size=(r_k, dim, dim))
    k_ops = stiefel_kraus_operators_np(raw_k)

    # Stiefel condition sum K_k^H K_k = I.
    stiefel_sum = np.sum(np.einsum("kba,kbc->kac", k_ops.conj(), k_ops), axis=0)
    assert float(np.max(np.abs(stiefel_sum - np.eye(dim)))) < 1e-13

    # Deep 20-layer Kraus CPTP preserves PosSemidef and Tr = 1 with zero drift.
    psi = rng.normal(size=(dim,)) + 1j * rng.normal(size=(dim,))
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    for _ in range(20):
        rho = kraus_channel_apply_np(rho, k_ops)
        assert abs(float(np.real(np.trace(rho))) - 1.0) < 1e-12
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))))
        assert min_eig >= -1e-12

    # MCWF ensemble average converges to exact Kraus channel.
    rho_exact = kraus_channel_apply_np(np.outer(psi, psi.conj()), k_ops)
    n_traj = 4000
    rho_mc = np.zeros((dim, dim), dtype=np.complex128)
    for _ in range(n_traj):
        psi_t, _, _ = mcwf_single_step_np(psi, k_ops, rng)
        rho_mc += np.outer(psi_t, psi_t.conj())
    rho_mc /= n_traj
    assert float(np.max(np.abs(rho_mc - rho_exact))) < 0.03

    # Analytical Lindblad dephasing preserves trace and decays off-diagonals;
    # negative dt is strictly rejected (respecting negative_step_dissipation_blowup).
    rho0 = np.outer(psi, psi.conj())
    rho_dep = lindblad_dephasing_np(rho0, gamma=0.5, dt=1.0)
    assert abs(float(np.real(np.trace(rho_dep))) - 1.0) < 1e-13
    assert abs(rho_dep[0, 1]) < abs(rho0[0, 1])
    raised = False
    try:
        lindblad_dephasing_np(rho0, gamma=0.5, dt=-0.1)
    except ValueError:
        raised = True
    assert raised, "Lindblad dephasing must reject negative dt."

    # Stinespring CNOT preserves joint purity = 1 & partial trace = diag(|psi|^2).
    psi_se, rho_s = stinespring_cnot_apply_np(psi)
    psi_flat = psi_se.reshape(-1)
    purity = float(np.real(np.vdot(psi_flat, psi_flat)) ** 2)
    assert abs(purity - 1.0) < 1e-13
    assert float(np.max(np.abs(rho_s - np.diag(np.abs(psi) ** 2)))) < 1e-14


def test_stage4_mollifier_exact_derivative_and_disarm_unbiasedness() -> None:
    """Verify exact classical derivative (including u = 0) and DisARM unbiasedness."""
    beta = 5.0
    u_smooth = np.array([-2.0, -0.3, 0.3, 2.0], dtype=np.float64)
    _, exact_d = fast_sigmoid_mollifier_np(u_smooth, beta)
    eps = 1e-6
    p_plus, _ = fast_sigmoid_mollifier_np(u_smooth + eps, beta)
    p_minus, _ = fast_sigmoid_mollifier_np(u_smooth - eps, beta)
    fd_d = (p_plus - p_minus) / (2.0 * eps)
    assert float(np.max(np.abs(exact_d - fd_d))) < 1e-9

    # Bilateral derivative at u = 0 (C^1 with F'' sign flip across 0).
    _, exact_d0 = fast_sigmoid_mollifier_np(np.array([0.0]), beta)
    eps0 = 1e-8
    p0_p, _ = fast_sigmoid_mollifier_np(np.array([eps0]), beta)
    p0_m, _ = fast_sigmoid_mollifier_np(np.array([-eps0]), beta)
    fd_d0 = (p0_p - p0_m) / (2.0 * eps0)
    assert float(np.abs(exact_d0[0] - fd_d0[0])) < 1e-6

    # DisARM unbiasedness: L(b) = w^T b => d/dz E[L(b)] = w * F_beta'(z).
    rng = np.random.default_rng(99)
    logits = np.array([-0.7, 0.1, 0.8], dtype=np.float64)
    weights = np.array([1.5, -2.0, 0.9], dtype=np.float64)
    _, dprob_dz = fast_sigmoid_mollifier_np(logits, beta=3.0)
    exact_grad = weights * dprob_dz

    est_grad = disarm_antithetic_grad_np(
        logits=logits,
        beta=3.0,
        loss_fn=lambda b: float(np.dot(weights, b)),
        rng=rng,
        num_samples=4000,
    )
    assert float(np.max(np.abs(est_grad - exact_grad))) < 0.03
    assert anneal_mollifier_beta(0, 100, 2.0, 64.0) == 2.0
    assert abs(anneal_mollifier_beta(100, 100, 2.0, 64.0) - 64.0) < 1e-12


def test_end_to_end_deep_16_layer_compositional_synergy_stack() -> None:
    """Verify 16-layer stack keeps unitary drift ~0, DS err ~0, and l^2 bound."""
    rng = np.random.default_rng(2026)
    seq_len, dim, rank, r_k = 12, 16, 4, 2
    num_stages = 4
    cfg = CompositionalSynergyConfig(
        embed_dim=dim,
        low_rank=rank,
        dt=0.2,
        kraus_rank=r_k,
        dissipation_mode="kraus",
        mollifier_beta=4.0,
    )
    psi0 = rng.normal(size=(seq_len, dim)) + 1j * rng.normal(size=(seq_len, dim))
    e0 = float(np.sum(np.abs(psi0) ** 2))

    layer_params = [
        {
            "k_kinetic": rng.uniform(0.1, 1.0, size=(seq_len, dim)),
            "v_potential": rng.uniform(-0.5, 0.5, size=(seq_len, dim)),
            "q_raw": rng.normal(size=(dim, rank)) + 1j * rng.normal(size=(dim, rank)),
            "m_raw": rng.normal(size=(rank, rank)) + 1j * rng.normal(size=(rank, rank)),
            "b3_logits": rng.normal(size=(6,)),
            "butterfly_logits": rng.normal(size=(num_stages, dim // 2)),
            "kraus_raw": (
                rng.normal(size=(r_k, dim, dim)) + 1j * rng.normal(size=(r_k, dim, dim))
            ),
        }
        for _ in range(16)
    ]

    final_state, outputs = compositional_synergy_stack_np(
        psi0, layer_params, cfg, rng=rng,
    )
    e_final = float(np.sum(np.abs(final_state) ** 2))
    assert e_final <= e0 + 1e-10
    for out in outputs:
        assert out.unitary_energy_drift < 1e-12
        assert out.doubly_stochastic_error < 1e-13
        assert out.energy_ratio <= 1.0 + 1e-10
        assert out.density_trace is not None and abs(out.density_trace - 1.0) < 1e-12
        assert out.density_min_eig is not None and out.density_min_eig >= -1e-12


def main() -> None:
    """Run all five formal-to-numerical compositional synergy regression tests."""
    tests = [
        (
            "Stage 1: Yoshida 4th-order + Low-Rank Exp + Krylov",
            test_stage1_yoshida_and_low_rank_expm_exactness,
        ),
        (
            "Stage 2: Zero-iter B3 + Butterfly + Unistochastic",
            test_stage2_multiscale_birkhoff_butterfly_and_unistochastic,
        ),
        (
            "Stage 3: Stiefel Kraus + MCWF + Lindblad + Stinespring",
            test_stage3_kraus_mcwf_lindblad_stinespring_and_ordering_guard,
        ),
        (
            "Stage 4: Mollifier exact deriv + DisARM unbiasedness",
            test_stage4_mollifier_exact_derivative_and_disarm_unbiasedness,
        ),
        (
            "End-to-End: 16-layer deep compositional synergy stack",
            test_end_to_end_deep_16_layer_compositional_synergy_stack,
        ),
    ]
    for name, fn in tests:
        fn()
        print(f"  PASS  {name}")
    print(f"All {len(tests)}/{len(tests)} compositional synergy formal tests passed.")


if __name__ == "__main__":
    main()
