"""Regression tests for the unified cross-modal U -> D -> Phi semigroup protocol."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    InfoState,
    adapt_continuous_field_to_info_state_np,
    adapt_discrete_event_to_info_state_np,
    cross_modal_align_loss_np,
    pullback_metric_from_jacobian_np,
    semigroup_dissipate_np,
    semigroup_evolve_np,
    semigroup_mix_np,
    semigroup_stack_np,
    snn_bernoulli_fisher_rao_metric_np,
)


def _orthonormal_rows(
    rng: np.random.Generator, out_dim: int, in_dim: int
) -> np.ndarray:
    """Construct a matrix with orthonormal rows (shape ``(out_dim, in_dim)``)."""
    mat = rng.standard_normal((in_dim, out_dim))
    q, _ = np.linalg.qr(mat)
    return q.T


def test_boundary_adapters_produce_canonical_info_state() -> None:
    """Continuous 2D fields and discrete 1D events map to matching InfoStates."""
    rng = np.random.default_rng(7)
    d_shared, d_priv = 4, 2
    field_2d = rng.standard_normal((4, 4))
    event_probs = np.clip(rng.uniform(0.05, 0.95, size=(8,)), 1e-6, 1.0 - 1e-6)

    basis_2d = _orthonormal_rows(rng, d_shared + d_priv, 16)
    basis_1d = _orthonormal_rows(rng, d_shared + d_priv, 8)

    s_cont = adapt_continuous_field_to_info_state_np(
        field_2d, basis_2d[:d_shared], basis_2d[d_shared:], dt=0.05
    )
    s_disc = adapt_discrete_event_to_info_state_np(
        event_probs, basis_1d[:d_shared], basis_1d[d_shared:], dt=0.05
    )

    assert s_cont.state.shape == (d_shared,)
    assert s_disc.state.shape == (d_shared,)
    assert s_cont.private_fiber is not None and s_cont.private_fiber.shape == (d_priv,)
    assert s_disc.private_fiber is not None and s_disc.private_fiber.shape == (d_priv,)
    assert s_cont.sym_tag == "2d_translation"
    assert s_disc.sym_tag == "1d_causal"


def test_unitary_evolution_and_negative_dt_guard() -> None:
    """Stage U preserves squared l2 norm and hard-rejects negative time steps."""
    rng = np.random.default_rng(11)
    d_shared = 6
    psi = rng.standard_normal(d_shared) + 1j * rng.standard_normal(d_shared)
    fiber = rng.standard_normal(3)
    state = InfoState(state=psi, private_fiber=fiber, dt=0.1)

    q_raw = rng.standard_normal((d_shared, 2))
    m_raw = rng.standard_normal((2, 2))
    evolved = semigroup_evolve_np(state, q_raw, m_raw, dt=0.1)

    norm_before = float(np.vdot(state.state, state.state).real)
    norm_after = float(np.vdot(evolved.state, evolved.state).real)
    assert np.isclose(norm_before, norm_after, rtol=1e-10, atol=1e-10)
    assert evolved.private_fiber is not None
    assert np.allclose(evolved.private_fiber, fiber)

    for bad_fn in (
        lambda: InfoState(state=psi, dt=-1e-3),
        lambda: semigroup_evolve_np(state, q_raw, m_raw, dt=-0.05),
        lambda: semigroup_dissipate_np(state, gamma=0.2, dt=-0.05),
    ):
        raised = False
        try:
            bad_fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on negative dt"


def test_doubly_stochastic_mixing_contraction_and_fiber_preservation() -> None:
    """Stage D contracts total squared l2 energy while leaving private fibers intact."""
    rng = np.random.default_rng(19)
    d_shared = 6
    sa = InfoState(
        state=rng.standard_normal(d_shared) + 1j * rng.standard_normal(d_shared),
        private_fiber=rng.standard_normal(2),
    )
    sb = InfoState(
        state=rng.standard_normal(d_shared) + 1j * rng.standard_normal(d_shared),
        private_fiber=rng.standard_normal(2),
    )
    mix_logits = np.array([[0.7]])

    ma, mb = semigroup_mix_np(sa, sb, mix_logits)
    e_before = float(
        np.vdot(sa.state, sa.state).real + np.vdot(sb.state, sb.state).real
    )
    e_after = float(
        np.vdot(ma.state, ma.state).real + np.vdot(mb.state, mb.state).real
    )

    assert e_after <= e_before + 1e-12
    assert ma.private_fiber is not None and sa.private_fiber is not None
    assert mb.private_fiber is not None and sb.private_fiber is not None
    assert np.allclose(ma.private_fiber, sa.private_fiber)
    assert np.allclose(mb.private_fiber, sb.private_fiber)


def test_cptp_dissipation_and_depth_k_stability() -> None:
    """16-layer U -> D -> Phi stack is monotonically l2-contractive with Kraus CPTP."""
    rng = np.random.default_rng(23)
    d_shared = 4
    sa = InfoState(
        state=rng.standard_normal(d_shared) + 1j * rng.standard_normal(d_shared),
        private_fiber=rng.standard_normal(2),
        dt=0.05,
    )
    sb = InfoState(
        state=rng.standard_normal(d_shared) + 1j * rng.standard_normal(d_shared),
        private_fiber=rng.standard_normal(2),
        dt=0.05,
    )
    raw_kraus = rng.standard_normal((2, d_shared, d_shared)) + 1j * rng.standard_normal(
        (2, d_shared, d_shared)
    )
    diss = semigroup_dissipate_np(sa, raw_kraus_blocks=raw_kraus, gamma=0.1, dt=0.05)
    assert float(np.vdot(diss.state, diss.state).real) <= float(
        np.vdot(sa.state, sa.state).real
    ) + 1e-10

    q_a, m_a = rng.standard_normal((d_shared, 2)), rng.standard_normal((2, 2))
    q_b, m_b = rng.standard_normal((d_shared, 2)), rng.standard_normal((2, 2))
    mix_logits = np.array([[0.4]])

    _, _, energies = semigroup_stack_np(
        sa,
        sb,
        depth=16,
        q_raw_a=q_a,
        m_raw_a=m_a,
        q_raw_b=q_b,
        m_raw_b=m_b,
        mix_logits=mix_logits,
        gamma=0.05,
        dt=0.05,
    )
    assert len(energies) == 17
    for idx in range(len(energies) - 1):
        assert energies[idx + 1] <= energies[idx] + 1e-10


def test_zero_ridge_conformal_scale_invariance_on_shared_support() -> None:
    """Shared-support d_SR is strictly invariant under independent positive scalings."""
    rng = np.random.default_rng(31)
    j1 = rng.standard_normal((6, 4))
    j2 = j1 @ np.diag([1.0, 2.0, 0.5, 1.5])
    g1 = pullback_metric_from_jacobian_np(j1, ridge=0.0)
    g2 = pullback_metric_from_jacobian_np(j2, ridge=0.0)

    base = cross_modal_align_loss_np(g1, g2)
    scaled = cross_modal_align_loss_np(7.5 * g1, 0.03 * g2)
    assert np.isclose(
        base["d_sr_shared"], scaled["d_sr_shared"], rtol=1e-10, atol=1e-10
    )


def test_dual_modality_toy_shared_core_alignment_and_private_fiber_survival() -> None:
    """Same latent drives a 2D continuous field and 1D discrete event probabilities.

    Verifies that:
    - On the common support, aligning the pullback metric matches the shared
      latent geometry (d_SR -> 0).
    - Private orthogonal fibers remain strictly non-degenerate (zero collapse).
    """
    rng = np.random.default_rng(42)
    d_shared, d_priv = 3, 2
    z0 = np.array([0.4, -0.3, 0.2], dtype=np.float64)

    # Shared latent linear embedding + orthogonal private fiber components
    w_shared_2d = _orthonormal_rows(rng, d_shared, 16)
    w_priv_2d = _orthonormal_rows(rng, d_priv, 16)
    priv_vec_2d = np.array([0.8, -0.6], dtype=np.float64)

    w_shared_1d = _orthonormal_rows(rng, d_shared, 8)
    w_priv_1d = _orthonormal_rows(rng, d_priv, 8)
    priv_vec_1d = np.array([-0.5, 0.7], dtype=np.float64)

    def cont_obs(z: np.ndarray) -> np.ndarray:
        flat = 2.5 * (z @ w_shared_2d) + (priv_vec_2d @ w_priv_2d)
        return flat.reshape(4, 4)

    def disc_probs(z: np.ndarray) -> np.ndarray:
        logits = 1.2 * (z @ w_shared_1d) + (priv_vec_1d @ w_priv_1d)
        return 1.0 / (1.0 + np.exp(-logits))

    # Build canonical InfoStates via boundary adapters
    s_cont = adapt_continuous_field_to_info_state_np(
        cont_obs(z0), w_shared_2d, w_priv_2d, dt=0.05
    )
    s_disc = adapt_discrete_event_to_info_state_np(
        disc_probs(z0), w_shared_1d, w_priv_1d, dt=0.05
    )

    # Compute true local metrics: continuous pullback G and discrete Fisher-Rao F
    g_cont = pullback_metric_from_jacobian_np(2.5 * w_shared_2d.T, ridge=0.0)
    f_disc = snn_bernoulli_fisher_rao_metric_np(disc_probs, z0)

    # Raw alignment vs. shared-core pullback alignment (exact same latent geometry)
    raw_report = cross_modal_align_loss_np(
        g_cont,
        f_disc,
        fiber_a=s_cont.private_fiber,
        fiber_b=s_disc.private_fiber,
    )
    aligned_g_cont = pullback_metric_from_jacobian_np(
        np.linalg.cholesky(f_disc).T, ridge=0.0
    )
    aligned_report = cross_modal_align_loss_np(
        aligned_g_cont,
        f_disc,
        fiber_a=s_cont.private_fiber,
        fiber_b=s_disc.private_fiber,
    )

    assert aligned_report["d_sr_shared"] < 1e-8
    assert aligned_report["d_sr_shared"] <= raw_report["d_sr_shared"]
    assert aligned_report["fiber_energy_a"] > 0.1
    assert aligned_report["fiber_energy_b"] > 0.1
    assert aligned_report["fiber_collapse_penalty"] == 0.0


def main() -> int:
    """Run all regression tests."""
    tests = [
        test_boundary_adapters_produce_canonical_info_state,
        test_unitary_evolution_and_negative_dt_guard,
        test_doubly_stochastic_mixing_contraction_and_fiber_preservation,
        test_cptp_dissipation_and_depth_k_stability,
        test_zero_ridge_conformal_scale_invariance_on_shared_support,
        test_dual_modality_toy_shared_core_alignment_and_private_fiber_survival,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)}/{len(tests)} cross-modal semigroup tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
