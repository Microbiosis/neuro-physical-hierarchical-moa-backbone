"""Formal-to-numerical regression tests for SNNLNNHybridOperator.

Verifies all 10 theorems proved in ``SNNLNNHybridStability.lean``:
1. Liquid time-constant two-sided bounds.
2. Exact LNN ODE derivative and exponential attractor convergence.
3. Forward-invariant bounded attractor box ``[-R, R]``.
4. Silent-regime analytical contraction.
5. Single-step & arbitrary-horizon event-triggered switching stability
   (both hard binary spikes and smooth mollifier gates).
6. Leaky SNN membrane reset bounded Lyapunov invariant.
7. Multichannel Butterfly doubly-stochastic + convex fusion ``l^2`` contraction.
8. Deep ``K``-layer coupled SNN–LNN ``l^2`` stability.
9. Negative time-step attractor blowup rejection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    SNNLNNHybridConfig,
    event_triggered_lnn_step_np,
    liquid_attractor_np,
    liquid_exact_step_np,
    liquid_tau_eff_np,
    snn_lnn_coupled_fusion_np,
    snn_lnn_hybrid_rollout_np,
    snn_lnn_hybrid_stack_np,
    snn_membrane_step_np,
)


def test_lnn_tau_bounds_exact_ode_and_bounded_attractor() -> None:
    """Verify Theorems 1–3: tau_eff bounds, exact LTC ODE, and invariant box."""
    rng = np.random.default_rng(11)
    tau = rng.uniform(0.2, 5.0, size=(32,))
    f_max = 10.0
    f_cond = rng.uniform(0.0, f_max, size=(32,))
    tau_eff = liquid_tau_eff_np(tau, f_cond)
    assert np.all(tau_eff > 0.0)
    assert np.all(tau_eff >= tau / (1.0 + tau * f_max) - 1e-14)
    assert np.all(tau_eff <= tau + 1e-14)

    # Exact ODE dh/dt = -(1/tau + f) h + f A and convergence to h*.
    radius = 2.5
    pot_a = rng.uniform(-radius, radius, size=(32,))
    h0 = rng.uniform(-radius, radius, size=(32,))
    t0, eps = 0.7, 1e-6
    h_t0 = liquid_exact_step_np(h0, tau, f_cond, pot_a, dt=t0)
    h_plus = liquid_exact_step_np(h0, tau, f_cond, pot_a, dt=t0 + eps)
    h_minus = liquid_exact_step_np(h0, tau, f_cond, pot_a, dt=t0 - eps)
    fd_deriv = (h_plus - h_minus) / (2.0 * eps)
    rhs_ode = -((1.0 / tau) + f_cond) * h_t0 + f_cond * pot_a
    assert float(np.max(np.abs(fd_deriv - rhs_ode))) < 1e-7

    # Convergence to attractor h* and invariant box |h(t)| <= R.
    h_star = liquid_attractor_np(tau, f_cond, pot_a)
    h_far = liquid_exact_step_np(h0, tau, f_cond, pot_a, dt=50.0)
    assert float(np.max(np.abs(h_far - h_star))) < 1e-4
    assert float(np.max(np.abs(h_t0))) <= radius + 1e-13
    assert float(np.max(np.abs(h_far))) <= radius + 1e-13


def test_event_triggered_silent_and_arbitrary_horizon_switching() -> None:
    """Verify Theorems 4–6: silent contraction and 200-step switching invariance."""
    rng = np.random.default_rng(22)
    radius = 1.5
    h = rng.uniform(-radius, radius, size=(24,))
    tau = rng.uniform(0.3, 4.0, size=(24,))

    # Silent regime strict contraction.
    h_sil = event_triggered_lnn_step_np(
        h=h,
        tau=tau,
        f_cond=np.full(24, 99.0),
        potential_a=np.full(24, 99.0),
        dt=0.5,
        gate=0.0,
    )
    assert np.all(np.abs(h_sil) < np.abs(h) + 1e-15)

    # 200 steps of arbitrary time-varying hard & soft event gates stay in [-R, R].
    for step in range(200):
        f_k = rng.uniform(0.0, 50.0, size=(24,))
        a_k = rng.uniform(-radius, radius, size=(24,))
        dt_k = float(rng.uniform(0.0, 1.5))
        if step % 2 == 0:
            g_k = rng.integers(0, 2, size=(24,)).astype(np.float64)
        else:
            g_k = rng.uniform(0.0, 1.0, size=(24,))
        h = event_triggered_lnn_step_np(h, tau, f_k, a_k, dt_k, g_k)
        assert float(np.max(np.abs(h))) <= radius + 1e-12


def test_snn_membrane_reset_bounded_and_coupled_rollout() -> None:
    """Verify Theorem 7 and end-to-end SNN–LNN rollout in soft & hard gate modes."""
    rng = np.random.default_rng(33)
    radius = 1.2
    v = rng.uniform(-radius, radius, size=(16,))
    for _ in range(100):
        u = rng.uniform(-radius, radius, size=(16,))
        v, gate, spike = snn_membrane_step_np(
            v=v,
            drive_u=u,
            leak=0.8,
            threshold=0.9,
            beta=8.0,
            hard_event_gate=False,
        )
        assert float(np.max(np.abs(v))) <= radius + 1e-12
        assert np.all((gate >= 0.0) & (gate <= 1.0))
        assert np.all((spike == 0.0) | (spike == 1.0))

    # Full rollout under both soft mollifier gate and hard binary spike gate.
    seq_len, dim = 40, 16
    u_seq = rng.normal(size=(seq_len, dim)) * 2.0
    tau = rng.uniform(0.5, 3.0, size=(dim,))
    w_cond = rng.normal(size=(dim, dim)) * 0.3
    w_pot = rng.normal(size=(dim, dim)) * 0.3
    b_logits = rng.normal(size=(4, dim // 2))

    for hard in (False, True):
        cfg = SNNLNNHybridConfig(
            embed_dim=dim,
            tau_min=0.25,
            dt=0.25,
            box_radius=radius,
            snn_leak=0.85,
            snn_threshold=0.7,
            mollifier_beta=6.0,
            hard_event_gate=hard,
        )
        out = snn_lnn_hybrid_rollout_np(
            u_seq=u_seq,
            tau=tau,
            w_cond=w_cond,
            w_pot=w_pot,
            butterfly_logits=b_logits,
            fusion_gamma=0.35,
            cfg=cfg,
        )
        assert out.max_attractor_abs <= radius + 1e-12
        assert out.max_membrane_abs <= radius + 1e-12
        assert out.doubly_stochastic_error < 1e-14
        assert out.energy_ratio <= 1.0 + 1e-11
        assert 0.0 < out.tau_eff_mean <= float(np.max(tau)) + 1e-12


def test_multichannel_l2_contraction_and_deep_16_layer_stack() -> None:
    """Verify Theorems 8–9: Butterfly convex fusion and 16-layer l^2 stability."""
    rng = np.random.default_rng(44)
    seq_len, dim = 10, 16
    h_vec = rng.normal(size=(seq_len, dim))
    v_vec = rng.normal(size=(seq_len, dim))
    b_logits = rng.normal(size=(4, dim // 2))
    fused, ds_err = snn_lnn_coupled_fusion_np(h_vec, v_vec, b_logits, fusion_gamma=0.4)
    assert ds_err < 1e-14
    assert float(np.sum(fused**2)) <= max(
        float(np.sum(h_vec**2)),
        float(np.sum(v_vec**2)),
    ) + 1e-11

    cfg = SNNLNNHybridConfig(embed_dim=dim)
    layer_params = [
        {
            "butterfly_logits": rng.normal(size=(4, dim // 2)),
            "fusion_gamma": float(rng.uniform(0.1, 0.9)),
            "snn_contraction": float(rng.uniform(0.5, 1.0)),
        }
        for _ in range(16)
    ]
    _, energies = snn_lnn_hybrid_stack_np(h_vec, layer_params, cfg)
    for k in range(len(energies) - 1):
        assert energies[k + 1] <= energies[k] + 1e-11


def test_negative_time_step_guard() -> None:
    """Verify Theorem 10 guard: negative dt is strictly rejected."""
    h = np.array([0.5, -0.3], dtype=np.float64)
    tau = np.array([1.0, 2.0], dtype=np.float64)
    f_cond = np.array([0.4, 1.2], dtype=np.float64)
    pot_a = np.array([0.1, -0.2], dtype=np.float64)

    for fn in (
        lambda: liquid_exact_step_np(h, tau, f_cond, pot_a, dt=-0.1),
        lambda: event_triggered_lnn_step_np(h, tau, f_cond, pot_a, dt=-0.1, gate=1.0),
        lambda: SNNLNNHybridConfig(dt=-0.05),
    ):
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, "Negative dt must be strictly rejected."


def main() -> None:
    """Run all five SNN–LNN formal-to-numerical stability regression tests."""
    tests = [
        (
            "Theorems 1–3: LNN tau_eff bounds, exact ODE, and invariant box",
            test_lnn_tau_bounds_exact_ode_and_bounded_attractor,
        ),
        (
            "Theorems 4–6: Silent contraction and 200-step switching stability",
            test_event_triggered_silent_and_arbitrary_horizon_switching,
        ),
        (
            "Theorem 7 + Rollout: SNN bounded reset and soft/hard event rollout",
            test_snn_membrane_reset_bounded_and_coupled_rollout,
        ),
        (
            "Theorems 8–9: Butterfly convex fusion and 16-layer l^2 stability",
            test_multichannel_l2_contraction_and_deep_16_layer_stack,
        ),
        (
            "Theorem 10 Guard: Negative time-step attractor blowup rejection",
            test_negative_time_step_guard,
        ),
    ]
    for name, fn in tests:
        fn()
        print(f"  PASS  {name}")
    print(f"All {len(tests)}/{len(tests)} SNN-LNN hybrid stability tests passed.")


if __name__ == "__main__":
    main()
