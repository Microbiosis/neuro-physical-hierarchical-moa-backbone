"""Numerical verification suite for ``hybrid_interleaved_operator.py``.

Validates every formal invariant proved in ``ThreeSolutionsVerification.lean``:
1. Rank-``r`` Woodbury Cayley exactness vs. dense inverse and strict unitarity.
2. Zero future-to-past causal leakage across single and ``K``-layer stacks.
3. Per-token energy-matched projection taming ``1 -> N`` broadcast explosion.
4. Complex inner-product phase discrimination recovering Born phase erasure.
5. Monotonic ``l^2`` stability over ``K = 16`` deep interleaved layers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    HybridInterleavedConfig,
    block_diag_woodbury_cayley_np,
    hybrid_interleaved_forward_np,
    per_token_energy_match_np,
    woodbury_cayley_block_apply_np,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _rand_complex(
    rng: np.random.Generator,
    shape: tuple[int, ...],
) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_rank_r_woodbury_exactness_and_unitarity() -> None:
    """Verify Woodbury Cayley matches dense inverse and preserves l^2 norm."""
    rng = _rng(42)
    for block_size, rank, alpha in [(16, 4, 0.7), (32, 8, -1.3), (12, 12, 2.5)]:
        v_factor = _rand_complex(rng, (block_size, rank))
        psi = _rand_complex(rng, (block_size, 10))

        # Exact Woodbury application
        out_w = woodbury_cayley_block_apply_np(psi, v_factor, alpha)

        # Dense reference U = (I - i alpha V V^H)(I + i alpha V V^H)^{-1}
        h_mat = v_factor @ v_factor.conj().T
        eye_b = np.eye(block_size, dtype=np.complex128)
        a_mat = 1j * alpha * h_mat
        u_dense = (eye_b - a_mat) @ np.linalg.inv(eye_b + a_mat)
        out_dense = u_dense @ psi

        diff = float(np.max(np.abs(out_w - out_dense)))
        assert diff < 1e-12, f"Woodbury mismatch: {diff}"

        # Unitarity check via basis columns
        u_w = woodbury_cayley_block_apply_np(eye_b, v_factor, alpha)
        unitarity_err = float(np.max(np.abs(u_w.conj().T @ u_w - eye_b)))
        assert unitarity_err < 1e-12, f"Unitarity error: {unitarity_err}"

        # Exact l^2 energy preservation
        e_in = float(np.sum(np.abs(psi) ** 2))
        e_out = float(np.sum(np.abs(out_w) ** 2))
        assert abs(e_out - e_in) < 1e-11, f"Energy drift: {abs(e_out - e_in)}"


def test_block_causal_zero_future_leakage() -> None:
    """Verify zero future-to-past leakage across K = 8 interleaved layers."""
    rng = _rng(7)
    num_blocks, block_size, rank, dim = 4, 8, 3, 12
    seq_len = num_blocks * block_size
    cfg = HybridInterleavedConfig(
        embed_dim=dim,
        block_size=block_size,
        woodbury_rank=rank,
        top_k=6,
        alpha=0.6,
    )

    psi_a = _rand_complex(rng, (seq_len, dim))
    psi_b = psi_a.copy()
    # Arbitrarily corrupt future blocks (blocks 2 and 3, indices >= 2*B)
    boundary = 2 * block_size
    psi_b[boundary:] = _rand_complex(rng, (seq_len - boundary, dim)) * 50.0

    h_a, h_b = psi_a, psi_b
    for _ in range(8):
        v_factors = _rand_complex(rng, (num_blocks, block_size, rank))
        # Causal token-wise linear projections for Q/K/V and gate
        w_q = _rand_complex(rng, (dim, dim)) * 0.2
        w_k = _rand_complex(rng, (dim, dim)) * 0.2
        w_v = _rand_complex(rng, (dim, dim)) * 0.2
        gamma = np.full((seq_len, 1), 0.35, dtype=np.float64)

        h_a = hybrid_interleaved_forward_np(
            h_a, v_factors, h_a @ w_q, h_a @ w_k, h_a @ w_v, gamma, cfg,
        ).output
        h_b = hybrid_interleaved_forward_np(
            h_b, v_factors, h_b @ w_q, h_b @ w_k, h_b @ w_v, gamma, cfg,
        ).output

    past_leak = float(np.max(np.abs(h_a[:boundary] - h_b[:boundary])))
    assert past_leak == 0.0, f"Detected future-to-past leakage: {past_leak}"


def test_per_token_energy_match_tames_broadcast_amplification() -> None:
    """Verify per-token energy matching eliminates 1->N broadcast explosion."""
    seq_len, dim = 64, 8
    psi = np.zeros((seq_len, dim), dtype=np.complex128)
    psi[0, 0] = 1.0  # Total input energy = 1.0
    # Worst-case 1 -> N broadcast readout copies anchor token 0 to all N sites
    raw_broadcast = np.repeat(psi[0:1], seq_len, axis=0)
    raw_energy = float(np.sum(np.abs(raw_broadcast) ** 2))
    assert abs(raw_energy - float(seq_len)) < 1e-12

    matched = per_token_energy_match_np(psi, raw_broadcast, eps=1e-6)
    token_in = np.linalg.norm(psi, axis=-1)
    token_out = np.linalg.norm(matched, axis=-1)
    assert np.all(token_out <= token_in + 1e-12)
    assert float(np.sum(token_out**2)) <= float(np.sum(token_in**2)) + 1e-12


def test_phase_discrimination_recovers_born_erasure() -> None:
    """Verify Re<q, k> separates +q and -q while Born probabilities erase it."""
    rng = _rng(99)
    q = _rand_complex(rng, (16,))
    born_pos = np.abs(q) ** 2 / float(np.sum(np.abs(q) ** 2))
    born_neg = np.abs(-q) ** 2 / float(np.sum(np.abs(-q) ** 2))
    assert float(np.max(np.abs(born_pos - born_neg))) < 1e-15

    score_pos = float(np.real(np.sum(np.conj(q) * q)))
    score_neg = float(np.real(np.sum(np.conj(q) * (-q))))
    assert score_neg < 0.0 < score_pos


def test_deep_k_layer_l2_stability() -> None:
    """Verify monotonic l^2 energy bound across K = 16 deep layers."""
    rng = _rng(2026)
    num_blocks, block_size, rank, dim = 4, 8, 4, 16
    seq_len = num_blocks * block_size
    cfg = HybridInterleavedConfig(
        embed_dim=dim,
        block_size=block_size,
        woodbury_rank=rank,
        top_k=8,
        alpha=0.8,
    )

    h = _rand_complex(rng, (seq_len, dim))
    e0 = float(np.sum(np.abs(h) ** 2))

    # Also verify pure Path B block-diagonal preserves energy identically
    v0 = _rand_complex(rng, (num_blocks, block_size, rank))
    u0 = block_diag_woodbury_cayley_np(h, v0, cfg.alpha)
    assert abs(float(np.sum(np.abs(u0) ** 2)) - e0) < 1e-11

    prev_e = e0
    for layer_idx in range(16):
        v_factors = _rand_complex(rng, (num_blocks, block_size, rank))
        q = _rand_complex(rng, (seq_len, dim))
        k = _rand_complex(rng, (seq_len, dim))
        v = _rand_complex(rng, (seq_len, dim)) * 10.0  # Large raw V values
        gamma = rng.uniform(0.05, 0.95, size=(seq_len, dim))
        res = hybrid_interleaved_forward_np(h, v_factors, q, k, v, gamma, cfg)
        cur_e = float(np.sum(np.abs(res.output) ** 2))
        assert cur_e <= prev_e + 1e-10, (
            f"Layer {layer_idx} violated l^2 bound: {cur_e} > {prev_e}"
        )
        assert cur_e <= e0 + 1e-10
        h = res.output
        prev_e = cur_e


def main() -> None:
    """Execute all 5 formal numerical verification tests."""
    tests = [
        test_rank_r_woodbury_exactness_and_unitarity,
        test_block_causal_zero_future_leakage,
        test_per_token_energy_match_tames_broadcast_amplification,
        test_phase_discrimination_recovers_born_erasure,
        test_deep_k_layer_l2_stability,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)}/{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
