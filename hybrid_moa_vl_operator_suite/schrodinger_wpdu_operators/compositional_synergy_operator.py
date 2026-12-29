"""Compositional Synergy Operator (Yoshida + Low-Rank Exp + B3/Butterfly + Kraus).

Implements the formally verified four-stage multi-tool compositional synergy
architecture from ``ExactRemediationsVerification.lean``,
``AdvancedMathToolsAnalysis.lean``, and
``CompositionalSynergyVerification.lean``:

1. **Stage 1 — Exact Unitary Evolution (Yoshida 4th-Order ∘ Low-Rank Exp / Krylov)**:
   Composes Yoshida fourth-order triple-Strang splitting (exact weights
   ``w1 = 1 / (2 - 2^(1/3))``, ``w0 = -2^(1/3) / (2 - 2^(1/3))``) with exact
   low-rank matrix exponential ``U_LR(dt) = I + Q (exp(-i dt M) - I_r) Q^H``
   (or Hermitian Lanczos Krylov propagation), eliminating both Cayley finite-dt
   deviation and Strang O(dt^3) commutator error while preserving ``l^2`` energy
   identically.
2. **Stage 2 — Zero-Iteration Multiscale Doubly-Stochastic Mixing (B_3 ∘ Butterfly)**:
   Composes micro-scale exact Birkhoff ``B_3`` vertex convex combinations
   (all 6 permutations of ``S_3``, zero Sinkhorn iterations, ``eps = 0``) with
   macro-scale ``O(N log N)`` pairwise Butterfly doubly-stochastic cascades (or
   unistochastic ``|U_{ij}|^2`` matrices), preserving exact ``l^2`` contraction.
3. **Stage 3 — Decoupled Open-Quantum Channel (Stiefel Kraus / MCWF / Lindblad /
   Stinespring)**:
   Strictly decoupled *after* Stage 1 Yoshida splitting (respecting the proved
   no-go theorem ``negative_step_dissipation_blowup`` that nesting dissipation
   inside Yoshida's negative step ``w0 < 0`` causes strict amplification).
   Supports Stiefel-manifold Kraus CPTP evolution, MCWF single-trajectory
   sampling, analytical Lindblad pure dephasing, and lossless Stinespring CNOT
   unitary dilation.
4. **Stage 4 — Exact-Calculus Differentiable Thresholding (Mollifier → DisARM)**:
   Uses the smooth Fast-Sigmoid mollifier ``F_beta(u)`` with exact classical
   derivative ``beta / (2 (1 + beta |u|)^2)`` everywhere (zero STE mismatch)
   and antithetic-coupled DisARM Bernoulli gradient estimation for unbiased,
   variance-reduced discrete handoff as ``beta -> +infty``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional dependency guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment, misc]
    HAS_TORCH = False


_S3_PERMS: tuple[tuple[int, int, int], ...] = tuple(itertools.permutations((0, 1, 2)))


def _build_s3_basis_np() -> np.ndarray:
    """Return the 6 exact 3x3 permutation matrices of S_3 as shape ``(6, 3, 3)``."""
    basis = np.zeros((6, 3, 3), dtype=np.float64)
    for k, perm in enumerate(_S3_PERMS):
        for i, j in enumerate(perm):
            basis[k, i, j] = 1.0
    return basis


_S3_BASIS_NP: np.ndarray = _build_s3_basis_np()


@dataclass(frozen=True)
class CompositionalSynergyConfig:
    """Configuration for ``CompositionalSynergyBlock`` and NumPy reference.

    Attributes:
        embed_dim: Complex channel dimension ``D`` (power of 2 recommended for
            macro-scale Butterfly cascade; arbitrary ``D >= 1`` supported).
        low_rank: Rank ``r`` of the exact low-rank Hermitian channel generator
            ``H = Q M Q^H`` (``1 <= r <= D``).
        dt: Strictly positive evolution step size ``dt > 0``.
        kraus_rank: Number of Stiefel Kraus operators ``r_K >= 1``.
        dissipation_mode: Open-quantum channel mode decoupled after Stage 1:
            ``"kraus"`` (exact CPTP on density matrix or MCWF on wave),
            ``"mcwf"`` (single Monte Carlo wave-function trajectory),
            ``"lindblad"`` (analytical pure dephasing), or
            ``"stinespring"`` (lossless unitary CNOT dilation).
        dephasing_gamma: Non-negative Lindblad pure dephasing rate ``gamma >= 0``.
        mollifier_beta: Strictly positive Fast-Sigmoid mollifier sharpness
            ``beta > 0`` for Stage 4 differentiable thresholding.
        interface: Tensor interface (``"complex"`` or ``"real_imag"``).

    """

    embed_dim: int = 32
    low_rank: int = 4
    dt: float = 0.25
    kraus_rank: int = 2
    dissipation_mode: Literal["kraus", "mcwf", "lindblad", "stinespring"] = "mcwf"
    dephasing_gamma: float = 0.05
    mollifier_beta: float = 4.0
    interface: Literal["complex", "real_imag"] = "complex"
    differentiable_mcwf: bool = False

    def __post_init__(self) -> None:
        """Validate configuration invariants."""
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if self.low_rank <= 0 or self.low_rank > self.embed_dim:
            raise ValueError("low_rank must satisfy 1 <= low_rank <= embed_dim.")
        if self.dt <= 0.0:
            raise ValueError("dt must be strictly positive.")
        if self.kraus_rank <= 0:
            raise ValueError("kraus_rank must be positive.")
        if self.dissipation_mode not in ("kraus", "mcwf", "lindblad", "stinespring"):
            raise ValueError(
                "dissipation_mode must be 'kraus', 'mcwf', 'lindblad', "
                "or 'stinespring'.",
            )
        if self.dephasing_gamma < 0.0:
            raise ValueError("dephasing_gamma must be non-negative.")
        if self.mollifier_beta <= 0.0:
            raise ValueError("mollifier_beta must be strictly positive.")
        if self.interface not in ("complex", "real_imag"):
            raise ValueError("interface must be 'complex' or 'real_imag'.")


@dataclass
class CompositionalSynergyOutput:
    """Structured output and formal invariant diagnostics for one synergy block."""

    output: Any
    unitary_state: Any
    mixed_state: Any
    gate_prob: Any
    gate_deriv: Any
    unitary_energy_drift: float
    doubly_stochastic_error: float
    energy_ratio: float
    density_matrix: Any | None = None
    density_trace: float | None = None
    density_min_eig: float | None = None

    def __getattribute__(self, name):
        # 保留公开诊断值的标量接口，在实际读取时再取回设备值。
        value = super().__getattribute__(name)
        if HAS_TORCH and torch.is_tensor(value) and value.ndim == 0 and not value.requires_grad:
            return value.item()
        return value


# ---------------------------------------------------------------------------
# Stage 1: Yoshida 4th-Order Splitting + Exact Low-Rank Exp + Lanczos Krylov
# ---------------------------------------------------------------------------


def yoshida_4th_order_weights() -> tuple[float, float]:
    """Return exact Yoshida 4th-order triple-Strang weights ``(w1, w0)``.

    Satisfies ``2 * w1 + w0 = 1`` and ``2 * w1^3 + w0^3 = 0`` with ``w0 < 0``
    (proven mandatory by ``yoshida_no_nonnegative_order4_weights``).

    Returns:
        Tuple ``(w1, w0)`` of real splitting weights.

    """
    cbrt2 = 2.0 ** (1.0 / 3.0)
    denom = 2.0 - cbrt2
    w1 = 1.0 / denom
    w0 = -cbrt2 / denom
    return w1, w0


def _strang_step_np(
    psi: np.ndarray,
    k_kinetic: np.ndarray,
    v_potential: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Apply one symmetric Strang step ``S_2(dt)`` via orthonormal FFT."""
    half_k_phase = np.exp(-0.5j * dt * k_kinetic)
    pot_phase = np.exp(-1.0j * dt * v_potential)

    psi_k = np.fft.fft(psi, axis=-2, norm="ortho")
    psi_half = np.fft.ifft(psi_k * half_k_phase, axis=-2, norm="ortho")
    psi_mid = psi_half * pot_phase
    psi_mid_k = np.fft.fft(psi_mid, axis=-2, norm="ortho")
    return np.fft.ifft(psi_mid_k * half_k_phase, axis=-2, norm="ortho")


def yoshida_split_step_np(
    psi: np.ndarray,
    k_kinetic: np.ndarray,
    v_potential: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Apply strictly unitary 4th-order Yoshida triple-Strang splitting.

    Implements ``S_2(w1 dt) ∘ S_2(w0 dt) ∘ S_2(w1 dt)`` using orthonormal FFTs
    (``norm="ortho"``). Strictly preserves ``l^2`` energy identically.

    Args:
        psi: Complex array of shape ``(..., L, D)``.
        k_kinetic: Real kinetic dispersion array broadcastable to ``(..., L, D)``.
        v_potential: Real potential array broadcastable to ``(..., L, D)``.
        dt: Real time step.

    Returns:
        Unitary-evolved complex array of shape ``(..., L, D)``.

    """
    w1, w0 = yoshida_4th_order_weights()
    out = _strang_step_np(psi, k_kinetic, v_potential, w1 * dt)
    out = _strang_step_np(out, k_kinetic, v_potential, w0 * dt)
    return _strang_step_np(out, k_kinetic, v_potential, w1 * dt)


def low_rank_expm_apply_np(
    psi: np.ndarray,
    q_raw: np.ndarray,
    m_raw: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Apply exact low-rank Hermitian matrix exponential ``exp(-i dt Q M Q^H)``.

    Implements the identity verified in ``low_rank_exp_exact_identity``:
    ``exp(-i dt Q M Q^H) psi = psi + Q (exp(-i dt M) - I_r) Q^H psi``
    in ``O(D r^2 + r^3)`` time with exact machine-precision unitarity and exact
    one-parameter group law ``U(t1 + t2) = U(t1) U(t2)``.

    Args:
        psi: Complex array of shape ``(..., D)``.
        q_raw: Complex matrix of shape ``(D, r)`` (orthonormalized via QR).
        m_raw: Complex matrix of shape ``(r, r)`` (Hermitianized via ``(M+M^H)/2``).
        dt: Real evolution time step.

    Returns:
        Complex array of shape ``(..., D)`` with identical ``l^2`` norm.

    """
    q_mat, _ = np.linalg.qr(np.asarray(q_raw, dtype=np.complex128), mode="reduced")
    m_arr = np.asarray(m_raw, dtype=np.complex128)
    m_herm = 0.5 * (m_arr + m_arr.conj().T)

    evals, evecs = np.linalg.eigh(m_herm)
    phase_minus_one = np.exp(-1.0j * dt * evals) - 1.0
    delta_exp = (evecs * phase_minus_one[None, :]) @ evecs.conj().T

    proj = np.asarray(psi, dtype=np.complex128) @ q_mat.conj()
    update = (proj @ delta_exp.T) @ q_mat.T
    return np.asarray(psi, dtype=np.complex128) + update


def krylov_expm_apply_np(
    matvec: Callable[[np.ndarray], np.ndarray],
    psi: np.ndarray,
    dt: float,
    krylov_dim: int = 8,
    tol: float = 1e-13,
) -> np.ndarray:
    """Apply Hermitian Lanczos Krylov matrix exponential ``exp(-i dt H) psi``.

    Constructs an orthonormal Krylov basis ``V_m`` and real symmetric
    tridiagonal projection ``T_m``, returning ``||psi|| V_m exp(-i dt T_m) e_1``.
    Exact whenever ``H`` leaves the Krylov subspace invariant
    (``krylov_invariant_subspace_exact_exp``).

    Args:
        matvec: Callable implementing Hermitian action ``v -> H v`` on 1D ``(D,)``.
        psi: Complex 1D state vector of shape ``(D,)``.
        dt: Real evolution time step.
        krylov_dim: Maximum Krylov subspace dimension ``m >= 1``.
        tol: Breakdown tolerance for invariant-subspace termination.

    Returns:
        Complex 1D evolved state vector of shape ``(D,)``.

    """
    v0 = np.asarray(psi, dtype=np.complex128)
    beta0 = float(np.linalg.norm(v0))
    if beta0 == 0.0:
        return np.zeros_like(v0)

    dim = v0.shape[0]
    m_max = min(krylov_dim, dim)
    basis = np.zeros((dim, m_max), dtype=np.complex128)
    alphas = np.zeros(m_max, dtype=np.float64)
    betas = np.zeros(max(m_max - 1, 0), dtype=np.float64)

    basis[:, 0] = v0 / beta0
    actual_m = 0
    for j in range(m_max):
        w = np.asarray(matvec(basis[:, j]), dtype=np.complex128)
        if j > 0:
            w = w - betas[j - 1] * basis[:, j - 1]
        alpha_j = float(np.real(np.vdot(basis[:, j], w)))
        alphas[j] = alpha_j
        w = w - alpha_j * basis[:, j]
        # Full re-orthogonalization against prior basis vectors for numerical stability.
        if j > 0:
            coeffs = basis[:, : j + 1].conj().T @ w
            w = w - basis[:, : j + 1] @ coeffs
        actual_m = j + 1
        if j + 1 < m_max:
            beta_next = float(np.linalg.norm(w))
            if beta_next <= tol:
                break
            betas[j] = beta_next
            basis[:, j + 1] = w / beta_next

    t_mat = np.diag(alphas[:actual_m])
    if actual_m > 1:
        off = betas[: actual_m - 1]
        t_mat = t_mat + np.diag(off, 1) + np.diag(off, -1)

    evals, evecs = np.linalg.eigh(t_mat)
    e1_proj = evecs[0, :].conj()
    exp_e1 = evecs @ (np.exp(-1.0j * dt * evals) * e1_proj)
    return beta0 * (basis[:, :actual_m] @ exp_e1)


# ---------------------------------------------------------------------------
# Stage 2: Zero-Iteration Exact Multiscale Doubly-Stochastic Mixing
# ---------------------------------------------------------------------------


def _softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable NumPy softmax."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def birkhoff_b3_matrix_np(logits: np.ndarray) -> np.ndarray:
    """Build exact ``3 x 3`` doubly-stochastic matrix from 6 ``S_3`` vertex logits.

    Zero Sinkhorn iterations, exact ``eps = 0`` row and column sums equal to 1
    (``birkhoff_convex_perm_doubly_stochastic``).

    Args:
        logits: Real array of shape ``(..., 6)``.

    Returns:
        Exact doubly-stochastic array of shape ``(..., 3, 3)``.

    """
    weights = _softmax_np(np.asarray(logits, dtype=np.float64), axis=-1)
    return np.einsum("...k,kij->...ij", weights, _S3_BASIS_NP)


def _birkhoff_b3_apply_np(psi: np.ndarray, m_b3: np.ndarray) -> np.ndarray:
    """Apply exact ``3 x 3`` ``B_3`` doubly-stochastic mixing without rank-1 collapse.

    For ``D >= 3``, applies ``m_b3`` identically to every disjoint 3-channel block
    (preserving exact double stochasticity, ``l^2`` contraction, real/imag symmetry,
    and full 4D polytope expressivity). For ``D < 3``, mixes ``[psi, conj(psi), i*psi]``.
    """
    dim = psi.shape[-1]
    if dim < 3:
        streams = np.stack([psi, np.conj(psi), 1.0j * psi], axis=0)
        return np.einsum("ij,j...->i...", m_b3, streams)[0]
    n_triplets = dim // 3
    head_dim = n_triplets * 3
    out = np.array(psi, copy=True)
    tiled = out[..., :head_dim].reshape(*out.shape[:-1], n_triplets, 3)
    out[..., :head_dim] = np.einsum("ij,...nj->...ni", m_b3, tiled).reshape(
        *out.shape[:-1], head_dim
    )
    return out


def unistochastic_matrix_np(u_unitary: np.ndarray) -> np.ndarray:
    """Construct exact unistochastic matrix ``M_{ij} = |U_{ij}|^2`` from unitary ``U``.

    Verified by ``unistochastic_doubly_stochastic_and_contraction`` to be
    strictly doubly stochastic and ``l^2``-contractive.

    Args:
        u_unitary: Complex unitary matrix of shape ``(N, N)``.

    Returns:
        Real doubly-stochastic matrix of shape ``(N, N)``.

    """
    u_arr = np.asarray(u_unitary, dtype=np.complex128)
    return np.real(u_arr * u_arr.conj())


def butterfly_cascade_matrix_np(
    dim: int,
    stage_logits: np.ndarray,
) -> np.ndarray:
    """Construct exact ``O(N log N)`` Butterfly doubly-stochastic matrix.

    Composes ``S = ceil(log2(dim))`` pairwise ``2 x 2`` doubly-stochastic
    factors ``[[c, 1-c], [1-c, c]]`` with ``c = sigmoid(logit) in (0, 1)``.
    Every factor and their product are strictly doubly stochastic with ``eps = 0``
    (``butterfly_cascade_doubly_stochastic_and_contraction``).

    Args:
        dim: Dimension ``N >= 1``.
        stage_logits: Real array of shape ``(num_stages, dim // 2)`` (or fewer
            stages; each stage pairs indices separated by stride ``2^s``).

    Returns:
        Exact doubly-stochastic matrix of shape ``(dim, dim)``.

    """
    if dim <= 1:
        return np.ones((dim, dim), dtype=np.float64)

    logits_arr = np.asarray(stage_logits, dtype=np.float64)
    if logits_arr.ndim == 1:
        logits_arr = logits_arr[None, :]
    probs = 1.0 / (1.0 + np.exp(-logits_arr))

    mat = np.eye(dim, dtype=np.float64)
    num_stages = probs.shape[0]
    for s in range(num_stages):
        stride = 1 << s
        if stride >= dim:
            stride = (stride % max(dim - 1, 1)) + 1
        used = np.zeros(dim, dtype=bool)
        pair_idx = 0
        for i in range(dim):
            j = i + stride
            if not used[i] and j < dim and not used[j]:
                c = float(probs[s, pair_idx % probs.shape[1]])
                row_i = mat[i].copy()
                row_j = mat[j].copy()
                mat[i] = c * row_i + (1.0 - c) * row_j
                mat[j] = (1.0 - c) * row_i + c * row_j
                used[i] = True
                used[j] = True
                pair_idx += 1
    return mat


def butterfly_cascade_apply_np(
    x: np.ndarray,
    stage_logits: np.ndarray,
) -> np.ndarray:
    """Apply ``O(N log N)`` Butterfly doubly-stochastic cascade matrix-free.

    Args:
        x: Real or complex array of shape ``(..., N)``.
        stage_logits: Real array of shape ``(num_stages, N // 2)``.

    Returns:
        Mixed array of shape ``(..., N)`` with ``||out||_2 <= ||x||_2``.

    """
    out = np.array(x, dtype=np.result_type(np.asarray(x).dtype, np.float64), copy=True)
    dim = out.shape[-1]
    if dim <= 1:
        return out

    logits_arr = np.asarray(stage_logits, dtype=np.float64)
    if logits_arr.ndim == 1:
        logits_arr = logits_arr[None, :]
    probs = 1.0 / (1.0 + np.exp(-logits_arr))

    for s in range(probs.shape[0]):
        stride = 1 << s
        if stride >= dim:
            stride = (stride % max(dim - 1, 1)) + 1
        used = np.zeros(dim, dtype=bool)
        pair_idx = 0
        next_out = out.copy()
        for i in range(dim):
            j = i + stride
            if not used[i] and j < dim and not used[j]:
                c = float(probs[s, pair_idx % probs.shape[1]])
                xi = out[..., i]
                xj = out[..., j]
                next_out[..., i] = c * xi + (1.0 - c) * xj
                next_out[..., j] = (1.0 - c) * xi + c * xj
                used[i] = True
                used[j] = True
                pair_idx += 1
        out = next_out
    return out


def doubly_stochastic_error_np(mat: np.ndarray) -> float:
    """Compute max deviation from exact doubly-stochastic row/col/nonneg constraints."""
    arr = np.asarray(mat, dtype=np.float64)
    row_err = float(np.max(np.abs(arr.sum(axis=-1) - 1.0)))
    col_err = float(np.max(np.abs(arr.sum(axis=-2) - 1.0)))
    neg_err = float(np.max(np.maximum(-arr, 0.0)))
    if not np.isfinite(arr).all():
        raise ValueError("混合矩阵含非有限值。")
    return max(row_err, col_err, neg_err)


# ---------------------------------------------------------------------------
# Stage 3: Decoupled Open-Quantum Channels (Stiefel Kraus / MCWF / Lindblad /
# Stinespring CNOT)
# ---------------------------------------------------------------------------


def stiefel_kraus_operators_np(raw_blocks: np.ndarray) -> np.ndarray:
    """Project ``r`` raw ``(n, n)`` complex matrices onto the Stiefel manifold.

    Stacks ``[A_0; ...; A_{r-1}]`` of shape ``(r * n, n)`` and performs reduced
    QR decomposition so ``sum_k K_k^H K_k = I_n`` identically to machine
    precision (``kraus_channel_cptp_axioms``).

    Args:
        raw_blocks: Complex array of shape ``(r, n, n)``.

    Returns:
        Complex Kraus operators of shape ``(r, n, n)`` satisfying
        ``sum_k K_k^H K_k = I_n``.

    """
    arr = np.asarray(raw_blocks, dtype=np.complex128)
    r_k, n, n2 = arr.shape
    if n != n2:
        raise ValueError("Kraus blocks must be square (r, n, n).")
    stacked = arr.reshape(r_k * n, n)
    q_stiefel, _ = np.linalg.qr(stacked, mode="reduced")
    return q_stiefel.reshape(r_k, n, n)


def kraus_channel_apply_np(
    rho: np.ndarray,
    kraus_ops: np.ndarray,
) -> np.ndarray:
    """Apply exact CPTP Kraus channel ``E(rho) = sum_k K_k rho K_k^H``.

    Args:
        rho: Hermitian positive-semidefinite density matrix of shape ``(n, n)``.
        kraus_ops: Stiefel Kraus operators of shape ``(r, n, n)``.

    Returns:
        Output density matrix of shape ``(n, n)`` preserving PSD and trace.

    """
    rho_arr = np.asarray(rho, dtype=np.complex128)
    k_arr = np.asarray(kraus_ops, dtype=np.complex128)
    return np.einsum("kab,bc,kdc->ad", k_arr, rho_arr, k_arr.conj())


def mcwf_single_step_np(
    psi: np.ndarray,
    kraus_ops: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Run one Monte Carlo Wave Function (MCWF) trajectory step.

    Samples branch ``k`` with exact probability ``p_k = ||K_k psi||^2 / ||psi||^2``
    and returns ``psi_out = (||psi|| / ||K_k psi||) * (K_k psi)`` so that
    ``E[|psi_out><psi_out|] = sum_k K_k |psi><psi| K_k^H`` identically
    (``mcwf_ensemble_equals_kraus_channel``).

    Args:
        psi: Complex 1D state vector of shape ``(n,)``.
        kraus_ops: Stiefel Kraus operators of shape ``(r, n, n)``.
        rng: NumPy random generator.

    Returns:
        Tuple ``(psi_out, branch_idx, branch_probs)``.

    """
    psi_arr = np.asarray(psi, dtype=np.complex128)
    peak = float(np.max(np.abs(psi_arr))) if psi_arr.size else 0.0
    if peak == 0.0:
        r_k = kraus_ops.shape[0]
        return np.zeros_like(psi_arr), 0, np.full(r_k, 1.0 / r_k, dtype=np.float64)
    if not math.isfinite(peak):
        raise ValueError("psi must contain only finite values.")

    psi_unit = psi_arr / peak
    psi_norm_scaled = float(np.linalg.norm(psi_unit))
    branches_scaled = np.einsum("kab,b->ka", kraus_ops, psi_unit)
    branch_norms_scaled = np.linalg.norm(branches_scaled, axis=-1)
    branch_peak = float(np.max(branch_norms_scaled)) if branch_norms_scaled.size else 0.0
    if branch_peak == 0.0:
        r_k = kraus_ops.shape[0]
        return np.zeros_like(psi_arr), 0, np.full(r_k, 1.0 / r_k, dtype=np.float64)
    branch_rel = branch_norms_scaled / branch_peak
    weights = branch_rel * branch_rel
    probs = weights / float(np.sum(weights))
    idx = int(rng.choice(len(probs), p=probs))
    chosen_norm_scaled = float(branch_norms_scaled[idx])
    if chosen_norm_scaled == 0.0:
        return np.zeros_like(psi_arr), idx, probs
    unit_out = branches_scaled[idx] / chosen_norm_scaled
    return (unit_out * psi_norm_scaled) * peak, idx, probs


def lindblad_dephasing_np(
    rho: np.ndarray,
    gamma: float,
    dt: float,
) -> np.ndarray:
    """Apply exact analytical Lindblad pure dephasing to density matrix ``rho``.

    Requires ``gamma >= 0`` and ``dt >= 0`` (enforcing the proved no-go theorem
    so dissipation can never run under a negative time step).

    Args:
        rho: Complex density matrix of shape ``(..., n, n)``.
        gamma: Non-negative dephasing rate ``gamma >= 0``.
        dt: Non-negative elapsed time ``dt >= 0``.

    Returns:
        Dephased density matrix of shape ``(..., n, n)``.

    """
    if gamma < 0.0 or dt < 0.0:
        raise ValueError(
            "Lindblad dephasing requires gamma >= 0 and dt >= 0 "
            "(negative-step dissipation causes strict exponential blowup).",
        )
    rho_arr = np.asarray(rho, dtype=np.complex128)
    n = rho_arr.shape[-1]
    decay = math.exp(-gamma * dt)
    mask = np.full((n, n), decay, dtype=np.float64)
    np.fill_diagonal(mask, 1.0)
    return rho_arr * mask


def stinespring_cnot_apply_np(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply lossless Stinespring CNOT unitary dilation on ``|psi>_S ⊗ |0>_E``.

    Implements ``U_SE (|psi>_S ⊗ |0>_E) = sum_k psi_k |k>_S ⊗ |k>_E``:
    the joint state ``psi_se`` has unit purity ``Tr(rho_SE^2) = 1`` and exact
    norm preservation, while tracing out environment ``E`` yields
    ``rho_S = diag(|psi_k|^2)`` identically
    (``stinespring_dilation_pure_and_partial_trace``).

    Args:
        psi: Complex 1D system state of shape ``(n,)``.

    Returns:
        Tuple ``(psi_se, rho_s_reduced)`` where ``psi_se`` has shape ``(n, n)``
        (indexed by ``(system, env)``) and ``rho_s_reduced`` has shape ``(n, n)``.

    """
    psi_arr = np.asarray(psi, dtype=np.complex128)
    n = psi_arr.shape[0]
    psi_se = np.zeros((n, n), dtype=np.complex128)
    idx = np.arange(n)
    psi_se[idx, idx] = psi_arr
    # Partial trace over environment axis (axis=1): rho_S = psi_se @ psi_se^H
    rho_s = psi_se @ psi_se.conj().T
    return psi_se, rho_s


# ---------------------------------------------------------------------------
# Stage 4: Exact-Calculus Fast-Sigmoid Mollifier → DisARM Antithetic Handoff
# ---------------------------------------------------------------------------


def fast_sigmoid_mollifier_np(
    u: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth Fast-Sigmoid mollifier ``F_beta(u)`` and exact derivative.

    Computes ``F_beta(u) = (1 + beta u / (1 + beta |u|)) / 2`` and its exact
    everywhere-differentiable derivative ``F_beta'(u) = beta / (2 (1 + beta |u|)^2)``
    with zero STE forward-backward mismatch (``fast_sigmoid_step_exact_hasDerivAt``).

    Args:
        u: Real input array of arbitrary shape.
        beta: Strictly positive sharpness parameter ``beta > 0``.

    Returns:
        Tuple ``(prob, deriv)`` of real arrays matching ``u.shape``.

    """
    if beta <= 0.0:
        raise ValueError("beta must be strictly positive.")
    u_arr = np.asarray(u, dtype=np.float64)
    denom = 1.0 + beta * np.abs(u_arr)
    prob = 0.5 * (1.0 + (beta * u_arr) / denom)
    deriv = 0.5 * beta / (denom * denom)
    return prob, deriv


def anneal_mollifier_beta(
    step: int,
    total_steps: int,
    beta_start: float = 2.0,
    beta_end: float = 64.0,
) -> float:
    """Compute exponential sharpness schedule ``beta(step)`` for Mollifier/DisARM."""
    if beta_start <= 0.0 or beta_end <= 0.0:
        raise ValueError("beta_start and beta_end must be strictly positive.")
    if total_steps <= 0:
        return beta_end
    progress = min(max(step / total_steps, 0.0), 1.0)
    return beta_start * ((beta_end / beta_start) ** progress)


def disarm_antithetic_grad_np(
    logits: np.ndarray,
    beta: float,
    loss_fn: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    num_samples: int = 1,
) -> np.ndarray:
    """Compute unbiased antithetic-coupled DisARM gradient w.r.t. ``logits``.

    Uses ``p = F_beta(logits)`` as Born Bernoulli firing probability and samples
    antithetic pairs ``b+ = I(u < p)``, ``b- = I(1 - u < p)`` with
    ``u ~ Uniform(0, 1)``. By exact antithetic coupling,
    ``E[0.5 * (L(b+) - L(b-)) * (b+ - b-) / min(p, 1 - p) * F_beta'(logits)]``
    equals ``d/d(logits) E_{b ~ Bern(p)}[L(b)]`` identically with zero STE bias
    and strictly reduced variance (``mollifier_to_disarm_handoff_exact``,
    ``antithetic_coupling_unbiased_and_variance_halved``).

    Args:
        logits: Real logit array of arbitrary shape.
        beta: Strictly positive mollifier sharpness ``beta > 0``.
        loss_fn: Scalar loss function accepting binary float array of ``logits.shape``.
        rng: NumPy random generator.
        num_samples: Number of antithetic Monte Carlo pairs to average.

    Returns:
        Unbiased gradient estimate of shape ``logits.shape``.

    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    probs, dprob_du = fast_sigmoid_mollifier_np(logits, beta)
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    min_p = np.minimum(p_clip, 1.0 - p_clip)

    grad_acc = np.zeros_like(probs, dtype=np.float64)
    for _ in range(num_samples):
        u = rng.uniform(0.0, 1.0, size=probs.shape)
        b_pos = (u < p_clip).astype(np.float64)
        b_neg = ((1.0 - u) < p_clip).astype(np.float64)
        diff_loss = float(loss_fn(b_pos)) - float(loss_fn(b_neg))
        grad_p = 0.5 * diff_loss * ((b_pos - b_neg) / min_p)
        grad_acc += grad_p * dprob_du
    return grad_acc / float(num_samples)


# ---------------------------------------------------------------------------
# End-to-End Composed Pipeline (Pure NumPy Reference)
# ---------------------------------------------------------------------------


def _normalize_mean_state_np(vec: np.ndarray) -> np.ndarray:
    """Scale-invariant normalization preserving exact-zero vectors (contract 060)."""
    vec_arr = np.asarray(vec, dtype=np.complex128)
    peak = float(np.max(np.abs(vec_arr))) if vec_arr.size else 0.0
    if peak == 0.0:
        return np.zeros_like(vec_arr)
    if not math.isfinite(peak):
        raise ValueError("Mean wave state must contain only finite values.")
    scaled = vec_arr / peak
    v_norm = float(np.linalg.norm(scaled))
    return scaled / v_norm if v_norm > 0.0 else np.zeros_like(vec_arr)


def compositional_synergy_step_np(
    psi: np.ndarray,
    k_kinetic: np.ndarray,
    v_potential: np.ndarray,
    q_raw: np.ndarray,
    m_raw: np.ndarray,
    b3_logits: np.ndarray,
    butterfly_logits: np.ndarray,
    kraus_raw: np.ndarray,
    cfg: CompositionalSynergyConfig,
    rng: np.random.Generator | None = None,
) -> CompositionalSynergyOutput:
    """Execute one end-to-end 4-stage compositional synergy block in pure NumPy.

    Strictly enforces the verified serial ordering:
    ``Stage 1 (Yoshida ∘ Low-Rank Exp) → Stage 2 (B_3 ∘ Butterfly) →
    Stage 3 (Decoupled Kraus/MCWF/Lindblad/Stinespring) →
    Stage 4 (Fast-Sigmoid Mollifier Gate)``.

    Args:
        psi: Complex wave tensor of shape ``(L, D)``.
        k_kinetic: Real kinetic dispersion of shape ``(L, D)``.
        v_potential: Real potential of shape ``(L, D)``.
        q_raw: Complex low-rank basis of shape ``(D, r)``.
        m_raw: Complex low-rank core of shape ``(r, r)``.
        b3_logits: Real ``B_3`` vertex logits of shape ``(6,)``.
        butterfly_logits: Real Butterfly logits of shape ``(num_stages, D // 2)``.
        kraus_raw: Complex raw Kraus blocks of shape ``(r_K, D, D)``.
        cfg: ``CompositionalSynergyConfig`` instance.
        rng: Optional NumPy RNG (used when ``dissipation_mode == "mcwf"``).

    Returns:
        ``CompositionalSynergyOutput`` containing evolved state and verified
        physical invariant diagnostics.

    """
    psi_in = np.asarray(psi, dtype=np.complex128)
    in_energy = float(np.sum(np.abs(psi_in) ** 2))

    # Stage 1: Exact unitary Yoshida 4th-order splitting followed by exact low-rank exp.
    psi_yoshida = yoshida_split_step_np(psi_in, k_kinetic, v_potential, cfg.dt)
    psi_unitary = low_rank_expm_apply_np(psi_yoshida, q_raw, m_raw, cfg.dt)
    unitary_energy = float(np.sum(np.abs(psi_unitary) ** 2))
    unitary_drift = abs(unitary_energy - in_energy) / max(in_energy, 1e-30)

    # Stage 2: Exact multiscale doubly-stochastic mixing (B_3 micro ∘ Butterfly macro).
    m_b3 = birkhoff_b3_matrix_np(b3_logits)
    m_but = butterfly_cascade_matrix_np(cfg.embed_dim, butterfly_logits)
    ds_err = max(doubly_stochastic_error_np(m_b3), doubly_stochastic_error_np(m_but))

    # Apply full 3x3 B_3 Birkhoff mixing across 3-channel blocks, then Butterfly on D.
    psi_micro = _birkhoff_b3_apply_np(psi_unitary, m_b3)
    psi_mixed = butterfly_cascade_apply_np(psi_micro, butterfly_logits)

    # Stage 3: Strictly decoupled open-quantum channel (NEVER inside Yoshida).
    kraus_ops = stiefel_kraus_operators_np(kraus_raw)
    rho_out: np.ndarray | None = None
    rho_trace: float | None = None
    rho_min_eig: float | None = None

    if cfg.dissipation_mode == "mcwf":
        gen = rng if rng is not None else np.random.default_rng(0)
        psi_open = np.empty_like(psi_mixed)
        for t_idx in range(psi_mixed.shape[0]):
            psi_open[t_idx], _, _ = mcwf_single_step_np(
                psi_mixed[t_idx], kraus_ops, gen,
            )
    elif cfg.dissipation_mode == "kraus":
        # Mean token pure density matrix evolved by exact Stiefel Kraus CPTP.
        vec_unit = _normalize_mean_state_np(psi_mixed.mean(axis=0))
        rho_in = np.outer(vec_unit, vec_unit.conj())
        rho_out = kraus_channel_apply_np(rho_in, kraus_ops)
        rho_trace = float(np.real(np.trace(rho_out)))
        rho_h = 0.5 * (rho_out + rho_out.conj().T)
        rho_min_eig = float(np.min(np.linalg.eigvalsh(rho_h)))
        # Coherent Kraus-contracted wave branch (||K_0 psi|| <= ||psi||).
        psi_open = np.einsum("ab,lb->la", kraus_ops[0], psi_mixed)
    elif cfg.dissipation_mode == "lindblad":
        vec_unit = _normalize_mean_state_np(psi_mixed.mean(axis=0))
        rho_in = np.outer(vec_unit, vec_unit.conj())
        rho_out = lindblad_dephasing_np(rho_in, cfg.dephasing_gamma, cfg.dt)
        rho_trace = float(np.real(np.trace(rho_out)))
        rho_h = 0.5 * (rho_out + rho_out.conj().T)
        rho_min_eig = float(np.min(np.linalg.eigvalsh(rho_h)))
        decay = math.exp(-cfg.dephasing_gamma * cfg.dt)
        psi_open = decay * psi_mixed
    else:
        # Stinespring lossless unitary CNOT dilation on mean state.
        vec_unit = _normalize_mean_state_np(psi_mixed.mean(axis=0))
        _, rho_out = stinespring_cnot_apply_np(vec_unit)
        rho_trace = float(np.real(np.trace(rho_out)))
        rho_h = 0.5 * (rho_out + rho_out.conj().T)
        rho_min_eig = float(np.min(np.linalg.eigvalsh(rho_h)))
        psi_open = psi_mixed

    # Stage 4: Exact-calculus Fast-Sigmoid mollifier convex gate in (0, 1).
    energy_margin = np.real(psi_open * psi_open.conj()) - np.mean(
        np.real(psi_open * psi_open.conj()),
        axis=-1,
        keepdims=True,
    )
    gate_prob, gate_deriv = fast_sigmoid_mollifier_np(energy_margin, cfg.mollifier_beta)
    psi_out = (1.0 - gate_prob) * psi_mixed + gate_prob * psi_open
    # 分量各自取凸组合并不保证向量收缩，在每个位置单独约束最终读出。
    limit = np.linalg.norm(psi_mixed, axis=-1, keepdims=True)
    actual = np.linalg.norm(psi_out, axis=-1, keepdims=True)
    psi_out *= np.divide(limit, actual, out=np.ones_like(actual), where=actual > limit)

    out_energy = float(np.sum(np.abs(psi_out) ** 2))
    energy_ratio = out_energy / in_energy if in_energy > 0.0 else 0.0

    return CompositionalSynergyOutput(
        output=psi_out,
        unitary_state=psi_unitary,
        mixed_state=psi_mixed,
        gate_prob=gate_prob,
        gate_deriv=gate_deriv,
        unitary_energy_drift=unitary_drift,
        doubly_stochastic_error=ds_err,
        energy_ratio=energy_ratio,
        density_matrix=rho_out,
        density_trace=rho_trace,
        density_min_eig=rho_min_eig,
    )


def compositional_synergy_stack_np(
    psi: np.ndarray,
    layer_params: list[dict[str, np.ndarray]],
    cfg: CompositionalSynergyConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[CompositionalSynergyOutput]]:
    """Run an arbitrary-depth ``K``-layer stack of compositional synergy blocks.

    Args:
        psi: Initial complex state of shape ``(L, D)``.
        layer_params: List of ``K`` dicts, each providing ``k_kinetic``,
            ``v_potential``, ``q_raw``, ``m_raw``, ``b3_logits``,
            ``butterfly_logits``, and ``kraus_raw``.
        cfg: Shared ``CompositionalSynergyConfig``.
        rng: Optional NumPy random generator.

    Returns:
        Tuple ``(final_state, per_layer_outputs)``.

    """
    h = np.asarray(psi, dtype=np.complex128)
    outputs: list[CompositionalSynergyOutput] = []
    generator = rng
    if generator is None and cfg.dissipation_mode == "mcwf":
        generator = np.random.default_rng(0)
    for params in layer_params:
        step_out = compositional_synergy_step_np(
            psi=h,
            k_kinetic=params["k_kinetic"],
            v_potential=params["v_potential"],
            q_raw=params["q_raw"],
            m_raw=params["m_raw"],
            b3_logits=params["b3_logits"],
            butterfly_logits=params["butterfly_logits"],
            kraus_raw=params["kraus_raw"],
            cfg=cfg,
            rng=generator,
        )
        outputs.append(step_out)
        h = step_out.output
    return h, outputs


# ---------------------------------------------------------------------------
# PyTorch nn.Module implementations (guarded by HAS_TORCH)
# ---------------------------------------------------------------------------

if HAS_TORCH:

    @torch.no_grad()
    def _mixing_error(probs: torch.Tensor, b3: torch.Tensor | None = None) -> float:
        """实测各蝶形 2×2 因子及可选 B₃ 的行列和、非负性，避免展开稠密乘积。"""
        weights = torch.stack((probs, 1 - probs), dim=-1)
        # 每个蝶形因子的两行、两列都是这对权重的一个排列。
        errors = [(weights.sum(-1) - 1).abs().amax(), (-weights).clamp_min(0).amax()]
        if b3 is not None:
            errors.extend((
                (b3.sum(-1) - 1).abs().amax(),
                (b3.sum(-2) - 1).abs().amax(),
                (-b3).clamp_min(0).amax(),
            ))
        residual = torch.stack(errors).amax()
        if residual.is_cuda:
            torch._assert_async(torch.isfinite(residual), "混合矩阵含非有限值。")
        elif not torch.isfinite(residual):
            raise ValueError("混合矩阵含非有限值。")
        return residual

    def _complex_pair(real, imag):
        if real.dtype in (torch.float16, torch.bfloat16):
            real, imag = real.float(), imag.float()
        return torch.complex(real, imag)


    class YoshidaLowRankUnitaryLayer(nn.Module):
        """Stage 1: Yoshida 4th-order splitting composed with exact low-rank exp."""

        def __init__(self, embed_dim: int, low_rank: int, dt: float) -> None:
            """Initialize kinetic dispersion, potential, and low-rank generator."""
            super().__init__()
            self.embed_dim = embed_dim
            self.low_rank = low_rank
            self.dt = dt
            self.k_scale = nn.Parameter(torch.ones(embed_dim))
            self.v_pot = nn.Parameter(torch.zeros(embed_dim))
            self.q_real = nn.Parameter(torch.randn(embed_dim, low_rank) * 0.1)
            self.q_imag = nn.Parameter(torch.randn(embed_dim, low_rank) * 0.1)
            self.m_real = nn.Parameter(torch.randn(low_rank, low_rank) * 0.1)
            self.m_imag = nn.Parameter(torch.randn(low_rank, low_rank) * 0.1)

        def _strang_step(self, psi: torch.Tensor, step_dt: float) -> torch.Tensor:
            seq_len = psi.shape[-2]
            freqs = torch.fft.fftfreq(seq_len, device=psi.device, dtype=psi.real.dtype)
            k_disp = (freqs[:, None] ** 2) * self.k_scale[None, :]
            half_k = torch.exp((-0.5j * step_dt) * k_disp)
            pot = torch.exp((-1.0j * step_dt) * self.v_pot.to(psi.real.dtype))

            psi_k = torch.fft.fft(psi, dim=-2, norm="ortho")
            psi_half = torch.fft.ifft(psi_k * half_k, dim=-2, norm="ortho")
            psi_mid = psi_half * pot
            psi_mid_k = torch.fft.fft(psi_mid, dim=-2, norm="ortho")
            return torch.fft.ifft(psi_mid_k * half_k, dim=-2, norm="ortho")

        def forward(self, psi: torch.Tensor) -> torch.Tensor:
            """Apply strictly unitary Yoshida ∘ low-rank matrix exponential."""
            w1, w0 = yoshida_4th_order_weights()
            out = self._strang_step(psi, w1 * self.dt)
            out = self._strang_step(out, w0 * self.dt)
            out = self._strang_step(out, w1 * self.dt)

            q_raw = _complex_pair(self.q_real, self.q_imag)
            q_mat, _ = torch.linalg.qr(q_raw, mode="reduced")
            m_raw = _complex_pair(self.m_real, self.m_imag)
            m_herm = 0.5 * (m_raw + m_raw.conj().transpose(-2, -1))
            exp_m = torch.linalg.matrix_exp((-1.0j * self.dt) * m_herm)
            eye_r = torch.eye(self.low_rank, device=psi.device, dtype=exp_m.dtype)
            delta_exp = exp_m - eye_r

            proj = torch.matmul(out, q_mat.conj())
            update = torch.matmul(
                torch.matmul(proj, delta_exp.transpose(-2, -1)),
                q_mat.transpose(-2, -1),
            )
            return out + update

    class MultiscaleBirkhoffButterflyMixer(nn.Module):
        """Stage 2: Zero-iteration exact B_3 vertex mixture ∘ Butterfly cascade."""

        def __init__(self, embed_dim: int) -> None:
            """Initialize S_3 vertex logits and O(log D) butterfly stage logits."""
            super().__init__()
            self.embed_dim = embed_dim
            self.num_stages = max(1, math.ceil(math.log2(max(embed_dim, 2))))
            # 打破全零对称锁死：B_3 顶点 logits 非均匀且蝶形默认偏置 ln(3)（c=0.75，满秩双随机）。
            self.b3_logits = nn.Parameter(
                torch.tensor([1.0, 0.2, 0.1, -0.1, -0.2, -0.3]),
            )
            self.butterfly_logits = nn.Parameter(
                torch.full((self.num_stages, max(1, embed_dim // 2)), math.log(3.0)),
            )
            self.register_buffer(
                "s3_basis",
                torch.tensor(_S3_BASIS_NP, dtype=torch.float32),
            )

        def forward(self, psi: torch.Tensor, *, return_error: bool = False):
            """保留仅返回张量的接口，诊断模式同时返回实际使用的因子残差。"""
            b3_w = torch.softmax(self.b3_logits.to(psi.real.dtype), dim=-1)
            m_b3 = torch.einsum("k,kij->ij", b3_w, self.s3_basis.to(psi.real.dtype))
            dim = self.embed_dim
            if dim < 3:
                streams = torch.stack([psi, psi.conj(), 1.0j * psi], dim=0)
                mixed_real = torch.einsum("ij,j...->i...", m_b3, streams.real)[0]
                mixed_imag = torch.einsum("ij,j...->i...", m_b3, streams.imag)[0]
                out = torch.complex(mixed_real, mixed_imag)
            else:
                n_triplets = dim // 3
                head_dim = n_triplets * 3
                head = psi[..., :head_dim].reshape(*psi.shape[:-1], n_triplets, 3)
                head_real = torch.einsum("ij,...nj->...ni", m_b3, head.real).reshape(
                    *psi.shape[:-1], head_dim
                )
                head_imag = torch.einsum("ij,...nj->...ni", m_b3, head.imag).reshape(
                    *psi.shape[:-1], head_dim
                )
                head_mix = torch.complex(head_real, head_imag)
                out = (
                    head_mix
                    if head_dim == dim
                    else torch.cat([head_mix, psi[..., head_dim:]], dim=-1)
                )

            probs = torch.sigmoid(self.butterfly_logits)
            if return_error:
                error = _mixing_error(probs, m_b3)
            for s in range(self.num_stages):
                stride = 1 << s
                if stride >= dim:
                    stride = (stride % max(dim - 1, 1)) + 1
                used = [False] * dim
                next_out = out.clone()
                pair_idx = 0
                for i in range(dim):
                    j = i + stride
                    if not used[i] and j < dim and not used[j]:
                        c = probs[s, pair_idx % probs.shape[1]]
                        xi = out[..., i]
                        xj = out[..., j]
                        next_out[..., i] = c * xi + (1.0 - c) * xj
                        next_out[..., j] = (1.0 - c) * xi + c * xj
                        used[i] = True
                        used[j] = True
                        pair_idx += 1
                out = next_out
            return (out, error) if return_error else out

    class StiefelKrausChannelLayer(nn.Module):
        """Stage 3: Decoupled Stiefel Kraus CPTP channel (sum K_k^H K_k = I)."""

        def __init__(self, embed_dim: int, kraus_rank: int) -> None:
            """Initialize raw Kraus blocks projected onto Stiefel manifold via QR."""
            super().__init__()
            self.embed_dim = embed_dim
            self.kraus_rank = kraus_rank
            self.k_real = nn.Parameter(
                torch.randn(kraus_rank, embed_dim, embed_dim) * 0.1,
            )
            self.k_imag = nn.Parameter(
                torch.randn(kraus_rank, embed_dim, embed_dim) * 0.1,
            )

        def kraus_operators(self) -> torch.Tensor:
            """Return exact Stiefel Kraus operators of shape ``(r_K, D, D)``."""
            raw = _complex_pair(self.k_real, self.k_imag)
            stacked = raw.reshape(self.kraus_rank * self.embed_dim, self.embed_dim)
            q_stiefel, _ = torch.linalg.qr(stacked, mode="reduced")
            return q_stiefel.reshape(self.kraus_rank, self.embed_dim, self.embed_dim)

        def forward(self, psi: torch.Tensor) -> torch.Tensor:
            """Apply leading contractive Kraus branch ``K_0 psi``."""
            k_ops = self.kraus_operators()
            return torch.matmul(psi, k_ops[0].transpose(-2, -1))

    class MollifierDisARMGate(nn.Module):
        """Stage 4: Exact-calculus Fast-Sigmoid mollifier gate (zero STE bias)."""

        def __init__(self, beta: float = 4.0) -> None:
            """Initialize mollifier sharpness ``beta > 0``."""
            super().__init__()
            if beta <= 0.0:
                raise ValueError("beta must be strictly positive.")
            self.beta = beta

        def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute ``F_beta(u)`` and exact analytical derivative ``F_beta'(u)``."""
            denom = 1.0 + self.beta * torch.abs(u)
            prob = 0.5 * (1.0 + (self.beta * u) / denom)
            deriv = 0.5 * self.beta / (denom * denom)
            return prob, deriv

    class CompositionalSynergyBlock(nn.Module):
        """End-to-end formally verified 4-stage compositional synergy block."""

        def __init__(self, cfg: CompositionalSynergyConfig) -> None:
            """Initialize all four decoupled stages."""
            super().__init__()
            self.cfg = cfg
            self.stage1_unitary = YoshidaLowRankUnitaryLayer(
                embed_dim=cfg.embed_dim,
                low_rank=cfg.low_rank,
                dt=cfg.dt,
            )
            self.stage2_mixer = MultiscaleBirkhoffButterflyMixer(cfg.embed_dim)
            self.stage3_kraus = StiefelKrausChannelLayer(
                embed_dim=cfg.embed_dim,
                kraus_rank=cfg.kraus_rank,
            )
            self.stage4_gate = MollifierDisARMGate(beta=cfg.mollifier_beta)

        @staticmethod
        def _safe_complex_norm(
            z: torch.Tensor, dim: int = -1, keepdim: bool = False
        ) -> torch.Tensor:
            sq = (z.real.square() + z.imag.square()).sum(dim=dim, keepdim=keepdim)
            pos = sq > 0
            safe_sq = torch.where(pos, sq, torch.ones_like(sq))
            return torch.where(pos, torch.sqrt(safe_sq), torch.zeros_like(sq))

        def _open_channel(self, psi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            """开放量子通道分支与密度矩阵诊断（对齐 NumPy 参考实现）。

            在 ``mode == "kraus"`` 下，密度矩阵 ``rho`` 对全部 ``r_K`` 个 Kraus 算符求和
            （精确 CPTP ``∑_k K_k ρ K_k†``）；纯态波函数支路仅返回主收缩支路 ``K_0 ψ``，
            以保证 ``||K_0 ψ|| ≤ ||ψ||``（直接相加 ``∑_k K_k ψ`` 不保持收缩/保迹）。
            """
            mode = self.cfg.dissipation_mode
            if mode == "mcwf":
                ops = self.stage3_kraus.kraus_operators()
                with torch.no_grad():
                    psi_peak = torch.maximum(psi.real.abs(), psi.imag.abs()).amax(
                        dim=-1, keepdim=True
                    )
                    safe_peak = torch.where(
                        psi_peak > 0, psi_peak, torch.ones_like(psi_peak)
                    )
                psi_scaled = psi / safe_peak
                branches_scaled = torch.einsum("kij,...j->...ki", ops, psi_scaled)
                sizes_scaled = self._safe_complex_norm(branches_scaled, dim=-1)
                # 按 Born 权重抽一条轨迹（先按分支最大值缩放防极小态下溢）。离散抽样不参与反向传播。
                with torch.no_grad():
                    branch_peak = sizes_scaled.amax(dim=-1, keepdim=True)
                    rel = sizes_scaled / torch.where(
                        branch_peak > 0, branch_peak, torch.ones_like(branch_peak)
                    )
                    weights = rel.square()
                    weights = torch.where(
                        weights.sum(-1, keepdim=True) > 0,
                        weights,
                        torch.ones_like(weights),
                    )
                    idx = torch.multinomial(weights.reshape(-1, ops.shape[0]), 1)
                    idx = idx.reshape(*psi.shape[:-1], 1)
                chosen_scaled = branches_scaled.gather(
                    -2, idx.unsqueeze(-1).expand(*idx.shape, psi.shape[-1])
                ).squeeze(-2)
                norm_scaled = sizes_scaled.gather(-1, idx)
                scale_scaled = self._safe_complex_norm(psi_scaled, dim=-1, keepdim=True)
                out = (
                    chosen_scaled
                    / torch.where(
                        norm_scaled > 0, norm_scaled, torch.ones_like(norm_scaled)
                    )
                ) * (scale_scaled * psi_peak)
                if self.cfg.differentiable_mcwf:
                    # 直通估计保留抽中的前向轨迹，额外传播 Born 概率的代理梯度。
                    probs = sizes_scaled.square()
                    probs = probs / torch.where(probs.sum(-1, keepdim=True) > 0,
                                                probs.sum(-1, keepdim=True), 1.)
                    norms = sizes_scaled.detach().unsqueeze(-1)
                    states = branches_scaled.detach() / torch.where(norms > 0, norms, 1.)
                    proxy = ((probs - probs.detach()).unsqueeze(-1) * states).sum(-2)
                    out = out + proxy * (scale_scaled * psi_peak).detach()
                return out, None

            # 每个样本以各位置的平均波函数构造密度矩阵（按峰值缩放防下溢）。均值为零时保留零矩阵。
            vec = psi.mean(dim=-2)
            with torch.no_grad():
                peak = torch.maximum(vec.real.abs(), vec.imag.abs()).amax(
                    dim=-1, keepdim=True
                )
                safe_peak = torch.where(peak > 0, peak, torch.ones_like(peak))
            vec_scaled = vec / safe_peak
            norm = self._safe_complex_norm(vec_scaled, dim=-1, keepdim=True)
            vec = vec_scaled / torch.where(norm > 0, norm, torch.ones_like(norm))
            if mode == "kraus":
                ops = self.stage3_kraus.kraus_operators()
                evolved = torch.einsum("kij,...j->...ki", ops, vec)
                rho = evolved.transpose(-2, -1) @ evolved.conj()
                return psi @ ops[0].T, rho
            diagonal = torch.diag_embed(vec.abs().square()).to(psi.dtype)
            if mode == "lindblad":
                decay = math.exp(-self.cfg.dephasing_gamma * self.cfg.dt)
                rho = vec.unsqueeze(-1) * vec.conj().unsqueeze(-2)
                return decay * psi, decay * rho + (1 - decay) * diagonal
            if mode == "stinespring":
                return psi, diagonal
            raise ValueError(f"未知耗散模式 {mode}")

        def forward(self, x: torch.Tensor) -> CompositionalSynergyOutput:
            with torch.autocast(x.device.type, enabled=False):
                original = x.dtype
                if original in (torch.float16, torch.bfloat16):
                    x = x.float()
                elif original == getattr(torch, "complex32", None):
                    x = x.to(torch.complex64)
                result = self._evolve(x)
                if original in (torch.float16, torch.bfloat16):
                    result = replace(result, output=result.output.to(original))
                return result

        def _evolve(self, x: torch.Tensor) -> CompositionalSynergyOutput:
            """Execute ``Stage 1 → Stage 2 → Stage 3 → Stage 4``."""
            if self.cfg.interface == "real_imag" and x.shape[-1] != 2:
                raise ValueError(
                    f"real_imag interface requires last dimension 2, got {x.shape[-1]}"
                )
            psi = (
                torch.complex(x[..., 0], x[..., 1])
                if self.cfg.interface == "real_imag"
                else x
            )
            in_e = (psi.real**2 + psi.imag**2).sum().detach()

            psi_u = self.stage1_unitary(psi)
            u_e = (psi_u.real**2 + psi_u.imag**2).sum().detach()
            u_drift = abs(u_e - in_e) / in_e.clamp_min(1e-30)

            psi_m, ds_error = self.stage2_mixer(psi_u, return_error=True)
            psi_k, rho = self._open_channel(psi_m)
            trace = min_eig = None
            if rho is not None:
                # 矩阵保留每个样本，标量报告批次中最小的迹和最小特征值。
                with torch.no_grad():
                    trace = rho.diagonal(dim1=-2, dim2=-1).real.sum(-1).amin()
                    min_eig = torch.linalg.eigvalsh(0.5 * (rho + rho.mH)).amin()

            energy = psi_k.real**2 + psi_k.imag**2
            margin = energy - energy.mean(dim=-1, keepdim=True)
            gate_p, gate_d = self.stage4_gate(margin)
            out_c = (1.0 - gate_p) * psi_m + gate_p * psi_k
            limit = torch.linalg.vector_norm(psi_m, dim=-1, keepdim=True)
            actual = torch.linalg.vector_norm(out_c, dim=-1, keepdim=True)
            over = actual > limit
            out_c = out_c * torch.where(over, limit / torch.where(over, actual, 1.0), 1.0)

            out_e = (out_c.real**2 + out_c.imag**2).sum().detach()
            ratio = out_e / torch.where(in_e > 0, in_e, 1.)
            out_final = (
                torch.stack([out_c.real, out_c.imag], dim=-1)
                if self.cfg.interface == "real_imag"
                else out_c
            )
            return CompositionalSynergyOutput(
                output=out_final,
                unitary_state=psi_u,
                mixed_state=psi_m,
                gate_prob=gate_p,
                gate_deriv=gate_d,
                unitary_energy_drift=u_drift,
                doubly_stochastic_error=ds_error,
                density_matrix=rho,
                density_trace=trace,
                density_min_eig=min_eig,
                energy_ratio=ratio,
            )

    class CompositionalSynergyStack(nn.Module):
        """Arbitrary-depth ``K``-layer stack of ``CompositionalSynergyBlock``."""

        def __init__(
            self,
            num_layers: int,
            cfg: CompositionalSynergyConfig,
        ) -> None:
            """Initialize ``num_layers`` stacked synergy blocks."""
            super().__init__()
            if num_layers <= 0:
                raise ValueError("num_layers must be positive.")
            self.layers = nn.ModuleList(
                [CompositionalSynergyBlock(cfg) for _ in range(num_layers)],
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Run ``K`` stacked blocks with provable ``l^2`` energy stability."""
            h = x
            for layer in self.layers:
                h = layer(h).output
            return h
