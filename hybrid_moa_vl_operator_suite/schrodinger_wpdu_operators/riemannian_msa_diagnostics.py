"""Riemannian Metric Similarity Analysis (MSA) Diagnostics for Hybrid Operators.

Implements the pullback Riemannian metric, Spectral Ratio pseudodistance, and
Fisher–Rao statistical manifold metric from Cayco-Gajic & Pellegrino
(NeurIPS 2026, arXiv:2603.28764), verified in ``RiemannianMSAGeometry.lean``,
``RiemannianMSAOriAxioms.lean``, and ``RiemannianMSAThryRemedies.lean``:

1. **Pullback Riemannian Metric**: ``G(p) = J(p)^T J(p)`` (spatial manifold
   ``M`` or graph-embedded input-time manifold ``M' = M x R_+``).
2. **Spectral Ratio Pseudodistance & Zero-Ridge Common-Support Projection**:
   ``d_SR(G, G') = 1 - sqrt(lambda_min / lambda_max) in [0, 1]`` on SPD cones
   or zero-ridge common support subspaces, preserving exact conformal and
   coordinate invariance.
3. **Graph-Embedded Input-Time Pullback Metric**: Augments ``phi(p, t)`` to
   ``(phi(p, t), alpha * t)`` so ``G_tt = ||dh/dt||^2 + alpha^2 >= alpha^2 > 0``,
   eliminating SPD degeneracy at LNN equilibrium attractors.
4. **SNN Bernoulli Fisher–Rao Statistical Manifold Metric**:
   ``G_FR(u) = J_p(u)^T diag(1 / (p_i (1 - p_i))) J_p(u)``, natively comparing
   stochastic/spiking SNN geometries without differentiating Heaviside jumps.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .snn_lnn_hybrid_operator import (
    event_triggered_lnn_step_np,
    liquid_exact_step_np,
)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional dependency guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass(frozen=True)
class MSADiagnosticConfig:
    """Configuration for pullback-metric MSA diagnostics.

    Attributes:
        fd_eps: Central finite-difference step size for numerical Jacobians.
        spd_ridge: Non-negative Tikhonov ridge added to ``G`` when requested.
        dt_eps: Finite-difference step along the time coordinate for ``M'``.

    """

    fd_eps: float = 1e-5
    spd_ridge: float = 1e-9
    dt_eps: float = 1e-5

    def __post_init__(self) -> None:
        """Validate finite positive step sizes and finite non-negative ridge."""
        if not math.isfinite(self.fd_eps) or self.fd_eps <= 0.0:
            raise ValueError("fd_eps must be finite and strictly positive.")
        if not math.isfinite(self.spd_ridge) or self.spd_ridge < 0.0:
            raise ValueError("spd_ridge must be finite and non-negative.")
        if not math.isfinite(self.dt_eps) or self.dt_eps <= 0.0:
            raise ValueError("dt_eps must be finite and strictly positive.")


@dataclass
class MSADiagnosticResult:
    """Global and pointwise Metric Similarity Analysis diagnostics."""

    msa_distance: float
    msa_similarity: float
    pointwise_distances: np.ndarray
    min_eig_ratios: np.ndarray
    max_condition_number: float


def pullback_metric_from_jacobian_np(
    jacobian: np.ndarray,
    ridge: float = 0.0,
) -> np.ndarray:
    """Compute SPD pullback metric ``G = J^T J + ridge * I`` from Jacobian ``J``.

    Args:
        jacobian: Matrix of shape ``(N, m)`` (real or complex; uses ``J^H J``
            real part if complex).
        ridge: Non-negative diagonal regularization for rank-deficient maps.

    Returns:
        Symmetric matrix ``G`` of shape ``(m, m)``.

    """
    if not math.isfinite(ridge) or ridge < 0.0:
        raise ValueError("ridge must be finite and non-negative.")
    j_arr = np.asarray(jacobian)
    if j_arr.ndim != 2:
        raise ValueError(f"Expected 2D Jacobian (N, m), got shape {j_arr.shape}.")
    if np.iscomplexobj(j_arr):
        gram = np.real(j_arr.conj().T @ j_arr)
    else:
        j_real = j_arr.astype(np.float64)
        gram = j_real.T @ j_real
    gram = 0.5 * (gram + gram.T)
    if ridge > 0.0:
        gram = gram + ridge * np.eye(gram.shape[0], dtype=np.float64)
    return gram


def numerical_jacobian_np(
    fn: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Estimate Jacobian ``J(p)`` via second-order central finite differences.

    Args:
        fn: Mapping from 1D coordinate vector ``p`` of shape ``(m,)`` to state
            vector (any shape, flattened to ``(N,)``).
        point: Input manifold coordinate ``p`` of shape ``(m,)``.
        eps: Positive perturbation step size.

    Returns:
        Jacobian array of shape ``(N, m)``.

    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and strictly positive.")
    p = np.asarray(point, dtype=np.float64).reshape(-1)
    dim_m = p.shape[0]
    y0 = np.asarray(fn(p)).reshape(-1)
    dtype = np.complex128 if np.iscomplexobj(y0) else np.float64
    jac = np.empty((y0.shape[0], dim_m), dtype=dtype)
    for idx in range(dim_m):
        delta = np.zeros(dim_m, dtype=np.float64)
        delta[idx] = eps
        y_plus = np.asarray(fn(p + delta)).reshape(-1)
        y_minus = np.asarray(fn(p - delta)).reshape(-1)
        jac[:, idx] = (y_plus - y_minus) / (2.0 * eps)
    return jac


def pullback_metric_np(
    fn: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    eps: float = 1e-5,
    ridge: float = 1e-9,
) -> np.ndarray:
    """Compute pullback Riemannian metric ``G(p) = J(p)^T J(p)`` at ``point``."""
    jac = numerical_jacobian_np(fn, point, eps=eps)
    return pullback_metric_from_jacobian_np(jac, ridge=ridge)


def input_time_pullback_metric_np(
    dyn_fn: Callable[[np.ndarray, float], np.ndarray],
    point: np.ndarray,
    time_t: float,
    eps: float | None = None,
    dt_eps: float | None = None,
    ridge: float | None = None,
    cfg: MSADiagnosticConfig | None = None,
) -> np.ndarray:
    """Compute ``(m+1) x (m+1)`` input-time pullback metric on ``M' = M x R_+``.

    Captures both spatial representation geometry and local velocity field
    dynamics simultaneously (Cayco-Gajic & Pellegrino, Sec. 3.2).

    Args:
        dyn_fn: Dynamical rollout mapping ``(p, t) -> state``.
        point: Spatial input coordinate ``p`` of shape ``(m,)``.
        time_t: Positive evaluation time ``t >= dt_eps``.
        eps: Spatial finite-difference step (defaults to ``cfg.fd_eps`` or ``1e-5``).
        dt_eps: Temporal finite-difference step (defaults to ``cfg.dt_eps`` or ``1e-5``).
        ridge: Non-negative SPD ridge (defaults to ``cfg.spd_ridge`` or ``1e-9``).
        cfg: Optional ``MSADiagnosticConfig`` supplying default tolerances.

    Returns:
        Symmetric ``(m + 1, m + 1)`` pullback metric matrix.

    """
    eff_eps = (cfg.fd_eps if cfg is not None else 1e-5) if eps is None else float(eps)
    eff_dt_eps = (
        (cfg.dt_eps if cfg is not None else 1e-5) if dt_eps is None else float(dt_eps)
    )
    eff_ridge = (
        (cfg.spd_ridge if cfg is not None else 1e-9) if ridge is None else float(ridge)
    )
    if (
        not math.isfinite(eff_eps)
        or eff_eps <= 0.0
        or not math.isfinite(eff_dt_eps)
        or eff_dt_eps <= 0.0
    ):
        raise ValueError("eps and dt_eps must be finite and strictly positive.")
    if not math.isfinite(time_t) or time_t < eff_dt_eps:
        raise ValueError("time_t must be finite and >= dt_eps for central time differences.")
    p = np.asarray(point, dtype=np.float64).reshape(-1)
    j_space = numerical_jacobian_np(lambda x: dyn_fn(x, time_t), p, eps=eff_eps)
    y_plus = np.asarray(dyn_fn(p, time_t + eff_dt_eps)).reshape(-1, 1)
    y_minus = np.asarray(dyn_fn(p, time_t - eff_dt_eps)).reshape(-1, 1)
    j_time = (y_plus - y_minus) / (2.0 * eff_dt_eps)
    j_full = np.concatenate([j_space, j_time], axis=1)
    return pullback_metric_from_jacobian_np(j_full, ridge=eff_ridge)


def graph_input_time_pullback_metric_np(
    dyn_fn: Callable[[np.ndarray, float], np.ndarray],
    point: np.ndarray,
    time_t: float,
    time_anchor_alpha: float = 1.0,
    eps: float | None = None,
    dt_eps: float | None = None,
    cfg: MSADiagnosticConfig | None = None,
) -> np.ndarray:
    """Compute zero-ridge graph-embedded input-time pullback metric.

    Implements Remedy #2a (``graph_embedding_time_pullback_posDef``): maps
    ``(p, t) -> (dyn_fn(p, t), alpha * t)`` with ``alpha > 0``, ensuring
    ``G_tt = ||dh/dt||^2 + alpha^2 >= alpha^2 > 0`` and strict SPD even at
    LNN equilibrium attractors where ``dh/dt = 0``.

    Args:
        dyn_fn: Dynamical rollout mapping ``(p, t) -> state``.
        point: Spatial input coordinate ``p`` of shape ``(m,)``.
        time_t: Positive evaluation time ``t >= dt_eps``.
        time_anchor_alpha: Strictly positive time-anchor scale ``alpha > 0``.
        eps: Spatial finite-difference step (defaults to ``cfg.fd_eps`` or ``1e-5``).
        dt_eps: Temporal finite-difference step (defaults to ``cfg.dt_eps`` or ``1e-5``).
        cfg: Optional ``MSADiagnosticConfig`` supplying default step sizes.

    Returns:
        Zero-ridge symmetric ``(m + 1, m + 1)`` SPD pullback metric matrix.

    """
    eff_eps = (cfg.fd_eps if cfg is not None else 1e-5) if eps is None else float(eps)
    eff_dt_eps = (
        (cfg.dt_eps if cfg is not None else 1e-5) if dt_eps is None else float(dt_eps)
    )
    if not math.isfinite(time_anchor_alpha) or time_anchor_alpha <= 0.0:
        raise ValueError("time_anchor_alpha must be finite and strictly positive.")
    if (
        not math.isfinite(eff_eps)
        or eff_eps <= 0.0
        or not math.isfinite(eff_dt_eps)
        or eff_dt_eps <= 0.0
    ):
        raise ValueError("eps and dt_eps must be finite and strictly positive.")
    if not math.isfinite(time_t) or time_t < eff_dt_eps:
        raise ValueError("time_t must be finite and >= dt_eps for central time differences.")
    p = np.asarray(point, dtype=np.float64).reshape(-1)
    j_space = numerical_jacobian_np(lambda x: dyn_fn(x, time_t), p, eps=eff_eps)
    y_plus = np.asarray(dyn_fn(p, time_t + eff_dt_eps)).reshape(-1, 1)
    y_minus = np.asarray(dyn_fn(p, time_t - eff_dt_eps)).reshape(-1, 1)
    j_time = (y_plus - y_minus) / (2.0 * eff_dt_eps)
    dim_m = j_space.shape[1]
    top = np.concatenate([j_space, j_time], axis=1)
    bottom = np.zeros((1, dim_m + 1), dtype=top.dtype)
    bottom[0, dim_m] = time_anchor_alpha
    j_aug = np.concatenate([top, bottom], axis=0)
    return pullback_metric_from_jacobian_np(j_aug, ridge=0.0)


def spectral_ratio_distance_np(
    metric_g1: np.ndarray,
    metric_g2: np.ndarray,
    ridge: float = 0.0,
) -> tuple[float, float, float]:
    """Compute Spectral Ratio distance ``d_SR(G1, G2) = 1 - sqrt(l_min / l_max)``.

    Solves the symmetric-definite generalized eigenproblem ``G1 v = lambda G2 v``.

    Args:
        metric_g1: First SPD metric matrix ``(m, m)``.
        metric_g2: Second SPD metric matrix ``(m, m)``.
        ridge: Optional non-negative diagonal stabilization added to both.

    Returns:
        Tuple ``(d_sr, lambda_min, lambda_max)``.

    """
    if not math.isfinite(ridge) or ridge < 0.0:
        raise ValueError("ridge must be finite and non-negative.")
    g1 = np.asarray(metric_g1, dtype=np.float64)
    g2 = np.asarray(metric_g2, dtype=np.float64)
    if g1.ndim != 2 or g1.shape != g2.shape or g1.shape[0] != g1.shape[1]:
        raise ValueError("metric_g1 and metric_g2 must be square with identical shape.")
    g1 = 0.5 * (g1 + g1.T)
    g2 = 0.5 * (g2 + g2.T)
    if ridge > 0.0:
        eye = np.eye(g1.shape[0], dtype=np.float64)
        g1 = g1 + ridge * eye
        g2 = g2 + ridge * eye
    # g2 = L Lᵀ，用两次求解得到 L⁻¹ g1 L⁻ᵀ，避免显式求逆和强制依赖 SciPy。
    lower = np.linalg.cholesky(g2)
    left = np.linalg.solve(lower, g1)
    symmetric = np.linalg.solve(lower, left.T).T
    eigvals = np.linalg.eigvalsh(0.5 * (symmetric + symmetric.T))
    l_min = float(np.min(eigvals))
    l_max = float(np.max(eigvals))
    if l_min <= 0.0 or l_max <= 0.0:
        raise ValueError(
            "Generalized eigenvalues must be strictly positive (check SPD / ridge).",
        )
    ratio = min(1.0, max(0.0, l_min / l_max))
    d_sr = float(1.0 - np.sqrt(ratio))
    return d_sr, l_min, l_max


def common_subspace_spectral_ratio_np(
    metric_g1: np.ndarray,
    metric_g2: np.ndarray,
    rank_tol: float = 1e-12,
) -> tuple[float, int, int]:
    """Compute zero-ridge Spectral Ratio on the common non-degenerate subspace.

    Implements Remedy #1 (``common_subspace_projection_posDef_and_conformal``):
    avoids fixed ridge bias (``epsilon = 0``), preserving exact conformal and
    coordinate invariance on the shared support subspace while explicitly
    reporting any rank mismatch ``|rank(G1) - rank(G2)|``.

    Args:
        metric_g1: First symmetric PSD/SPD metric ``(m, m)``.
        metric_g2: Second symmetric PSD/SPD metric ``(m, m)``.
        rank_tol: Relative eigenvalue threshold for support subspace detection.

    Returns:
        Tuple ``(d_sr, common_rank, rank_mismatch)``.

    """
    if not math.isfinite(rank_tol) or rank_tol <= 0.0:
        raise ValueError("rank_tol must be finite and strictly positive.")
    g1 = np.asarray(metric_g1, dtype=np.float64)
    g2 = np.asarray(metric_g2, dtype=np.float64)
    if g1.ndim != 2 or g1.shape != g2.shape or g1.shape[0] != g1.shape[1]:
        raise ValueError("metric_g1 and metric_g2 must be square with identical shape.")
    g1 = 0.5 * (g1 + g1.T)
    g2 = 0.5 * (g2 + g2.T)

    evals1, evecs1 = np.linalg.eigh(g1)
    evals2, evecs2 = np.linalg.eigh(g2)
    max1 = float(np.max(evals1))
    max2 = float(np.max(evals2))
    if max1 <= 0.0 or max2 <= 0.0:
        raise ValueError("Both metric matrices must have at least one positive eigval.")
    if float(np.min(evals1)) < -rank_tol * max1 or float(np.min(evals2)) < -rank_tol * max2:
        raise ValueError("Metric matrices must be positive semi-definite.")

    g1 = g1 / max1
    g2 = g2 / max2
    mask1 = evals1 > rank_tol * max1
    mask2 = evals2 > rank_tol * max2
    r1 = int(np.sum(mask1))
    r2 = int(np.sum(mask2))
    rank_mismatch = abs(r1 - r2)

    # Joint-kernel matrix-pencil generalized eigenproblem on im(G1 + G2) = (ker G1 ∩ ker G2)^⊥.
    # Whitening S = G1 + G2 preserves the exact Kronecker pencil under any invertible congruence
    # H G_i H^T, eliminating the Schur-complement shear error of Euclidean im(G1) ∩ im(G2) projection.
    s_sum = 0.5 * ((g1 + g2) + (g1 + g2).T)
    evals_s, evecs_s = np.linalg.eigh(s_sum)
    max_s = float(np.max(evals_s))
    mask_s = evals_s > rank_tol * max_s
    if not np.any(mask_s):
        raise ValueError("Metrics share no common non-degenerate support subspace.")
    inv_sqrt_s = 1.0 / np.sqrt(evals_s[mask_s])
    whitener = evecs_s[:, mask_s] * inv_sqrt_s[None, :]
    a1 = whitener.T @ g1 @ whitener
    a1 = 0.5 * (a1 + a1.T)
    mu = np.linalg.eigvalsh(a1)
    shared_mask = (mu > rank_tol) & (mu < 1.0 - rank_tol)
    if not np.any(shared_mask):
        raise ValueError("Metrics share no common non-degenerate support subspace.")
    shared_mu = mu[shared_mask]
    lambdas = shared_mu / (1.0 - shared_mu)
    l_min = float(np.min(lambdas))
    l_max = float(np.max(lambdas))
    ratio = min(1.0, max(0.0, l_min / l_max))
    d_sr = float(1.0 - np.sqrt(ratio))
    return d_sr, int(shared_mu.size), rank_mismatch


def spectral_ratio_similarity_np(
    metric_g1: np.ndarray,
    metric_g2: np.ndarray,
    ridge: float = 0.0,
) -> float:
    """Compute bounded Spectral Ratio similarity ``1 - d_SR(G1, G2) in [0, 1]``."""
    d_sr, _, _ = spectral_ratio_distance_np(metric_g1, metric_g2, ridge=ridge)
    return float(1.0 - d_sr)


def snn_bernoulli_fisher_rao_metric_np(
    prob_fn: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    eps: float = 1e-5,
    prob_clip: float = 1e-9,
) -> np.ndarray:
    """Compute exact Bernoulli Fisher–Rao metric on an SNN statistical manifold.

    Implements Remedy #3 (``bernoulli_fisher_rao_metric_posDef``): for firing
    probabilities ``q(p) in (0, 1)^N`` with Jacobian ``J_p(p)``, returns
    ``G_FR(p) = J_p(p)^T diag(1 / (q_i (1 - q_i))) J_p(p)`` (zero ridge).

    Args:
        prob_fn: Smooth firing-probability map ``p -> q in (0, 1)^N``.
        point: Input manifold coordinate ``p`` of shape ``(m,)``.
        eps: Positive central finite-difference step for ``J_p``.
        prob_clip: Numerical boundary guard keeping ``q in [prob_clip, 1-prob_clip]``.

    Returns:
        Symmetric ``(m, m)`` Fisher–Rao information matrix ``G_FR``.

    """
    if (
        not math.isfinite(eps)
        or eps <= 0.0
        or not (math.isfinite(prob_clip) and 0.0 < prob_clip < 0.5)
    ):
        raise ValueError("eps must be finite positive and prob_clip must lie in (0, 0.5).")
    p = np.asarray(point, dtype=np.float64).reshape(-1)
    q = np.asarray(prob_fn(p), dtype=np.float64).reshape(-1)
    q_safe = np.clip(q, prob_clip, 1.0 - prob_clip)
    jac_p = np.real(numerical_jacobian_np(prob_fn, p, eps=eps))
    inv_var = 1.0 / (q_safe * (1.0 - q_safe))
    fisher = (jac_p.T * inv_var[None, :]) @ jac_p
    return 0.5 * (fisher + fisher.T)


def _normalize_msa_weights_np(
    weights: np.ndarray | None, num_pts: int
) -> np.ndarray:
    """Validate and normalize non-negative weights via max-scaling to avoid overflow."""
    if weights is None:
        return np.full(num_pts, 1.0 / num_pts, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != num_pts or not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("weights must be finite, non-negative with positive sum.")
    w_max = float(np.max(w))
    if not math.isfinite(w_max) or w_max <= 0.0:
        raise ValueError("weights must be finite, non-negative with positive sum.")
    w_scaled = w / w_max
    total = float(np.sum(w_scaled))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("weights must be finite, non-negative with positive sum.")
    return w_scaled / total


def snn_fisher_rao_msa_np(
    prob_fn1: Callable[[np.ndarray], np.ndarray],
    prob_fn2: Callable[[np.ndarray], np.ndarray],
    points: np.ndarray,
    weights: np.ndarray | None = None,
    eps: float = 1e-5,
) -> MSADiagnosticResult:
    """Compare two spiking SNN probability models via zero-ridge Fisher–Rao MSA.

    Args:
        prob_fn1: First SNN firing-probability map ``p -> q1 in (0, 1)^N``.
        prob_fn2: Second SNN firing-probability map ``p -> q2 in (0, 1)^N``.
        points: Sampled manifold coordinates of shape ``(K, m)``.
        weights: Optional non-negative probability weights of shape ``(K,)``.
        eps: Positive finite-difference step size.

    Returns:
        ``MSADiagnosticResult`` over the Bernoulli statistical manifolds.

    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise ValueError("points must be a non-empty 2D array of shape (K, m).")
    num_pts = pts.shape[0]
    w = _normalize_msa_weights_np(weights, num_pts)

    dists = np.empty(num_pts, dtype=np.float64)
    ratios = np.empty(num_pts, dtype=np.float64)
    conds = np.empty(num_pts, dtype=np.float64)
    for idx in range(num_pts):
        g1 = snn_bernoulli_fisher_rao_metric_np(prob_fn1, pts[idx], eps=eps)
        g2 = snn_bernoulli_fisher_rao_metric_np(prob_fn2, pts[idx], eps=eps)
        d_sr, l_min, l_max = spectral_ratio_distance_np(g1, g2, ridge=0.0)
        dists[idx] = d_sr
        ratios[idx] = l_min / l_max
        conds[idx] = l_max / l_min

    msa_dist = float(np.dot(w, dists))
    return MSADiagnosticResult(
        msa_distance=msa_dist,
        msa_similarity=float(1.0 - msa_dist),
        pointwise_distances=dists,
        min_eig_ratios=ratios,
        max_condition_number=float(np.max(conds)),
    )


def metric_similarity_analysis_np(
    fn1: Callable[[np.ndarray], np.ndarray],
    fn2: Callable[[np.ndarray], np.ndarray],
    points: np.ndarray,
    weights: np.ndarray | None = None,
    cfg: MSADiagnosticConfig | None = None,
) -> MSADiagnosticResult:
    """Compute global Metric Similarity Analysis (MSA) over sampled manifold points.

    Args:
        fn1: First representation mapping ``p -> y1``.
        fn2: Second representation mapping ``p -> y2``.
        points: Sampled manifold coordinates of shape ``(K, m)``.
        weights: Optional probability weights of shape ``(K,)`` (uniform if None).
        cfg: Optional ``MSADiagnosticConfig``.

    Returns:
        ``MSADiagnosticResult`` with global distance/similarity and diagnostics.

    """
    conf = cfg or MSADiagnosticConfig()
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise ValueError("points must be a non-empty 2D array of shape (K, m).")
    num_pts = pts.shape[0]
    w = _normalize_msa_weights_np(weights, num_pts)

    dists = np.empty(num_pts, dtype=np.float64)
    ratios = np.empty(num_pts, dtype=np.float64)
    conds = np.empty(num_pts, dtype=np.float64)
    for idx in range(num_pts):
        g1 = pullback_metric_np(fn1, pts[idx], eps=conf.fd_eps, ridge=conf.spd_ridge)
        g2 = pullback_metric_np(fn2, pts[idx], eps=conf.fd_eps, ridge=conf.spd_ridge)
        d_sr, l_min, l_max = spectral_ratio_distance_np(g1, g2, ridge=0.0)
        dists[idx] = d_sr
        ratios[idx] = l_min / l_max
        conds[idx] = l_max / l_min

    msa_dist = float(np.dot(w, dists))
    return MSADiagnosticResult(
        msa_distance=msa_dist,
        msa_similarity=float(1.0 - msa_dist),
        pointwise_distances=dists,
        min_eig_ratios=ratios,
        max_condition_number=float(np.max(conds)),
    )


def compare_snn_lnn_geometry_np(
    points: np.ndarray,
    tau_uniform: float,
    tau_aniso: np.ndarray,
    w_cond: np.ndarray,
    w_pot: np.ndarray,
    dt: float = 0.25,
    box_radius: float = 1.0,
    cfg: MSADiagnosticConfig | None = None,
) -> dict[str, float]:
    """Compare intrinsic pullback geometry across SNN–LNN regimes via MSA.

    Evaluates:
    1. Uniform SNN silent-regime decay vs. identity (exact ``d_MSA = 0``).
    2. Anisotropic silent-regime decay vs. identity (``d_MSA > 0``).
    3. Pure LNN vs. event-triggered soft-gated SNN–LNN active warping.

    Args:
        points: Input manifold samples of shape ``(K, D)``.
        tau_uniform: Scalar uniform base time constant ``tau > 0``.
        tau_aniso: Anisotropic per-channel time constants of shape ``(D,)``.
        w_cond: Conductance projection matrix ``(D, D)``.
        w_pot: Reversal potential projection matrix ``(D, D)``.
        dt: Strictly positive integration step ``dt > 0``.
        box_radius: Attractor box radius ``R > 0``.
        cfg: Optional ``MSADiagnosticConfig``.

    Returns:
        Dictionary of MSA distances and similarities across regimes.

    """
    if (
        not math.isfinite(tau_uniform)
        or tau_uniform <= 0.0
        or not math.isfinite(dt)
        or dt <= 0.0
    ):
        raise ValueError("tau_uniform and dt must be finite and strictly positive.")
    conf = cfg or MSADiagnosticConfig(spd_ridge=0.0)
    if dt < conf.dt_eps:
        raise ValueError("dt must be >= cfg.dt_eps for input-time central differences.")
    dim = points.shape[1]
    tau_u = np.full(dim, tau_uniform, dtype=np.float64)
    tau_a = np.asarray(tau_aniso, dtype=np.float64)

    def _id_fn(x: np.ndarray) -> np.ndarray:
        return x

    def _silent_uniform(x: np.ndarray) -> np.ndarray:
        return event_triggered_lnn_step_np(
            h=x,
            tau=tau_u,
            f_cond=np.zeros(dim),
            potential_a=np.zeros(dim),
            dt=dt,
            gate=0.0,
        )

    def _silent_aniso(x: np.ndarray) -> np.ndarray:
        return event_triggered_lnn_step_np(
            h=x,
            tau=tau_a,
            f_cond=np.zeros(dim),
            potential_a=np.zeros(dim),
            dt=dt,
            gate=0.0,
        )

    def _pure_lnn(x: np.ndarray) -> np.ndarray:
        u_b = box_radius * np.tanh(x)
        f_c = np.logaddexp(0.0, u_b @ w_cond)
        pot = box_radius * np.tanh(u_b @ w_pot)
        return liquid_exact_step_np(x, tau_a, f_c, pot, dt=dt)

    def _soft_event_hybrid(x: np.ndarray) -> np.ndarray:
        u_b = box_radius * np.tanh(x)
        f_c = np.logaddexp(0.0, u_b @ w_cond)
        pot = box_radius * np.tanh(u_b @ w_pot)
        margin = u_b - 0.5 * box_radius
        gate = 0.5 * (1.0 + (6.0 * margin) / (1.0 + 6.0 * np.abs(margin)))
        return event_triggered_lnn_step_np(x, tau_a, f_c, pot, dt=dt, gate=gate)

    res_unif = metric_similarity_analysis_np(
        _id_fn,
        _silent_uniform,
        points,
        cfg=conf,
    )
    res_aniso = metric_similarity_analysis_np(
        _id_fn,
        _silent_aniso,
        points,
        cfg=conf,
    )
    res_hybrid = metric_similarity_analysis_np(
        _pure_lnn,
        _soft_event_hybrid,
        points,
        cfg=conf,
    )

    def _pure_lnn_dyn(x: np.ndarray, t: float) -> np.ndarray:
        u_b = box_radius * np.tanh(x)
        f_c = np.logaddexp(0.0, u_b @ w_cond)
        pot = box_radius * np.tanh(u_b @ w_pot)
        return liquid_exact_step_np(x, tau_a, f_c, pot, dt=t)

    def _soft_event_hybrid_dyn(x: np.ndarray, t: float) -> np.ndarray:
        u_b = box_radius * np.tanh(x)
        f_c = np.logaddexp(0.0, u_b @ w_cond)
        pot = box_radius * np.tanh(u_b @ w_pot)
        margin = u_b - 0.5 * box_radius
        gate = 0.5 * (1.0 + (6.0 * margin) / (1.0 + 6.0 * np.abs(margin)))
        return event_triggered_lnn_step_np(x, tau_a, f_c, pot, dt=t, gate=gate)

    pts = np.asarray(points, dtype=np.float64)
    it_dists = [
        spectral_ratio_distance_np(
            graph_input_time_pullback_metric_np(
                _pure_lnn_dyn, pts[idx], time_t=dt, cfg=conf
            ),
            graph_input_time_pullback_metric_np(
                _soft_event_hybrid_dyn, pts[idx], time_t=dt, cfg=conf
            ),
            ridge=0.0,
        )[0]
        for idx in range(pts.shape[0])
    ]
    it_dist = float(np.mean(it_dists))
    return {
        "silent_uniform_msa_dist": res_unif.msa_distance,
        "silent_aniso_msa_dist": res_aniso.msa_distance,
        "lnn_vs_hybrid_msa_dist": res_hybrid.msa_distance,
        "lnn_vs_hybrid_msa_sim": res_hybrid.msa_similarity,
        "lnn_vs_hybrid_input_time_msa_dist": it_dist,
    }


if HAS_TORCH:

    def _metric_check(condition, message):
        if condition.is_cuda:
            torch._assert_async(condition, message)
        elif not condition:
            raise ValueError(message)


    def common_subspace_spectral_ratio_torch(g1, g2, rank_tol=1e-12):
        """在两个半正定度量的联合支撑上白化，忽略仅单侧支持的方向。"""
        if not math.isfinite(rank_tol) or rank_tol <= 0:
            raise ValueError("rank_tol 必须为正且有限")
        if g1.shape != g2.shape or g1.ndim != 2 or g1.shape[0] != g1.shape[1] or not g1.numel():
            raise ValueError("两个度量须为同阶非空方阵")
        ranks = []
        a, b = (0.5 * (g.double() + g.double().mT) for g in (g1, g2))
        for g in (a, b):
            eig = torch.linalg.eigvalsh(g)
            cutoff = eig[-1] * rank_tol
            _metric_check((eig[0] >= -cutoff) & (eig[-1] > 0), "度量必须半正定且非零")
            ranks.append((eig > cutoff).sum())
        vals, basis = torch.linalg.eigh(a + b)
        keep = vals > vals[-1] * rank_tol
        weights = torch.where(keep, vals, 1.).rsqrt() * keep
        white = basis * weights
        projected = white.mT @ a @ white
        mu = torch.linalg.eigvalsh((projected + projected.mT) * .5)
        shared = (mu > rank_tol) & (mu < 1 - rank_tol)
        _metric_check(shared.any(), "度量没有共同非退化子空间")
        interior = torch.where(shared, mu, 0.5)
        ratios = interior / (1 - interior)
        low = ratios.masked_fill(~shared, torch.inf).amin()
        high = ratios.masked_fill(~shared, 0.).amax()
        return 1 - (low / high).clamp(0, 1).sqrt(), shared.sum(), (ranks[0] - ranks[1]).abs()


    def metric_similarity_analysis_torch(g1, g2):
        """对一批正定拉回度量计算广义谱比，保留对输入和参数的梯度。"""
        a, b = g1.double(), g2.double()
        lower, info = torch.linalg.cholesky_ex(b)
        _metric_check((info == 0).all(), "第二个度量非正定，请设置 spd_ridge")
        left = torch.linalg.solve_triangular(lower, a, upper=False)
        whitened = torch.linalg.solve_triangular(lower, left.mT, upper=False).mT
        eig = torch.linalg.eigvalsh((whitened + whitened.mT) * .5)
        _metric_check((eig[..., 0] > 0).all(), "第一个度量非正定，请设置 spd_ridge")
        distances = 1 - (eig[..., 0] / eig[..., -1]).clamp(0, 1).sqrt()
        mean = distances.mean()
        return {"msa_distance": mean, "msa_similarity": 1 - mean, "pointwise_distances": distances}


    class PullbackMSADiagnostic(nn.Module):
        """Autograd pullback-metric MSA diagnostic module for PyTorch operators."""

        def __init__(self, spd_ridge: float = 0.0) -> None:
            """Initialize optional SPD ridge stabilization (default 0.0)."""
            super().__init__()
            if not math.isfinite(spd_ridge) or spd_ridge < 0.0:
                raise ValueError("spd_ridge must be finite and non-negative.")
            self.spd_ridge = spd_ridge

        def pullback_metric(
            self,
            fn: Callable[[torch.Tensor], torch.Tensor],
            point: torch.Tensor,
        ) -> torch.Tensor:
            """Compute exact autograd pullback metric ``J(p)^T J(p)``."""
            if point.is_complex() or not point.is_floating_point() or not point.numel():
                raise ValueError("拉回度量的定义域应为非空实浮点向量。")
            p = point.reshape(-1)

            def coordinates(x: torch.Tensor) -> torch.Tensor:
                y = fn(x)
                # 对实参数的复输出，Re(J* J) 等于实部与虚部两个 Gram 矩阵之和。
                if y.is_complex():
                    y = torch.view_as_real(y.resolve_conj())
                return y.reshape(-1)

            jac = torch.autograd.functional.jacobian(
                coordinates, p, vectorize=True, create_graph=torch.is_grad_enabled()
            )
            with torch.autocast(point.device.type, enabled=False):
                if jac.dtype in (torch.float16, torch.bfloat16):
                    jac = jac.float()
                gram = jac.T @ jac
            gram = 0.5 * (gram + gram.T)
            if self.spd_ridge > 0.0:
                eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
                gram = gram + self.spd_ridge * eye
            return gram

        def forward(
            self,
            fn1: Callable[[torch.Tensor], torch.Tensor],
            fn2: Callable[[torch.Tensor], torch.Tensor],
            points: torch.Tensor,
        ) -> dict[str, Any]:
            """Compute mean Spectral Ratio MSA distance over ``points (K, m)``."""
            if points.ndim != 2 or points.shape[0] == 0:
                raise ValueError("points must be a non-empty 2D array of shape (K, m).")
            def batch(fn):
                return torch.stack([self.pullback_metric(fn, point) for point in points])
            return metric_similarity_analysis_torch(batch(fn1), batch(fn2))
