"""Unified cross-modal semigroup protocol over canonical `InfoState` bundles.

Implements the symmetry-breaking boundary -> unified operator-semigroup core
architecture:
1. Boundary adapters project heterogeneous observations (e.g., 2D continuous
   fields vs. 1D discrete event probabilities) into modality-agnostic
   `InfoState` bundles carrying:
   - `state`: canonical state vector/matrix on the shared base space,
   - `private_fiber`: orthogonal modality-private residual coordinates,
   - `metric`: optional local Riemannian pullback or Fisher-Rao metric,
   - `dt` / `sym_tag`: physical step size (>= 0) and symmetry hint.
2. Core semigroup primitives reuse existing verified operators in the exact
   closed order `U -> D -> Phi`:
   - `semigroup_evolve_np`: reversible low-rank matrix-exponential evolution,
   - `semigroup_mix_np`: doubly stochastic Butterfly cascade mixing across
     modalities (l2-contractive, leaves private fibers intact),
   - `semigroup_dissipate_np`: Stiefel Kraus CPTP / analytic damping with hard
     `dt >= 0` and `gamma >= 0` guards.
3. `cross_modal_align_loss_np` aligns shared-support geometry via the
   zero-ridge scale-invariant Spectral Ratio (`common_subspace_spectral_ratio_np`)
   while guarding against private-fiber collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .compositional_synergy_operator import (
    butterfly_cascade_apply_np,
    kraus_channel_apply_np,
    low_rank_expm_apply_np,
    stiefel_kraus_operators_np,
)
from .riemannian_msa_diagnostics import common_subspace_spectral_ratio_np
from .schrodinger_wpdu_operators import HAS_TORCH

if HAS_TORCH:
    import torch
    from torch import nn


@dataclass(frozen=True)
class InfoState:
    """Canonical modality-agnostic state bundle for the semigroup core.

    Attributes:
        state: Shared-base state array of shape ``(D,)`` (real or complex).
        private_fiber: Modality-private orthogonal coordinates of shape
            ``(D_priv,)`` or ``None`` if omitted.
        metric: Optional local SPD/PSD metric of shape ``(D, D)`` (pullback
            ``G = J^T J`` or Bernoulli Fisher-Rao matrix ``F``).
        dt: Non-negative physical time step ``dt >= 0``.
        sym_tag: Symmetry hint metadata (e.g., ``"2d_translation"``,
            ``"1d_causal"``, ``"generic"``).

    """

    state: np.ndarray
    private_fiber: np.ndarray | None = None
    metric: np.ndarray | None = None
    dt: float = 0.05
    sym_tag: str = "generic"

    def __post_init__(self) -> None:
        """Validate basic physical invariants on construction."""
        if self.dt < 0.0:
            msg = f"InfoState.dt must be non-negative (got {self.dt})."
            raise ValueError(msg)
        if self.state.ndim != 1:
            msg = f"InfoState.state must be 1D (got shape {self.state.shape})."
            raise ValueError(msg)


@dataclass(frozen=True)
class CrossModalSemigroupConfig:
    """Configuration for the unified cross-modal ``U -> D -> Phi`` stack."""

    shared_dim: int
    dt: float = 0.05
    lindblad_gamma: float = 0.1
    rank_tol: float = 1e-12
    fiber_floor: float = 1e-6


def _validate_nonneg_dt(dt: float, name: str = "dt") -> None:
    if dt < 0.0:
        msg = f"{name} must be non-negative to prevent dissipative blowup (got {dt})."
        raise ValueError(msg)


def adapt_continuous_field_to_info_state_np(
    field_2d: np.ndarray,
    shared_proj: np.ndarray,
    private_proj: np.ndarray | None = None,
    dt: float = 0.05,
    sym_tag: str = "2d_translation",
) -> InfoState:
    """Project a 2D continuous field into a canonical ``InfoState``.

    Args:
        field_2d: Array of shape ``(H, W)`` or ``(H, W, C)``.
        shared_proj: Linear projection matrix of shape ``(D_shared, N_flat)``.
        private_proj: Optional orthogonal residual projection of shape
            ``(D_priv, N_flat)``.
        dt: Non-negative time step.
        sym_tag: Symmetry hint label for the boundary adapter.

    Returns:
        Canonical ``InfoState`` carrying complex shared state and private fiber.

    """
    _validate_nonneg_dt(dt)
    flat = np.asarray(field_2d, dtype=np.float64).reshape(-1)
    shared = (np.asarray(shared_proj, dtype=np.float64) @ flat).astype(np.complex128)
    fiber = (
        np.asarray(private_proj, dtype=np.float64) @ flat
        if private_proj is not None
        else None
    )
    return InfoState(state=shared, private_fiber=fiber, dt=dt, sym_tag=sym_tag)


def adapt_discrete_event_to_info_state_np(
    event_probs: np.ndarray,
    shared_proj: np.ndarray,
    private_proj: np.ndarray | None = None,
    dt: float = 0.05,
    prob_clip: float = 1e-9,
    sym_tag: str = "1d_causal",
) -> InfoState:
    """Project a 1D discrete event probability sequence into an ``InfoState``.

    Uses the square-root amplitude embedding ``sqrt(p)`` so the discrete
    distribution naturally carries Euclidean/Fisher-Rao-compatible norm.

    Args:
        event_probs: Probability array of shape ``(T,)`` with entries in ``[0, 1]``.
        shared_proj: Linear projection matrix of shape ``(D_shared, T)``.
        private_proj: Optional orthogonal residual projection of shape
            ``(D_priv, T)``.
        dt: Non-negative time step.
        prob_clip: Lower/upper clipping guard for Bernoulli probabilities.
        sym_tag: Symmetry hint label for the boundary adapter.

    Returns:
        Canonical ``InfoState`` carrying complex amplitude state and private fiber.

    """
    _validate_nonneg_dt(dt)
    p = np.clip(
        np.asarray(event_probs, dtype=np.float64).reshape(-1),
        prob_clip,
        1.0 - prob_clip,
    )
    amp = np.sqrt(p)
    shared = (np.asarray(shared_proj, dtype=np.float64) @ amp).astype(np.complex128)
    fiber = (
        np.asarray(private_proj, dtype=np.float64) @ amp
        if private_proj is not None
        else None
    )
    return InfoState(state=shared, private_fiber=fiber, dt=dt, sym_tag=sym_tag)


def semigroup_evolve_np(
    info_state: InfoState,
    q_raw: np.ndarray,
    m_raw: np.ndarray,
    dt: float | None = None,
) -> InfoState:
    """Stage U: Reversible low-rank matrix-exponential evolution.

    Preserves the squared l2 norm of ``info_state.state`` and leaves
    ``info_state.private_fiber`` untouched.
    """
    step_dt = info_state.dt if dt is None else float(dt)
    _validate_nonneg_dt(step_dt)
    evolved = low_rank_expm_apply_np(
        psi=info_state.state[None, :],
        q_raw=q_raw,
        m_raw=m_raw,
        dt=step_dt,
    )[0]
    return InfoState(
        state=evolved,
        private_fiber=info_state.private_fiber,
        metric=info_state.metric,
        dt=step_dt,
        sym_tag=info_state.sym_tag,
    )


def semigroup_mix_np(
    state_a: InfoState,
    state_b: InfoState,
    stage_logits: np.ndarray,
) -> tuple[InfoState, InfoState]:
    """Stage D: Doubly stochastic Butterfly cascade mixing across two states.

    Applies the ``O(N log N)`` Butterfly doubly stochastic operator across the
    stacked shared base states ``[state_a.state, state_b.state]`` (guaranteeing
    strict l2 contraction). Private fibers are preserved verbatim.
    """
    if state_a.state.shape != state_b.state.shape:
        msg = (
            "Shared state shapes must match for cross-modal mixing "
            f"(got {state_a.state.shape} vs {state_b.state.shape})."
        )
        raise ValueError(msg)

    # Stack across the 2-modality channel axis: shape (D, 2)
    stacked_real = np.stack([state_a.state.real, state_b.state.real], axis=-1)
    stacked_imag = np.stack([state_a.state.imag, state_b.state.imag], axis=-1)
    mixed_real = butterfly_cascade_apply_np(stacked_real, stage_logits)
    mixed_imag = butterfly_cascade_apply_np(stacked_imag, stage_logits)
    mixed_a = mixed_real[:, 0] + 1j * mixed_imag[:, 0]
    mixed_b = mixed_real[:, 1] + 1j * mixed_imag[:, 1]

    out_a = InfoState(
        state=mixed_a,
        private_fiber=state_a.private_fiber,
        metric=state_a.metric,
        dt=state_a.dt,
        sym_tag=state_a.sym_tag,
    )
    out_b = InfoState(
        state=mixed_b,
        private_fiber=state_b.private_fiber,
        metric=state_b.metric,
        dt=state_b.dt,
        sym_tag=state_b.sym_tag,
    )
    return out_a, out_b


def semigroup_dissipate_np(
    info_state: InfoState,
    raw_kraus_blocks: np.ndarray | None = None,
    gamma: float = 0.0,
    dt: float | None = None,
) -> InfoState:
    """Stage Phi: Non-negative-time dissipative / CPTP contraction channel.

    When ``raw_kraus_blocks`` is supplied, projects them onto the Stiefel
    manifold, applies the trace-preserving Kraus channel to the pure-state
    density matrix ``rho = |psi><psi|``, and extracts the dominant eigenmode
    scaled by ``sqrt(lambda_max)``. Otherwise applies exact analytic damping
    ``exp(-gamma * dt)``.
    """
    step_dt = info_state.dt if dt is None else float(dt)
    _validate_nonneg_dt(step_dt)
    if gamma < 0.0:
        msg = f"Dissipation rate gamma must be non-negative (got {gamma})."
        raise ValueError(msg)

    psi = info_state.state.astype(np.complex128)
    if raw_kraus_blocks is not None:
        kraus_ops = stiefel_kraus_operators_np(raw_kraus_blocks)
        rho = np.outer(psi, psi.conj())
        rho_out = kraus_channel_apply_np(rho, kraus_ops)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (rho_out + rho_out.conj().T))
        lam_max = float(max(eigvals[-1], 0.0))
        psi_next = np.sqrt(lam_max) * eigvecs[:, -1]
    else:
        psi_next = psi

    if gamma > 0.0 and step_dt > 0.0:
        psi_next = np.exp(-gamma * step_dt) * psi_next

    return InfoState(
        state=psi_next,
        private_fiber=info_state.private_fiber,
        metric=info_state.metric,
        dt=step_dt,
        sym_tag=info_state.sym_tag,
    )


def semigroup_step_np(
    state_a: InfoState,
    state_b: InfoState,
    q_raw_a: np.ndarray,
    m_raw_a: np.ndarray,
    q_raw_b: np.ndarray,
    m_raw_b: np.ndarray,
    mix_logits: np.ndarray,
    gamma: float = 0.0,
    dt: float | None = None,
    raw_kraus_blocks: np.ndarray | None = None,
) -> tuple[InfoState, InfoState]:
    """Execute one unified ``U -> D -> Phi`` cross-modal semigroup step."""
    ua = semigroup_evolve_np(state_a, q_raw_a, m_raw_a, dt=dt)
    ub = semigroup_evolve_np(state_b, q_raw_b, m_raw_b, dt=dt)
    da, db = semigroup_mix_np(ua, ub, mix_logits)
    pa = semigroup_dissipate_np(
        da, raw_kraus_blocks=raw_kraus_blocks, gamma=gamma, dt=dt
    )
    pb = semigroup_dissipate_np(
        db, raw_kraus_blocks=raw_kraus_blocks, gamma=gamma, dt=dt
    )
    return pa, pb


def semigroup_stack_np(
    state_a: InfoState,
    state_b: InfoState,
    depth: int,
    q_raw_a: np.ndarray,
    m_raw_a: np.ndarray,
    q_raw_b: np.ndarray,
    m_raw_b: np.ndarray,
    mix_logits: np.ndarray,
    gamma: float = 0.0,
    dt: float | None = None,
) -> tuple[InfoState, InfoState, list[float]]:
    """Apply ``depth`` layers of the unified ``U -> D -> Phi`` stack.

    Returns the final paired ``InfoState`` objects and the total squared l2
    energy trace across layers ``0..depth``.
    """
    if depth < 0:
        msg = f"depth must be non-negative (got {depth})."
        raise ValueError(msg)
    cur_a, cur_b = state_a, state_b
    init_e = np.vdot(cur_a.state, cur_a.state).real + np.vdot(
        cur_b.state, cur_b.state
    ).real
    energies = [float(init_e)]
    for _ in range(depth):
        cur_a, cur_b = semigroup_step_np(
            cur_a,
            cur_b,
            q_raw_a=q_raw_a,
            m_raw_a=m_raw_a,
            q_raw_b=q_raw_b,
            m_raw_b=m_raw_b,
            mix_logits=mix_logits,
            gamma=gamma,
            dt=dt,
        )
        energies.append(
            float(
                np.vdot(cur_a.state, cur_a.state).real
                + np.vdot(cur_b.state, cur_b.state).real
            )
        )
    return cur_a, cur_b, energies


def cross_modal_align_loss_np(
    metric_a: np.ndarray,
    metric_b: np.ndarray,
    fiber_a: np.ndarray | None = None,
    fiber_b: np.ndarray | None = None,
    rank_tol: float = 1e-12,
    fiber_floor: float = 1e-6,
) -> dict[str, float]:
    """Compute zero-ridge common-support alignment loss and fiber guard metrics.

    Uses ``common_subspace_spectral_ratio_np`` so alignment on the shared base
    space is strictly invariant under independent positive metric scalings.
    """
    d_sr, rank_a, rank_b = common_subspace_spectral_ratio_np(
        metric_a,
        metric_b,
        rank_tol=rank_tol,
    )
    fiber_energy_a = float(np.sum(np.abs(fiber_a) ** 2)) if fiber_a is not None else 0.0
    fiber_energy_b = float(np.sum(np.abs(fiber_b) ** 2)) if fiber_b is not None else 0.0
    penalty_a = (
        float(max(0.0, fiber_floor - fiber_energy_a)) if fiber_a is not None else 0.0
    )
    penalty_b = (
        float(max(0.0, fiber_floor - fiber_energy_b)) if fiber_b is not None else 0.0
    )
    return {
        "d_sr_shared": float(d_sr),
        "rank_a": float(rank_a),
        "rank_b": float(rank_b),
        "fiber_energy_a": fiber_energy_a,
        "fiber_energy_b": fiber_energy_b,
        "fiber_collapse_penalty": penalty_a + penalty_b,
        "total_loss": float(d_sr) + penalty_a + penalty_b,
    }


if HAS_TORCH:

    class CrossModalSemigroupLayer(nn.Module):
        """Thin PyTorch wrapper exposing the unified ``U -> D -> Phi`` protocol."""

        def __init__(self, config: CrossModalSemigroupConfig) -> None:
            """Initialize trainable parameters for a single unified step."""
            super().__init__()
            self.config = config
            d = config.shared_dim
            self.mix_logit = nn.Parameter(torch.zeros(1))
            self.skew_a = nn.Parameter(torch.zeros(d, d))
            self.skew_b = nn.Parameter(torch.zeros(d, d))

        def forward(
            self,
            state_a: Any,  # noqa: ANN401
            state_b: Any,  # noqa: ANN401
            dt: float | None = None,
        ) -> tuple[Any, Any]:
            """Apply skew-symmetric matrix-exp evolution, convex mixing, and damping."""
            step_dt = self.config.dt if dt is None else float(dt)
            if step_dt < 0.0:
                msg = f"dt must be non-negative (got {step_dt})."
                raise ValueError(msg)
            ha = 0.5 * (self.skew_a - self.skew_a.transpose(-1, -2))
            hb = 0.5 * (self.skew_b - self.skew_b.transpose(-1, -2))
            ua = torch.matrix_exp(step_dt * ha)
            ub = torch.matrix_exp(step_dt * hb)
            ea = state_a @ ua.transpose(-1, -2)
            eb = state_b @ ub.transpose(-1, -2)
            w = torch.sigmoid(self.mix_logit)
            ma = (1.0 - w) * ea + w * eb
            mb = w * ea + (1.0 - w) * eb
            damp = float(np.exp(-self.config.lindblad_gamma * step_dt))
            return damp * ma, damp * mb
else:

    class CrossModalSemigroupLayer:  # type: ignore[no-redef]
        """Unavailable PyTorch wrapper placeholder when torch is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            """Raise ``ImportError`` because PyTorch is not available."""
            msg = "CrossModalSemigroupLayer requires PyTorch, which is not installed."
            raise ImportError(msg)
