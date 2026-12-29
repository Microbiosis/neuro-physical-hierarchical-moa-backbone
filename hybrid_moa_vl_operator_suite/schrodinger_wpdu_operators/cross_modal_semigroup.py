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

import math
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
        if not math.isfinite(self.dt) or self.dt < 0.0:
            msg = f"InfoState.dt must be finite and non-negative (got {self.dt})."
            raise ValueError(msg)
        state_arr = np.asarray(self.state)
        if state_arr.ndim != 1:
            msg = f"InfoState.state must be 1D (got shape {state_arr.shape})."
            raise ValueError(msg)
        if not np.isfinite(state_arr).all():
            raise ValueError("InfoState.state must contain only finite values.")
        if self.private_fiber is not None:
            fiber_arr = np.asarray(self.private_fiber)
            if fiber_arr.ndim != 1:
                msg = f"InfoState.private_fiber must be 1D (got shape {fiber_arr.shape})."
                raise ValueError(msg)
            if not np.isfinite(fiber_arr).all():
                raise ValueError("InfoState.private_fiber must contain only finite values.")
        if self.metric is not None:
            metric_arr = np.asarray(self.metric)
            d = state_arr.shape[0]
            if metric_arr.ndim != 2 or metric_arr.shape != (d, d):
                msg = (
                    f"InfoState.metric must be 2D square with shape ({d}, {d}) "
                    f"(got shape {metric_arr.shape})."
                )
                raise ValueError(msg)
            if not np.isfinite(metric_arr).all():
                raise ValueError("InfoState.metric must contain only finite values.")
            is_complex_m = np.iscomplexobj(metric_arr)
            metric_check = metric_arr.astype(
                np.complex128 if is_complex_m else np.float64, copy=False
            )
            scale = float(np.max(np.abs(metric_check))) if metric_check.size else 0.0
            rel_tol = 1e-5 if metric_arr.dtype in (np.float32, np.complex64) else 1e-12
            tol = rel_tol * scale
            if not np.allclose(
                metric_check, metric_check.conj().T, rtol=rel_tol, atol=tol
            ):
                raise ValueError("InfoState.metric must be symmetric/Hermitian.")
            herm = 0.5 * (metric_check + metric_check.conj().T)
            min_eig = float(np.min(np.linalg.eigvalsh(herm))) if d > 0 else 0.0
            if min_eig < -tol:
                msg = (
                    "InfoState.metric must be positive semi-definite "
                    f"(min eigenvalue {min_eig:.3e} < -{tol:.3e})."
                )
                raise ValueError(msg)


@dataclass(frozen=True)
class CrossModalSemigroupConfig:
    """Configuration for the unified cross-modal ``U -> D -> Phi`` stack."""

    shared_dim: int
    dt: float = 0.05
    lindblad_gamma: float = 0.1
    rank_tol: float = 1e-12
    fiber_floor: float = 1e-6
    mix_mode: Literal["discrete", "continuous"] = "discrete"

    def __post_init__(self) -> None:
        """Validate dimension, finite time step, non-negative rate, and thresholds."""
        if (
            not isinstance(self.shared_dim, int)
            or isinstance(self.shared_dim, bool)
            or self.shared_dim <= 0
        ):
            msg = f"shared_dim must be a positive int (got {self.shared_dim!r})."
            raise ValueError(msg)
        if self.mix_mode not in ("discrete", "continuous"):
            msg = f"mix_mode must be 'discrete' or 'continuous' (got {self.mix_mode!r})."
            raise ValueError(msg)
        for name, value in (
            ("dt", self.dt),
            ("lindblad_gamma", self.lindblad_gamma),
            ("fiber_floor", self.fiber_floor),
        ):
            if not math.isfinite(value) or value < 0.0:
                msg = f"{name} must be finite and non-negative (got {value})."
                raise ValueError(msg)
        if not math.isfinite(self.rank_tol) or self.rank_tol <= 0.0:
            msg = f"rank_tol must be finite and strictly positive (got {self.rank_tol})."
            raise ValueError(msg)


def _validate_nonneg_dt(dt: float, name: str = "dt") -> None:
    if not math.isfinite(dt) or dt < 0.0:
        msg = (
            f"{name} must be finite and non-negative to prevent dissipative blowup "
            f"(got {dt})."
        )
        raise ValueError(msg)


def _validate_proj_matrix(proj: np.ndarray, in_dim: int, name: str) -> np.ndarray:
    arr = np.asarray(proj, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != in_dim:
        msg = f"{name} must be 2D with trailing dimension {in_dim} (got shape {arr.shape})."
        raise ValueError(msg)
    if not np.isfinite(arr).all():
        msg = f"{name} must contain only finite values."
        raise ValueError(msg)
    return arr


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
    if not np.isfinite(flat).all():
        raise ValueError("field_2d must contain only finite values.")
    shared_mat = _validate_proj_matrix(shared_proj, flat.size, "shared_proj")
    shared = (shared_mat @ flat).astype(np.complex128)
    fiber = (
        _validate_proj_matrix(private_proj, flat.size, "private_proj") @ flat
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
    if not (math.isfinite(prob_clip) and 0.0 < prob_clip < 0.5):
        msg = f"prob_clip must be finite and in (0, 0.5) (got {prob_clip})."
        raise ValueError(msg)
    raw_probs = np.asarray(event_probs, dtype=np.float64).reshape(-1)
    if not np.isfinite(raw_probs).all():
        raise ValueError("event_probs must contain only finite values.")
    if np.any((raw_probs < 0.0) | (raw_probs > 1.0)):
        raise ValueError("event_probs entries must lie in [0, 1].")
    p = np.clip(raw_probs, prob_clip, 1.0 - prob_clip)
    amp = np.sqrt(p)
    shared_mat = _validate_proj_matrix(shared_proj, amp.size, "shared_proj")
    shared = (shared_mat @ amp).astype(np.complex128)
    fiber = (
        _validate_proj_matrix(private_proj, amp.size, "private_proj") @ amp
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
    if not math.isfinite(gamma) or gamma < 0.0:
        msg = f"Dissipation rate gamma must be finite and non-negative (got {gamma})."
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
    rank_tol: float | None = None,
    fiber_floor: float | None = None,
    config: CrossModalSemigroupConfig | None = None,
) -> dict[str, float]:
    """Compute zero-ridge common-support alignment loss and fiber guard metrics.

    Uses ``common_subspace_spectral_ratio_np`` so alignment on the shared base
    space is strictly invariant under independent positive metric scalings.
    When ``config`` is provided, its ``rank_tol`` and ``fiber_floor`` supply
    defaults for omitted arguments.
    Note: ``fiber_collapse_penalty`` only guards total squared energy against
    ``fiber_floor`` (non-zero norm); inspect ``fiber_var_a`` / ``fiber_var_b``
    separately when checking variance across samples.
    """
    eff_rank_tol = (
        (config.rank_tol if config is not None else 1e-12)
        if rank_tol is None
        else float(rank_tol)
    )
    eff_fiber_floor = (
        (config.fiber_floor if config is not None else 1e-6)
        if fiber_floor is None
        else float(fiber_floor)
    )
    if not math.isfinite(eff_rank_tol) or eff_rank_tol <= 0.0:
        raise ValueError(f"rank_tol must be finite and strictly positive (got {eff_rank_tol}).")
    if not math.isfinite(eff_fiber_floor) or eff_fiber_floor < 0.0:
        raise ValueError(f"fiber_floor must be finite and non-negative (got {eff_fiber_floor}).")

    fa_arr = np.asarray(fiber_a) if fiber_a is not None else None
    fb_arr = np.asarray(fiber_b) if fiber_b is not None else None
    if fa_arr is not None and not np.isfinite(fa_arr).all():
        raise ValueError("fiber_a must contain only finite values.")
    if fb_arr is not None and not np.isfinite(fb_arr).all():
        raise ValueError("fiber_b must contain only finite values.")

    d_sr, common_rank, rank_mismatch = common_subspace_spectral_ratio_np(
        metric_a,
        metric_b,
        rank_tol=eff_rank_tol,
    )
    g1 = np.asarray(metric_a, dtype=np.float64)
    g2 = np.asarray(metric_b, dtype=np.float64)
    evals1 = np.linalg.eigvalsh(0.5 * (g1 + g1.T))
    evals2 = np.linalg.eigvalsh(0.5 * (g2 + g2.T))
    rank_a = int(np.sum(evals1 > eff_rank_tol * float(np.max(evals1))))
    rank_b = int(np.sum(evals2 > eff_rank_tol * float(np.max(evals2))))
    fiber_energy_a = float(np.sum(np.abs(fa_arr) ** 2)) if fa_arr is not None else 0.0
    fiber_energy_b = float(np.sum(np.abs(fb_arr) ** 2)) if fb_arr is not None else 0.0
    fiber_var_a = (
        float(np.mean(np.var(fa_arr, axis=0)))
        if fa_arr is not None and fa_arr.ndim >= 2
        else (float(np.var(fa_arr)) if fa_arr is not None else 0.0)
    )
    fiber_var_b = (
        float(np.mean(np.var(fb_arr, axis=0)))
        if fb_arr is not None and fb_arr.ndim >= 2
        else (float(np.var(fb_arr)) if fb_arr is not None else 0.0)
    )
    penalty_a = (
        float(np.maximum(0.0, eff_fiber_floor - fiber_energy_a))
        if fa_arr is not None
        else 0.0
    )
    penalty_b = (
        float(np.maximum(0.0, eff_fiber_floor - fiber_energy_b))
        if fb_arr is not None
        else 0.0
    )
    return {
        "d_sr_shared": float(d_sr),
        "common_rank": float(common_rank),
        "rank_mismatch": float(rank_mismatch),
        "rank_a": float(rank_a),
        "rank_b": float(rank_b),
        "fiber_energy_a": fiber_energy_a,
        "fiber_energy_b": fiber_energy_b,
        "fiber_var_a": fiber_var_a,
        "fiber_var_b": fiber_var_b,
        "fiber_collapse_penalty": penalty_a + penalty_b,
        "total_loss": float(d_sr) + penalty_a + penalty_b,
    }


if HAS_TORCH:

    class CrossModalSemigroupLayer(nn.Module):
        """Thin PyTorch wrapper exposing the unified ``U -> D -> Phi`` protocol.

        In ``mix_mode="continuous"`` the layer integrates the exact coupled
        ``2D x 2D`` linear generator ``L = [[H_a - (r+γ)I, rI], [rI, H_b - (r+γ)I]]``
        via matrix exponential, satisfying ``S(0) = I``, ``S(t1) S(t2) = S(t1 + t2)``,
        and ``||S(t)||_2 <= exp(-γ t)`` even when ``H_a != H_b``.
        """

        def __init__(self, config: CrossModalSemigroupConfig) -> None:
            """Initialize trainable parameters for a single unified step."""
            super().__init__()
            self.config = config
            d = config.shared_dim
            # 打破默认 logit=0 导致差模归零与半秩塌缩（D 为离散双随机混合步，与 dt 无关）。
            self.mix_logit = nn.Parameter(torch.full((1,), math.log(3.0)))
            self.skew_a = nn.Parameter(torch.zeros(d, d))
            self.skew_b = nn.Parameter(torch.zeros(d, d))

        def align_loss(
            self,
            metric_a: np.ndarray,
            metric_b: np.ndarray,
            fiber_a: np.ndarray | None = None,
            fiber_b: np.ndarray | None = None,
        ) -> dict[str, float]:
            """Compute alignment loss using this layer's ``rank_tol`` and ``fiber_floor``."""
            return cross_modal_align_loss_np(
                metric_a,
                metric_b,
                fiber_a=fiber_a,
                fiber_b=fiber_b,
                config=self.config,
            )

        def forward(
            self,
            state_a: Any,  # noqa: ANN401
            state_b: Any,  # noqa: ANN401
            dt: float | None = None,
        ) -> tuple[Any, Any]:
            """Apply skew-symmetric matrix-exp evolution, convex mixing, and damping."""
            if state_a.shape != state_b.shape:
                msg = (
                    "Shared state shapes must match for cross-modal mixing "
                    f"(got {tuple(state_a.shape)} vs {tuple(state_b.shape)})."
                )
                raise ValueError(msg)
            if state_a.ndim < 1 or state_a.shape[-1] != self.config.shared_dim:
                msg = (
                    f"Expected trailing dimension {self.config.shared_dim} "
                    f"(got shape {tuple(state_a.shape)})."
                )
                raise ValueError(msg)
            if not (state_a.is_floating_point() and state_b.is_floating_point()):
                msg = (
                    "CrossModalSemigroupLayer only supports real floating-point inputs "
                    f"(got {state_a.dtype} and {state_b.dtype})."
                )
                raise ValueError(msg)
            step_dt = self.config.dt if dt is None else float(dt)
            if not math.isfinite(step_dt) or step_dt < 0.0:
                msg = f"dt must be finite and non-negative (got {step_dt})."
                raise ValueError(msg)
            gamma = float(self.config.lindblad_gamma)
            if not math.isfinite(gamma) or gamma < 0.0:
                msg = f"lindblad_gamma must be finite and non-negative (got {gamma})."
                raise ValueError(msg)
            if not (torch.isfinite(state_a).all() and torch.isfinite(state_b).all()):
                raise ValueError("CrossModalSemigroupLayer inputs must be finite.")
            if not (
                torch.isfinite(self.skew_a).all()
                and torch.isfinite(self.skew_b).all()
                and torch.isfinite(self.mix_logit).all()
            ):
                raise ValueError("CrossModalSemigroupLayer parameters must be finite.")
            out_dtype = torch.promote_types(state_a.dtype, state_b.dtype)
            param_dtype = torch.promote_types(
                self.skew_a.dtype,
                torch.promote_types(self.skew_b.dtype, self.mix_logit.dtype),
            )
            promoted = torch.promote_types(out_dtype, param_dtype)
            compute_dtype = torch.float64 if promoted == torch.float64 else torch.float32
            with torch.amp.autocast(device_type=state_a.device.type, enabled=False):
                sa = state_a.to(compute_dtype)
                sb = state_b.to(compute_dtype)
                skew_a = self.skew_a.to(compute_dtype)
                skew_b = self.skew_b.to(compute_dtype)
                mix_logit = self.mix_logit.to(compute_dtype)
                ha = 0.5 * (skew_a - skew_a.transpose(-1, -2))
                hb = 0.5 * (skew_b - skew_b.transpose(-1, -2))
                if self.config.mix_mode == "continuous":
                    # 联合生成元 exp(t * L)：在 H_a != H_b 时仍严格满足整层半群复合律
                    # S(t1+t2) = S(t1) S(t2) 且与 H_a == H_b 时的解析分裂式代数等价。
                    rate = torch.nn.functional.softplus(mix_logit).reshape(())
                    eye = torch.eye(
                        self.config.shared_dim,
                        device=state_a.device,
                        dtype=compute_dtype,
                    )
                    diag_loss = (rate + gamma) * eye
                    off_mix = rate * eye
                    joint_gen = torch.cat(
                        [
                            torch.cat([ha - diag_loss, off_mix], dim=-1),
                            torch.cat([off_mix, hb - diag_loss], dim=-1),
                        ],
                        dim=-2,
                    )
                    joint_exp = torch.matrix_exp(step_dt * joint_gen)
                    out_pair = torch.cat([sa, sb], dim=-1) @ joint_exp.transpose(-1, -2)
                    d = self.config.shared_dim
                    out_a = out_pair[..., :d].to(out_dtype)
                    out_b = out_pair[..., d:].to(out_dtype)
                else:
                    # discrete：保留离散凸混合契约（test_r09，dt 无关，w = sigmoid(mix_logit)）。
                    ua = torch.matrix_exp(step_dt * ha)
                    ub = torch.matrix_exp(step_dt * hb)
                    ea = sa @ ua.transpose(-1, -2)
                    eb = sb @ ub.transpose(-1, -2)
                    w = torch.sigmoid(mix_logit)
                    ma = w * ea + (1.0 - w) * eb
                    mb = (1.0 - w) * ea + w * eb
                    damp = float(np.exp(-gamma * step_dt))
                    out_a = (damp * ma).to(out_dtype)
                    out_b = (damp * mb).to(out_dtype)
            if not (torch.isfinite(out_a).all() and torch.isfinite(out_b).all()):
                msg = "CrossModalSemigroupLayer produced non-finite output."
                raise ValueError(msg)
            return out_a, out_b
else:

    class CrossModalSemigroupLayer:  # type: ignore[no-redef]
        """Unavailable PyTorch wrapper placeholder when torch is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            """Raise ``ImportError`` because PyTorch is not available."""
            msg = "CrossModalSemigroupLayer requires PyTorch, which is not installed."
            raise ImportError(msg)
