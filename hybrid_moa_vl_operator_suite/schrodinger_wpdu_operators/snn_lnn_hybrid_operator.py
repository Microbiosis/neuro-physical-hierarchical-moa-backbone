"""SNN–LNN Hybrid Operator (Bounded Attractor + Event-Triggered Switching Stability).

Implements the formally verified coupled Spiking + Liquid Neural Network
architecture from ``SNNLNNHybridStability.lean``:

1. **LNN Continuous-Time Bounded Attractor (LTC / CfC Exact Closed Form)**:
   Input-dependent conductance ``f(x, h) >= 0`` and bounded reversal potential
   ``|A| <= R`` evolve via ``h(dt) = h* + (h - h*) exp(-(1/tau + f) dt)`` with
   adaptive time constant ``tau_eff = tau / (1 + tau f) in (0, tau]`` and
   forward-invariant attractor box ``|h(t)| <= R``.
2. **Event-Triggered SNN–LNN Switching**:
   During SNN silent intervals (``g = 0``), dense LNN updates are bypassed in
   favor of cheap analytical decay ``exp(-dt / tau) * h``; on spike events
   (``g = 1``) or smooth mollifier gates (``g = F_beta(v_pre - theta)``), full
   liquid updates execute while strictly preserving ``|h_k| <= R`` over
   arbitrary horizons ``K``.
3. **Bounded Leaky SNN Membrane Reset + Doubly-Stochastic Convex Fusion**:
   Leaky membrane integration ``v' = lam v + (1 - lam) u - theta s`` with
   ``0 <= theta <= 2 R`` preserves ``|v'| <= R``, and zero-iteration Butterfly
   doubly-stochastic mixing followed by convex gating ``(1 - gamma) M h + gamma v``
   precedes a causal readout that bounds each output prefix by its input energy.
4. **Hard Negative-Step Guard**:
   Strictly rejects ``dt < 0`` (respecting ``lnn_negative_step_attractor_blowup``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .compositional_synergy_operator import (
    butterfly_cascade_apply_np,
    butterfly_cascade_matrix_np,
    doubly_stochastic_error_np,
    fast_sigmoid_mollifier_np,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    from .compositional_synergy_operator import _mixing_error

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional dependency guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment, misc]
    HAS_TORCH = False


@dataclass(frozen=True)
class SNNLNNHybridConfig:
    """Configuration for ``SNNLNNHybridBlock`` and NumPy reference.

    Attributes:
        embed_dim: Channel dimension ``D >= 1``.
        tau_min: Minimum positive base time constant ``tau_min > 0``.
        dt: Strictly positive integration step ``dt > 0``.
        box_radius: Positive attractor box bound ``R > 0`` (``|A|, |u| <= R``).
        snn_leak: SNN membrane leak factor ``lambda in [0, 1]``.
        snn_threshold: Spike threshold ``theta in [0, 2 * box_radius]``.
        mollifier_beta: Sharpness ``beta > 0`` for smooth event-trigger gate.
        hard_event_gate: If True, use hard binary spike ``g in {0, 1}``;
            otherwise use smooth Fast-Sigmoid mollifier ``g = F_beta(...)``.
        init_fusion_bias: Initial logit bias for convex SNN–LNN fusion gate.

    """

    embed_dim: int = 32
    tau_min: float = 0.25
    dt: float = 0.2
    box_radius: float = 1.0
    snn_leak: float = 0.85
    snn_threshold: float = 0.75
    mollifier_beta: float = 6.0
    hard_event_gate: bool = False
    init_fusion_bias: float = -1.0

    def __post_init__(self) -> None:
        """Validate configuration invariants proved in SNNLNNHybridStability.lean."""
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if self.tau_min <= 0.0:
            raise ValueError("tau_min must be strictly positive.")
        if self.dt <= 0.0:
            raise ValueError(
                "dt must be strictly positive (negative dt causes attractor blowup).",
            )
        if self.box_radius <= 0.0:
            raise ValueError("box_radius must be strictly positive.")
        if not (0.0 <= self.snn_leak <= 1.0):
            raise ValueError("snn_leak must lie in [0, 1].")
        if not (0.0 <= self.snn_threshold <= 2.0 * self.box_radius):
            raise ValueError("snn_threshold must satisfy 0 <= theta <= 2 * box_radius.")
        if self.mollifier_beta <= 0.0:
            raise ValueError("mollifier_beta must be strictly positive.")


@dataclass
class SNNLNNHybridOutput:
    """Structured output and formal stability diagnostics for SNN–LNN rollout."""

    output: Any
    lnn_states: Any
    snn_membranes: Any
    event_gates: Any
    tau_eff_mean: float
    active_event_rate: float
    max_attractor_abs: float
    max_membrane_abs: float
    doubly_stochastic_error: float
    energy_ratio: float

    def __getattribute__(self, name):
        # 保留公开诊断值的标量接口，在实际读取时再取回设备值。
        value = super().__getattribute__(name)
        if HAS_TORCH and torch.is_tensor(value) and value.ndim == 0 and not value.requires_grad:
            return value.item()
        return value


# ---------------------------------------------------------------------------
# Pure NumPy exact reference implementation (1-to-1 with Lean 4 theorems)
# ---------------------------------------------------------------------------


def liquid_tau_eff_np(
    tau: np.ndarray | float,
    f_cond: np.ndarray | float,
) -> np.ndarray:
    """Compute adaptive liquid time constant ``tau_eff = tau / (1 + tau * f)``.

    Args:
        tau: Strictly positive base time constant(s) ``tau > 0``.
        f_cond: Non-negative input-dependent conductance(s) ``f >= 0``.

    Returns:
        Array satisfying ``0 < tau_eff <= tau`` elementwise.

    """
    tau_arr = np.asarray(tau, dtype=np.float64)
    f_arr = np.asarray(f_cond, dtype=np.float64)
    if np.any(tau_arr <= 0.0):
        raise ValueError("tau must be strictly positive.")
    if np.any(f_arr < 0.0):
        raise ValueError("f_cond must be non-negative.")
    return tau_arr / (1.0 + tau_arr * f_arr)


def liquid_attractor_np(
    tau: np.ndarray | float,
    f_cond: np.ndarray | float,
    potential_a: np.ndarray | float,
) -> np.ndarray:
    """Compute exact LNN equilibrium attractor ``h* = (f * A) / (1 / tau + f)``."""
    tau_arr = np.asarray(tau, dtype=np.float64)
    f_arr = np.asarray(f_cond, dtype=np.float64)
    a_arr = np.asarray(potential_a, dtype=np.float64)
    if np.any(tau_arr <= 0.0) or np.any(f_arr < 0.0):
        raise ValueError("tau must be positive and f_cond must be non-negative.")
    rate = (1.0 / tau_arr) + f_arr
    return (f_arr * a_arr) / rate


def liquid_exact_step_np(
    h: np.ndarray,
    tau: np.ndarray | float,
    f_cond: np.ndarray | float,
    potential_a: np.ndarray | float,
    dt: float,
) -> np.ndarray:
    """Evolve LNN state via exact closed-form LTC solution over ``dt >= 0``.

    Computes ``h(dt) = h* + (h - h*) exp(-(1/tau + f) dt)``. Strictly rejects
    ``dt < 0`` to enforce ``lnn_negative_step_attractor_blowup``.

    Args:
        h: Current liquid state array.
        tau: Strictly positive base time constant(s).
        f_cond: Non-negative input conductance(s).
        potential_a: Synaptic reversal potential(s) ``A``.
        dt: Non-negative elapsed time ``dt >= 0``.

    Returns:
        Next liquid state preserving ``|h_next| <= max(|h|, |A|)``.

    """
    if dt < 0.0:
        raise ValueError(
            "dt must be non-negative (negative dt causes strict attractor blowup).",
        )
    h_arr = np.asarray(h, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    f_arr = np.asarray(f_cond, dtype=np.float64)
    if np.any(tau_arr <= 0.0) or np.any(f_arr < 0.0):
        raise ValueError("tau must be positive and f_cond must be non-negative.")
    rate = (1.0 / tau_arr) + f_arr
    h_star = liquid_attractor_np(tau_arr, f_arr, potential_a)
    decay = np.exp(-rate * dt)
    return h_star + (h_arr - h_star) * decay


def event_triggered_lnn_step_np(
    h: np.ndarray,
    tau: np.ndarray | float,
    f_cond: np.ndarray | float,
    potential_a: np.ndarray | float,
    dt: float,
    gate: np.ndarray | float,
) -> np.ndarray:
    """Apply event-triggered SNN–LNN update with gate ``g in [0, 1]``.

    Computes ``(1 - g) * (exp(-dt/tau) * h) + g * liquid_exact_step_np(...)``.
    When ``gate`` is identically zero, skips the active liquid branch.

    Args:
        h: Current liquid state array.
        tau: Strictly positive base time constant(s).
        f_cond: Non-negative conductance(s).
        potential_a: Synaptic reversal potential(s).
        dt: Non-negative step size ``dt >= 0``.
        gate: Event gate array or scalar in ``[0, 1]``.

    Returns:
        Updated liquid state preserving the invariant box ``[-R, R]``.

    """
    if dt < 0.0:
        raise ValueError("dt must be non-negative.")
    h_arr = np.asarray(h, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    g_arr = np.asarray(gate, dtype=np.float64)
    if np.any(tau_arr <= 0.0):
        raise ValueError("tau must be strictly positive.")
    if np.any(g_arr < 0.0) or np.any(g_arr > 1.0):
        raise ValueError("gate must lie in [0, 1].")

    silent = np.exp(-dt / tau_arr) * h_arr
    if float(np.max(g_arr)) == 0.0:
        return silent
    active = liquid_exact_step_np(h_arr, tau_arr, f_cond, potential_a, dt)
    return (1.0 - g_arr) * silent + g_arr * active


def snn_membrane_step_np(
    v: np.ndarray,
    drive_u: np.ndarray,
    leak: float,
    threshold: float,
    beta: float,
    hard_event_gate: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute one bounded leaky SNN membrane step with threshold reset.

    Computes ``v_pre = leak * v + (1 - leak) * drive_u``, hard reset spike
    ``s = I(v_pre >= threshold)``, reset membrane ``v_next = v_pre - threshold * s``,
    and event gate ``g`` (either hard ``s`` or smooth ``F_beta(v_pre - threshold)``).
    Verified by ``snn_membrane_reset_bounded_lyapunov`` to preserve ``|v_next| <= R``
    whenever ``|v|, |drive_u| <= R`` and ``0 <= threshold <= 2 * R``.

    Args:
        v: Current membrane potential array.
        drive_u: Bounded synaptic input array.
        leak: Leak factor ``lambda in [0, 1]``.
        threshold: Non-negative firing threshold ``theta >= 0``.
        beta: Strictly positive mollifier sharpness ``beta > 0``.
        hard_event_gate: Whether to return hard binary ``s`` as event gate.

    Returns:
        Tuple ``(v_next, event_gate, hard_spike)``.

    """
    if not (0.0 <= leak <= 1.0):
        raise ValueError("leak must lie in [0, 1].")
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative.")
    v_arr = np.asarray(v, dtype=np.float64)
    u_arr = np.asarray(drive_u, dtype=np.float64)
    v_pre = leak * v_arr + (1.0 - leak) * u_arr
    hard_spike = (v_pre >= threshold).astype(np.float64)
    v_next = v_pre - threshold * hard_spike
    if hard_event_gate:
        event_gate = hard_spike
    else:
        event_gate, _ = fast_sigmoid_mollifier_np(v_pre - threshold, beta)
    return v_next, event_gate, hard_spike


def snn_lnn_coupled_fusion_np(
    h_vec: np.ndarray,
    v_vec: np.ndarray,
    butterfly_logits: np.ndarray,
    fusion_gamma: float,
) -> tuple[np.ndarray, float]:
    """Fuse LNN and SNN streams via Butterfly doubly-stochastic mix + convex gate.

    Computes ``y = (1 - gamma) * (M_but h) + gamma * v``, strictly satisfying
    ``||y||_2^2 <= max(||h||_2^2, ||v||_2^2)``
    (``coupled_snn_lnn_multichannel_l2_contraction``).

    Args:
        h_vec: LNN state array of shape ``(..., D)``.
        v_vec: SNN state array of shape ``(..., D)``.
        butterfly_logits: Butterfly stage logits of shape ``(num_stages, D // 2)``.
        fusion_gamma: Convex mixing scalar ``gamma in [0, 1]``.

    Returns:
        Tuple ``(fused_output, doubly_stochastic_err)``.

    """
    if not (0.0 <= fusion_gamma <= 1.0):
        raise ValueError("fusion_gamma must lie in [0, 1].")
    h_arr = np.asarray(h_vec, dtype=np.float64)
    v_arr = np.asarray(v_vec, dtype=np.float64)
    dim = h_arr.shape[-1]
    h_mixed = butterfly_cascade_apply_np(h_arr, butterfly_logits)
    m_but = butterfly_cascade_matrix_np(dim, butterfly_logits)
    ds_err = doubly_stochastic_error_np(m_but)
    fused = (1.0 - fusion_gamma) * h_mixed + fusion_gamma * v_arr
    return fused, ds_err


def _softplus_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable softplus ``log(1 + exp(x)) >= 0``."""
    return np.logaddexp(0.0, x)


def snn_lnn_hybrid_rollout_np(
    u_seq: np.ndarray,
    tau: np.ndarray,
    w_cond: np.ndarray,
    w_pot: np.ndarray,
    butterfly_logits: np.ndarray,
    fusion_gamma: float,
    cfg: SNNLNNHybridConfig,
    h0: np.ndarray | None = None,
    v0: np.ndarray | None = None,
) -> SNNLNNHybridOutput:
    """Execute one full-sequence coupled SNN–LNN rollout in pure NumPy.

    Args:
        u_seq: Real input sequence of shape ``(L, D)`` (bounded into ``[-R, R]``
            via ``R * tanh`` before driving the SNN membrane).
        tau: Base time constants of shape ``(D,)`` (clamped to ``>= cfg.tau_min``).
        w_cond: Conductance projection matrix of shape ``(D, D)``.
        w_pot: Reversal potential projection matrix of shape ``(D, D)``.
        butterfly_logits: Butterfly logits of shape ``(num_stages, D // 2)``.
        fusion_gamma: Convex fusion weight ``gamma in [0, 1]``.
        cfg: ``SNNLNNHybridConfig`` instance.
        h0: Optional initial LNN state of shape ``(D,)`` (zeros if omitted).
        v0: Optional initial SNN membrane of shape ``(D,)`` (zeros if omitted).

    Returns:
        ``SNNLNNHybridOutput`` with trajectories and formal stability metrics.

    """
    u_arr = np.asarray(u_seq, dtype=np.float64)
    seq_len, dim = u_arr.shape
    if dim != cfg.embed_dim or seq_len == 0:
        raise ValueError(f"需要形状为 (L, {cfg.embed_dim}) 的非空序列。")

    tau_safe = np.maximum(np.asarray(tau, dtype=np.float64), cfg.tau_min)
    h = (
        np.zeros(dim, dtype=np.float64)
        if h0 is None
        else np.array(h0, dtype=np.float64)
    )
    v = (
        np.zeros(dim, dtype=np.float64)
        if v0 is None
        else np.array(v0, dtype=np.float64)
    )

    h_hist = np.empty((seq_len, dim), dtype=np.float64)
    v_hist = np.empty((seq_len, dim), dtype=np.float64)
    g_hist = np.empty((seq_len, dim), dtype=np.float64)
    tau_eff_acc = 0.0

    for t in range(seq_len):
        u_bounded = cfg.box_radius * np.tanh(u_arr[t])
        v, gate, _ = snn_membrane_step_np(
            v=v,
            drive_u=u_bounded,
            leak=cfg.snn_leak,
            threshold=cfg.snn_threshold,
            beta=cfg.mollifier_beta,
            hard_event_gate=cfg.hard_event_gate,
        )
        if cfg.hard_event_gate and not gate.any():
            h = h * np.exp(-cfg.dt / tau_safe)
            tau_eff = tau_safe
        else:
            f_cond = _softplus_np(u_bounded @ w_cond)
            pot_a = cfg.box_radius * np.tanh(u_bounded @ w_pot)
            h = event_triggered_lnn_step_np(
                h=h, tau=tau_safe, f_cond=f_cond, potential_a=pot_a, dt=cfg.dt, gate=gate,
            )
            tau_eff = liquid_tau_eff_np(tau_safe, f_cond)
            if cfg.hard_event_gate:
                tau_eff = np.where(gate != 0, tau_eff, tau_safe)
        tau_eff_acc += float(np.mean(tau_eff))
        h_hist[t] = h
        v_hist[t] = v
        g_hist[t] = gate

    fused, ds_err = snn_lnn_coupled_fusion_np(
        h_hist,
        v_hist,
        butterfly_logits,
        fusion_gamma,
    )
    # 只限制可见读出，不干预两个递推状态。静默期可以使用先前未输出的能量。
    remaining = 0.0
    for t in range(seq_len):
        remaining += float(u_arr[t] @ u_arr[t])
        cost = float(fused[t] @ fused[t])
        if cost > remaining:
            fused[t] *= math.sqrt(remaining / cost)
            remaining = 0.0
        else:
            remaining -= cost
    e_out = float(np.sum(fused**2))
    e_ref = float(np.sum(u_arr**2))
    ratio = e_out / e_ref if e_ref > 0.0 else 0.0

    return SNNLNNHybridOutput(
        output=fused,
        lnn_states=h_hist,
        snn_membranes=v_hist,
        event_gates=g_hist,
        tau_eff_mean=tau_eff_acc / max(seq_len, 1),
        active_event_rate=float(np.mean(g_hist)),
        max_attractor_abs=float(np.max(np.abs(h_hist))),
        max_membrane_abs=float(np.max(np.abs(v_hist))),
        doubly_stochastic_error=ds_err,
        energy_ratio=ratio,
    )


def snn_lnn_hybrid_stack_np(
    x0: np.ndarray,
    layer_params: list[dict[str, Any]],
    cfg: SNNLNNHybridConfig,
) -> tuple[np.ndarray, list[float]]:
    """Run ``K`` stacked coupled SNN–LNN fusion layers preserving ``l^2`` bound.

    Each layer validates ``cfg.embed_dim``, uses ``cfg.box_radius`` for the
    contractive SNN branch (``||S_d(x)||_2 <= ||x||_2``), and defaults
    ``fusion_gamma`` from ``cfg.init_fusion_bias`` when omitted. When a layer
    dict also supplies ``tau``, ``w_cond``, and ``w_pot``, it delegates to
    ``snn_lnn_hybrid_rollout_np(..., cfg=cfg)`` so every config field applies.

    Args:
        x0: Initial real state array of shape ``(L, D)`` (with ``D == cfg.embed_dim``).
        layer_params: List of ``K`` dicts with ``butterfly_logits``,
            ``snn_contraction`` (scalar in ``[0, 1]``), optional
            ``fusion_gamma``, and optional rollout keys ``tau``, ``w_cond``,
            ``w_pot``.
        cfg: Shared ``SNNLNNHybridConfig``.

    Returns:
        Tuple ``(final_state, per_layer_energies)``.

    """
    h = np.asarray(x0, dtype=np.float64)
    if h.ndim < 1 or h.shape[-1] != cfg.embed_dim:
        raise ValueError(
            f"x0 trailing dimension must match cfg.embed_dim={cfg.embed_dim}, "
            f"got shape {h.shape}."
        )
    default_gamma = 1.0 / (1.0 + math.exp(-cfg.init_fusion_bias))
    energies: list[float] = [float(np.sum(h**2))]
    for params in layer_params:
        fusion_gamma = float(params.get("fusion_gamma", default_gamma))
        if {"tau", "w_cond", "w_pot"}.issubset(params):
            h = snn_lnn_hybrid_rollout_np(
                u_seq=h,
                tau=params["tau"],
                w_cond=params["w_cond"],
                w_pot=params["w_pot"],
                butterfly_logits=params["butterfly_logits"],
                fusion_gamma=fusion_gamma,
                cfg=cfg,
            ).output
        else:
            scale = float(params["snn_contraction"])
            if not (0.0 <= scale <= 1.0):
                raise ValueError("snn_contraction must lie in [0, 1].")
            # |box_radius * tanh(h / box_radius)| <= |h| for all box_radius > 0.
            snn_branch = scale * cfg.box_radius * np.tanh(h / cfg.box_radius)
            h, _ = snn_lnn_coupled_fusion_np(
                h_vec=h,
                v_vec=snn_branch,
                butterfly_logits=params["butterfly_logits"],
                fusion_gamma=fusion_gamma,
            )
        energies.append(float(np.sum(h**2)))
    return h, energies


# ---------------------------------------------------------------------------
# PyTorch nn.Module implementations (guarded by HAS_TORCH)
# ---------------------------------------------------------------------------

if HAS_TORCH:

    class EventTriggeredLiquidCell(nn.Module):
        """Event-triggered exact closed-form LNN cell with bounded attractor."""

        def __init__(self, cfg: SNNLNNHybridConfig) -> None:
            """Initialize base time constants and conductance/potential projections."""
            super().__init__()
            self.cfg = cfg
            self.raw_tau = nn.Parameter(torch.zeros(cfg.embed_dim))
            self.cond_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
            self.pot_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)

        def forward(
            self,
            h: torch.Tensor,
            u_bounded: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run one event-triggered liquid step."""
            tau = self.cfg.tau_min + F.softplus(self.raw_tau)
            silent = torch.exp(-self.cfg.dt / tau) * h
            if self.cfg.hard_event_gate:
                # 每个样本独立判断，整行静默时跳过两个稠密投影。
                rows = gate.bool().any(dim=-1)
                if not rows.any():
                    return silent, tau.expand_as(h)
                drive = u_bounded[rows]
                state = h[rows]
            else:
                drive = u_bounded
                state = h
            f_cond = F.softplus(self.cond_proj(drive))
            pot_a = self.cfg.box_radius * torch.tanh(self.pot_proj(drive))
            rate = (1.0 / tau) + f_cond
            h_star = (f_cond * pot_a) / rate
            active = h_star + (state - h_star) * torch.exp(-rate * self.cfg.dt)
            tau_eff = tau / (1.0 + tau * f_cond)
            if self.cfg.hard_event_gate:
                h_next = silent.clone()
                h_next[rows] = torch.where(gate[rows].bool(), active, silent[rows])
                effective = tau.expand_as(h).clone()
                effective[rows] = torch.where(gate[rows].bool(), tau_eff, tau)
                return h_next, effective
            return (1.0 - gate) * silent + gate * active, tau_eff

    class BoundedLeakySNNCell(nn.Module):
        """Leaky SNN cell with proved bounded membrane reset and mollifier gate."""

        def __init__(self, cfg: SNNLNNHybridConfig) -> None:
            """Store validated SNN leak, threshold, and mollifier sharpness."""
            super().__init__()
            self.cfg = cfg

        def forward(
            self,
            v: torch.Tensor,
            u_bounded: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run one bounded leaky SNN membrane step."""
            v_pre = self.cfg.snn_leak * v + (1.0 - self.cfg.snn_leak) * u_bounded
            hard_spike = (v_pre >= self.cfg.snn_threshold).to(v.dtype)
            v_next = v_pre - self.cfg.snn_threshold * hard_spike
            if self.cfg.hard_event_gate:
                gate = hard_spike
            else:
                margin = v_pre - self.cfg.snn_threshold
                denom = 1.0 + self.cfg.mollifier_beta * torch.abs(margin)
                gate = 0.5 * (1.0 + (self.cfg.mollifier_beta * margin) / denom)
            return v_next, gate

    class SNNLNNHybridBlock(nn.Module):
        """End-to-end formally verified SNN–LNN coupled block."""

        def __init__(self, cfg: SNNLNNHybridConfig) -> None:
            """Initialize SNN cell, event-triggered LNN cell, and Butterfly fusion."""
            super().__init__()
            self.cfg = cfg
            self.snn_cell = BoundedLeakySNNCell(cfg)
            self.lnn_cell = EventTriggeredLiquidCell(cfg)
            self.num_stages = max(1, math.ceil(math.log2(max(cfg.embed_dim, 2))))
            # 打破 c=0.5 对称锁死，使液态蝶形支路默认满秩且仍严格双随机收缩。
            self.butterfly_logits = nn.Parameter(
                torch.full((self.num_stages, max(1, cfg.embed_dim // 2)), math.log(3.0)),
            )
            self.fusion_logit = nn.Parameter(torch.tensor(cfg.init_fusion_bias))

        def _butterfly_mix(self, x: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
            dim = self.cfg.embed_dim
            out = x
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
            return out

        def forward(self, x: torch.Tensor) -> SNNLNNHybridOutput:
            """Run coupled SNN–LNN sequence rollout on ``(Batch, L, D)``."""
            batch, seq_len, dim = x.shape
            if seq_len == 0 or dim != self.cfg.embed_dim:
                raise ValueError("序列不能为空且通道数须与配置匹配。")
            h = torch.zeros((batch, dim), device=x.device, dtype=x.dtype)
            v = torch.zeros((batch, dim), device=x.device, dtype=x.dtype)
            h_list: list[torch.Tensor] = []
            v_list: list[torch.Tensor] = []
            g_list: list[torch.Tensor] = []
            tau_vals: list[torch.Tensor] = []

            for t in range(seq_len):
                u_b = self.cfg.box_radius * torch.tanh(x[:, t, :])
                v, gate = self.snn_cell(v, u_b)
                h, tau_eff = self.lnn_cell(h, u_b, gate)
                h_list.append(h)
                v_list.append(v)
                g_list.append(gate)
                tau_vals.append(tau_eff.detach().mean())

            h_seq = torch.stack(h_list, dim=1)
            v_seq = torch.stack(v_list, dim=1)
            g_seq = torch.stack(g_list, dim=1)
            gamma = torch.sigmoid(self.fusion_logit)
            probs = torch.sigmoid(self.butterfly_logits)
            ds_error = _mixing_error(probs)
            raw = (1.0 - gamma) * self._butterfly_mix(h_seq, probs) + gamma * v_seq

            # 每个样本逐步结算能量。半精度时升至 FP32 累加避免输入较大时平方溢出，并保证静默时反传有限。
            energy_dtype = (
                torch.float32
                if x.dtype in (torch.float16, torch.bfloat16)
                else x.dtype
            )
            remaining = x.new_zeros((batch, 1), dtype=energy_dtype)
            outputs = []
            for drive, value in zip(x.unbind(1), raw.unbind(1), strict=True):
                drive_e = drive.to(energy_dtype)
                value_e = value.to(energy_dtype)
                available = remaining + drive_e.square().sum(-1, keepdim=True)
                cost = value_e.square().sum(-1, keepdim=True)
                over = cost > available
                ones = torch.ones_like(cost)
                ratio = available / torch.where(over, cost, ones)
                safe = torch.where(over & (available > 0), ratio, ones)
                scale = torch.where(
                    over & (available == 0), torch.zeros_like(safe), safe.sqrt()
                )
                outputs.append(value * scale.to(value.dtype))
                remaining = (available - cost).clamp_min(0)
            fused = torch.stack(outputs, dim=1)
            e_out = fused.detach().to(energy_dtype).square().sum()
            e_ref = x.detach().to(energy_dtype).square().sum()
            return SNNLNNHybridOutput(
                output=fused,
                lnn_states=h_seq,
                snn_membranes=v_seq,
                event_gates=g_seq,
                tau_eff_mean=torch.stack(tau_vals).mean(),
                active_event_rate=g_seq.mean().detach(),
                max_attractor_abs=h_seq.abs().max().detach(),
                max_membrane_abs=v_seq.abs().max().detach(),
                doubly_stochastic_error=ds_error,
                energy_ratio=e_out / torch.where(e_ref > 0, e_ref, 1.),
            )

    class SNNLNNHybridStack(nn.Module):
        """Arbitrary-depth ``K``-layer stack of ``SNNLNNHybridBlock``."""

        def __init__(self, num_layers: int, cfg: SNNLNNHybridConfig) -> None:
            """Initialize ``num_layers`` stacked SNN–LNN hybrid blocks."""
            super().__init__()
            if num_layers <= 0:
                raise ValueError("num_layers must be positive.")
            self.layers = nn.ModuleList(
                [SNNLNNHybridBlock(cfg) for _ in range(num_layers)],
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Run ``K`` stacked coupled SNN–LNN blocks."""
            h = x
            for layer in self.layers:
                h = layer(h).output
            return h
