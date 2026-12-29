#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Physical Field & Wave Dynamics Hardcore Operators (物理场与波动力学硬核算子集)
================================================================================
Zero-Sibling-Dependency, Self-Contained Differentiable Physical Dynamics Library
Implementing 4 Mutually Orthogonal Physical Field & Wave Dynamics Operators:
  1. SchwingerZPEWavePacketOp (Stage 0: 真空零点能安全阀与 Schwinger 量子隧穿波包算子 — 点态对称色散隧穿模)
  2. SymplecticDampedHarmonicHamiltonianOp (Stage I: 辛几何哈密顿相空间流与阻尼简谐振子算子 — J*grad(H) 辛旋转伴随状态法)
  3. ReactionDiffusionField2DOp (Stage II: 2D 图灵反应-扩散偏微分场算子 — 自伴随 2D 空间邻域扩散与形态发生素交叉反应核)
  4. DBIGaugeMembraneDampingOp (Stage VI: DBI 相对论膜张力与规范场洛伦兹磁通有界阻尼算子 — 双曲应力与反对称规范曲率)
  5. UnifiedPhysicalWaveDynamicsLayer (多阶段物理场与波动力学混合主干网络，含可学门控与过载保护动态图门控)

Core Engineering Pillars:
  - Positive / Bounded Parameter Reparameterization:
      kappa_eff = softplus(kappa_raw) + 1e-4 > 0,  alpha_eff = sigmoid(alpha_raw) in (0, 1)
  - 8 Native @triton.jit GPU Kernels (4 Forward + 4 Analytical/Adjoint Backward) with
      On-Chip SRAM Register Persistence and Deterministic Full-Parameter Gradients
  - Custom PyTorch torch.autograd.Function & nn.Module Wrappers + Deterministic
      Double-Precision NumPy Analytical & SRAM-Tiled Engines
  - Triple Bit-Level Equivalence (< 1e-14) & Central Finite-Difference Gradcheck (< 1e-8)
  - 5-Dimensional Formal Operator Independence Audit & LOOO Cross-Validation
"""

from __future__ import annotations

import ast
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

# ==============================================================================
# Optional PyTorch & Triton Detection with Deterministic CPU Fallback Shim
# ==============================================================================
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore
    nn = None  # type: ignore

try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tld
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

    class _TritonDummy:
        @staticmethod
        def jit(fn: Optional[Callable] = None, **kwargs) -> Callable:
            if fn is not None:
                return fn

            def _decorator(f: Callable) -> Callable:
                return f

            return _decorator

        @staticmethod
        def cdiv(x: int, y: int) -> int:
            return (x + y - 1) // y

        @staticmethod
        def next_power_of_2(n: int) -> int:
            if n <= 1:
                return 1
            return 1 << (n - 1).bit_length()

    class _TritonLangDummy:
        constexpr = int
        float32 = float
        float64 = float

    triton = _TritonDummy()  # type: ignore
    tl = _TritonLangDummy()  # type: ignore
    tld = None  # type: ignore


# ==============================================================================
# 0. Universal Reparameterization Primitives (正性/有界重参数化与导数算子)
# ==============================================================================
EPS_ZPE: float = 1e-4


def _numpy_input(tensor: torch.Tensor) -> np.ndarray:
    """NumPy 不直接接收 BF16，先提升到 FP32，并拷贝以避免与调用方共享存储。"""
    value = tensor.detach().cpu()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.numpy().copy()


__all__ = [
    "PhysicalWaveDynamicsConfig",
    "SchwingerZPEWavePacketOp",
    "SymplecticDampedHarmonicHamiltonianOp",
    "ReactionDiffusionField2DOp",
    "DBIGaugeMembraneDampingOp",
    "UnifiedPhysicalWaveDynamicsLayer",
    "SchwingerZPEWaveAutogradFn",
    "SymplecticDampedHarmonicAutogradFn",
    "ReactionDiffusion2DAutogradFn",
    "DBIGaugeMembraneAutogradFn",
    "SchwingerZPEWavePacketModule",
    "SymplecticDampedHarmonicModule",
    "ReactionDiffusionField2DModule",
    "DBIGaugeMembraneDampingModule",
    "UnifiedPhysicalWaveDynamicsModule",
]

def softplus_pos_np(x: np.ndarray, eps: float = EPS_ZPE) -> np.ndarray:
    """Numerically stable softplus(x) + eps > 0."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x_arr))) + np.maximum(x_arr, 0.0) + eps


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid(x) in (0, 1)."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(
        x_arr >= 0.0,
        1.0 / (1.0 + np.exp(-x_arr)),
        np.exp(x_arr) / (1.0 + np.exp(x_arr)),
    )


def d_softplus_np(x: np.ndarray) -> np.ndarray:
    """Derivative of softplus(x) + eps w.r.t. x, which is sigmoid(x)."""
    return sigmoid_np(x)


def d_sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid(x) w.r.t. x, which is s * (1 - s)."""
    s = sigmoid_np(x)
    return s * (1.0 - s)


# ==============================================================================
# 1. Complete @triton.jit GPU Kernels (4 Forward + 4 Zero-Atomic Adjoint Backward)
#    Multi-precision (fp64 / fp32 / bf16 / fp16), dynamic shapes (do_not_specialize),
#    and no atomic reductions (100% bitwise deterministic).
# ==============================================================================
@triton.jit
def _tl_exp(x, FP64: tl.constexpr):
    if FP64:
        return tld.exp(x)
    return tl.exp(x)


@triton.jit
def _tl_log(x, FP64: tl.constexpr):
    if FP64:
        return tld.log(x)
    return tl.log(x)


@triton.jit
def _tl_sigmoid(x, FP64: tl.constexpr):
    pos = x >= 0.0
    z_pos = _tl_exp(-tl.where(pos, x, 0.0), FP64)
    z_neg = _tl_exp(tl.where(pos, 0.0, x), FP64)
    return tl.where(pos, 1.0 / (1.0 + z_pos), z_neg / (1.0 + z_neg))


@triton.jit
def _tl_softplus_pos(x, eps, FP64: tl.constexpr):
    return _tl_log(1.0 + _tl_exp(-tl.abs(x), FP64), FP64) + tl.maximum(x, 0.0) + eps


@triton.jit(do_not_specialize=["N_TOKENS", "D", "stride_xl", "stride_xd"])
def schwinger_zpe_wave_fwd_kernel(
    X_ptr,
    Omega_raw_ptr,
    M_gap_raw_ptr,
    Alpha_raw_ptr,
    Y_ptr,
    N_TOKENS,
    D,
    stride_xl,
    stride_xd,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_D: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage 0: Vacuum Zero-Point Energy & Schwinger Quantum Tunneling Forward Kernel.
    Loads parameters once per 2D tile [BLOCK_M, BLOCK_D].
    Grid: (triton.cdiv(N_TOKENS, BLOCK_M), triton.cdiv(D, BLOCK_D))
    """
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_m = offs_m < N_TOKENS
    mask_d = offs_d < D
    mask_2d = mask_m[:, None] & mask_d[None, :]

    omega_raw = tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    m_raw = tl.load(M_gap_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    alpha_raw = tl.load(Alpha_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    omega_d = _tl_softplus_pos(omega_raw, EPS_VAL, FP64)[None, :]
    m_gap = _tl_softplus_pos(m_raw, EPS_VAL, FP64)[None, :]
    alpha_eff = _tl_sigmoid(alpha_raw, FP64)[None, :]

    ptrs = offs_m[:, None] * stride_xl + offs_d[None, :] * stride_xd
    x = tl.load(X_ptr + ptrs, mask=mask_2d, other=0.0).to(ACC)

    e_vac = x * x + omega_d * omega_d + EPS_VAL
    inv_sqrt_evac = 1.0 / tl.sqrt(e_vac)
    g_schw = _tl_exp(-(m_gap * m_gap) / e_vac, FP64)
    amp = x * (1.0 + alpha_eff * omega_d * inv_sqrt_evac)
    y = g_schw * amp

    tl.store(Y_ptr + ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask_2d)


@triton.jit(do_not_specialize=["N_TOKENS", "D", "NUM_CTAS", "stride_xl", "stride_xd"])
def schwinger_zpe_wave_bwd_kernel(
    X_ptr,
    DY_ptr,
    Omega_raw_ptr,
    M_gap_raw_ptr,
    Alpha_raw_ptr,
    DX_ptr,
    DOmega_part_ptr,
    DM_gap_part_ptr,
    DAlpha_part_ptr,
    N_TOKENS,
    D,
    NUM_CTAS,
    stride_xl,
    stride_xd,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_D: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage 0: Zero-Atomic Deterministic Analytical Backward Kernel.
    Uses grid-stride 2D tiles [BLOCK_M, BLOCK_D] with in-register parameter
    reduction and coalesced partial stores [NUM_CTAS, D] (no atomic reductions).
    Grid: (NUM_CTAS, triton.cdiv(D, BLOCK_D))
    """
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    omega_raw = tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    m_raw = tl.load(M_gap_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    alpha_raw = tl.load(Alpha_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_omega = _tl_sigmoid(omega_raw, FP64)
    sig_m = _tl_sigmoid(m_raw, FP64)
    alpha_eff_1d = _tl_sigmoid(alpha_raw, FP64)
    d_alpha = alpha_eff_1d * (1.0 - alpha_eff_1d)

    omega_d_1d = _tl_softplus_pos(omega_raw, EPS_VAL, FP64)
    m_gap_1d = _tl_softplus_pos(m_raw, EPS_VAL, FP64)

    omega_d = omega_d_1d[None, :]
    m_gap = m_gap_1d[None, :]
    alpha_eff = alpha_eff_1d[None, :]

    acc_d_omega = tl.zeros([BLOCK_D], dtype=ACC)
    acc_d_m = tl.zeros([BLOCK_D], dtype=ACC)
    acc_d_alpha = tl.zeros([BLOCK_D], dtype=ACC)

    n_tiles = tl.cdiv(N_TOKENS, BLOCK_M)
    offs_m_base = tl.arange(0, BLOCK_M)
    for tile_idx in range(pid_c, n_tiles, NUM_CTAS):
        offs_m = tile_idx * BLOCK_M + offs_m_base
        mask_m = offs_m < N_TOKENS
        mask_2d = mask_m[:, None] & mask_d[None, :]
        ptrs = offs_m[:, None] * stride_xl + offs_d[None, :] * stride_xd

        x = tl.load(X_ptr + ptrs, mask=mask_2d, other=0.0).to(ACC)
        dy = tl.load(DY_ptr + ptrs, mask=mask_2d, other=0.0).to(ACC)

        e_vac = x * x + omega_d * omega_d + EPS_VAL
        inv_evac = 1.0 / e_vac
        inv_sqrt_evac = tl.sqrt(inv_evac)
        g_schw = _tl_exp(-(m_gap * m_gap) * inv_evac, FP64)
        amp = x * (1.0 + alpha_eff * omega_d * inv_sqrt_evac)

        g_evac = dy * g_schw * (
            amp * (m_gap * m_gap) * inv_evac * inv_evac
            - 0.5 * alpha_eff * omega_d * x * inv_sqrt_evac * inv_evac
        )
        dx = dy * g_schw * (1.0 + alpha_eff * omega_d * inv_sqrt_evac) + 2.0 * x * g_evac
        tl.store(DX_ptr + ptrs, dx.to(DX_ptr.dtype.element_ty), mask=mask_2d)

        g_om = tl.where(mask_2d, dy * g_schw * alpha_eff * x * inv_sqrt_evac + 2.0 * omega_d * g_evac, 0.0)
        g_mg = tl.where(mask_2d, dy * amp * (-g_schw * 2.0 * m_gap * inv_evac), 0.0)
        g_al = tl.where(mask_2d, dy * g_schw * omega_d * x * inv_sqrt_evac, 0.0)

        acc_d_omega += tl.sum(g_om, axis=0)
        acc_d_m += tl.sum(g_mg, axis=0)
        acc_d_alpha += tl.sum(g_al, axis=0)

    part_off = pid_c * D + offs_d
    tl.store(DOmega_part_ptr + part_off, (sig_omega * acc_d_omega).to(DOmega_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DM_gap_part_ptr + part_off, (sig_m * acc_d_m).to(DM_gap_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DAlpha_part_ptr + part_off, (d_alpha * acc_d_alpha).to(DAlpha_part_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["L", "Dh", "stride_xb", "stride_xl", "stride_xd", "stride_sb", "stride_sl", "stride_sd"])
def persistent_symplectic_harmonic_sram_fwd_kernel(
    U_ptr,
    V_ptr,
    Omega_raw_ptr,
    Gamma_raw_ptr,
    Dt_raw_ptr,
    Kappa_raw_ptr,
    Q_out_ptr,
    P_out_ptr,
    YQ_ptr,
    YP_ptr,
    stride_xb,
    stride_xl,
    stride_xd,
    stride_sb,
    stride_sl,
    stride_sd,
    L,
    Dh,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_DH: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage I: Persistent SRAM Forward Kernel for Symplectic Damped Harmonic Oscillator.
    Maintains (q_t, p_t) in on-chip SRAM registers across dynamic runtime length L.
    Grid: (B, triton.cdiv(Dh, BLOCK_DH))
    """
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DH + tl.arange(0, BLOCK_DH)
    mask_d = offs_d < Dh

    omega_raw = tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    gamma_raw = tl.load(Gamma_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dt_raw = tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    kappa_raw = tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    omega_eff = _tl_softplus_pos(omega_raw, EPS_VAL, FP64)
    gamma_eff = _tl_sigmoid(gamma_raw, FP64)
    dt_eff = _tl_sigmoid(dt_raw, FP64)
    kappa_eff = _tl_softplus_pos(kappa_raw, EPS_VAL, FP64)
    omega_sq = omega_eff * omega_eff

    q_state = tl.zeros([BLOCK_DH], dtype=ACC)
    p_state = tl.zeros([BLOCK_DH], dtype=ACC)

    x_b_base = pid_b * stride_xb + offs_d * stride_xd
    s_b_base = pid_b * stride_sb + offs_d * stride_sd

    for t in range(0, L):
        x_off = x_b_base + t * stride_xl
        s_off = s_b_base + t * stride_sl
        u_t = tl.load(U_ptr + x_off, mask=mask_d, other=0.0).to(ACC)
        v_t = tl.load(V_ptr + x_off, mask=mask_d, other=0.0).to(ACC)

        p_next = (1.0 - gamma_eff) * p_state - dt_eff * omega_sq * q_state + v_t
        q_next = q_state + dt_eff * p_next + u_t

        e_ham = 0.5 * (p_next * p_next + omega_sq * q_next * q_next)
        env = 1.0 / tl.sqrt(1.0 + kappa_eff * e_ham)

        yq_t = env * p_next
        yp_t = -env * omega_eff * q_next

        tl.store(Q_out_ptr + s_off, q_next.to(Q_out_ptr.dtype.element_ty), mask=mask_d)
        tl.store(P_out_ptr + s_off, p_next.to(P_out_ptr.dtype.element_ty), mask=mask_d)
        tl.store(YQ_ptr + x_off, yq_t.to(YQ_ptr.dtype.element_ty), mask=mask_d)
        tl.store(YP_ptr + x_off, yp_t.to(YP_ptr.dtype.element_ty), mask=mask_d)

        q_state = q_next
        p_state = p_next


@triton.jit(do_not_specialize=["L", "Dh", "stride_xb", "stride_xl", "stride_xd", "stride_sb", "stride_sl", "stride_sd"])
def persistent_symplectic_harmonic_adjoint_bwd_kernel(
    Q_ptr,
    P_ptr,
    DYQ_ptr,
    DYP_ptr,
    Omega_raw_ptr,
    Gamma_raw_ptr,
    Dt_raw_ptr,
    Kappa_raw_ptr,
    DU_ptr,
    DV_ptr,
    DOmega_part_ptr,
    DGamma_part_ptr,
    DDt_part_ptr,
    DKappa_part_ptr,
    stride_xb,
    stride_xl,
    stride_xd,
    stride_sb,
    stride_sl,
    stride_sd,
    L,
    Dh,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_DH: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage I: Zero-Atomic Persistent SRAM Discrete Adjoint Backward Kernel.
    Sweeps backward t = L-1 .. 0, reuses (q_t, p_t) across adjacent steps to halve
    trajectory HBM loads, and writes per-batch parameter partials [B, Dh] with zero atomics.
    Grid: (B, triton.cdiv(Dh, BLOCK_DH))
    """
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DH + tl.arange(0, BLOCK_DH)
    mask_d = offs_d < Dh

    omega_raw = tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    gamma_raw = tl.load(Gamma_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dt_raw = tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    kappa_raw = tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_omega = _tl_sigmoid(omega_raw, FP64)
    gamma_eff = _tl_sigmoid(gamma_raw, FP64)
    d_gamma = gamma_eff * (1.0 - gamma_eff)
    dt_eff = _tl_sigmoid(dt_raw, FP64)
    d_dt = dt_eff * (1.0 - dt_eff)
    sig_kappa = _tl_sigmoid(kappa_raw, FP64)

    omega_eff = _tl_softplus_pos(omega_raw, EPS_VAL, FP64)
    kappa_eff = _tl_softplus_pos(kappa_raw, EPS_VAL, FP64)
    omega_sq = omega_eff * omega_eff

    lam_q_next = tl.zeros([BLOCK_DH], dtype=ACC)
    lam_p_next = tl.zeros([BLOCK_DH], dtype=ACC)

    acc_d_omega = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_gamma = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_dt = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_kappa = tl.zeros([BLOCK_DH], dtype=ACC)

    x_b_base = pid_b * stride_xb + offs_d * stride_xd
    s_b_base = pid_b * stride_sb + offs_d * stride_sd

    # Preload terminal state (t = L - 1) so each backward step loads only (t - 1)
    last_s_off = s_b_base + (L - 1) * stride_sl
    has_last = mask_d & (L > 0)
    q_t = tl.load(Q_ptr + last_s_off, mask=has_last, other=0.0).to(ACC)
    p_t = tl.load(P_ptr + last_s_off, mask=has_last, other=0.0).to(ACC)

    for step_rev in range(0, L):
        t = L - 1 - step_rev
        x_off = x_b_base + t * stride_xl
        dyq_t = tl.load(DYQ_ptr + x_off, mask=mask_d, other=0.0).to(ACC)
        dyp_t = tl.load(DYP_ptr + x_off, mask=mask_d, other=0.0).to(ACC)

        has_prev = mask_d & (t > 0)
        prev_s_off = s_b_base + tl.maximum(t - 1, 0) * stride_sl
        q_prev = tl.load(Q_ptr + prev_s_off, mask=has_prev, other=0.0).to(ACC)
        p_prev = tl.load(P_ptr + prev_s_off, mask=has_prev, other=0.0).to(ACC)

        e_ham = 0.5 * (p_t * p_t + omega_sq * q_t * q_t)
        inv_denom = 1.0 / (1.0 + kappa_eff * e_ham)
        env = tl.sqrt(inv_denom)
        env_cubed = env * inv_denom

        g_env = dyq_t * p_t - dyp_t * omega_eff * q_t
        g_eham = -0.5 * kappa_eff * env_cubed * g_env
        acc_d_kappa += -0.5 * e_ham * env_cubed * g_env

        g_qt = -env * omega_eff * dyp_t + g_eham * omega_sq * q_t
        g_pt = env * dyq_t + g_eham * p_t

        lam_q = g_qt + lam_q_next
        lam_p = g_pt + dt_eff * lam_q + lam_p_next

        tl.store(DU_ptr + x_off, lam_q.to(DU_ptr.dtype.element_ty), mask=mask_d)
        tl.store(DV_ptr + x_off, lam_p.to(DV_ptr.dtype.element_ty), mask=mask_d)

        acc_d_dt += lam_q * p_t - lam_p * omega_sq * q_prev
        acc_d_gamma += -lam_p * p_prev
        acc_d_omega += -env * q_t * dyp_t + g_eham * omega_eff * q_t * q_t - 2.0 * dt_eff * omega_eff * q_prev * lam_p

        lam_q_next = lam_q - dt_eff * omega_sq * lam_p
        lam_p_next = (1.0 - gamma_eff) * lam_p
        q_t = q_prev
        p_t = p_prev

    part_off = pid_b * Dh + offs_d
    tl.store(DOmega_part_ptr + part_off, (sig_omega * acc_d_omega).to(DOmega_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DGamma_part_ptr + part_off, (d_gamma * acc_d_gamma).to(DGamma_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DDt_part_ptr + part_off, (d_dt * acc_d_dt).to(DDt_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DKappa_part_ptr + part_off, (sig_kappa * acc_d_kappa).to(DKappa_part_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_PIX", "Hs", "Ws", "Dr", "NUM_CTAS", "stride_b", "stride_h", "stride_w", "stride_d"])
def reaction_diffusion_2d_stencil_fwd_kernel(
    U_ptr,
    V_ptr,
    Du_raw_ptr,
    Dv_raw_ptr,
    Dt_raw_ptr,
    Eps_raw_ptr,
    B_raw_ptr,
    Kappa_raw_ptr,
    YU_ptr,
    YV_ptr,
    stride_b,
    stride_h,
    stride_w,
    stride_d,
    N_PIX,
    Hs,
    Ws,
    Dr,
    NUM_CTAS,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_DR: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage II: 2D Nonlocal Neighbor Diffusion & Cross-Species Turing Reaction Kernel.
    Loads all 6 parameter vectors once per CTA and grid-strides over 2D lattice sites.
    Grid: (NUM_CTAS, triton.cdiv(Dr, BLOCK_DR))
    """
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DR + tl.arange(0, BLOCK_DR)
    mask_d = offs_d < Dr

    du_raw = tl.load(Du_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dv_raw = tl.load(Dv_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dt_raw = tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    eps_raw = tl.load(Eps_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    b_raw = tl.load(B_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    kappa_raw = tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    du_eff = 0.25 * _tl_sigmoid(du_raw, FP64)
    dv_eff = 0.25 * _tl_sigmoid(dv_raw, FP64)
    dt_eff = _tl_sigmoid(dt_raw, FP64)
    eps_eff = _tl_sigmoid(eps_raw, FP64)
    b_eff = _tl_softplus_pos(b_raw, EPS_VAL, FP64)
    kappa_eff = _tl_softplus_pos(kappa_raw, EPS_VAL, FP64)

    d_off = offs_d * stride_d
    for pid_bhw in range(pid_c, N_PIX, NUM_CTAS):
        w_idx = pid_bhw % Ws
        hw_rem = pid_bhw // Ws
        h_idx = hw_rem % Hs
        b_idx = hw_rem // Hs

        center_off = b_idx * stride_b + h_idx * stride_h + w_idx * stride_w + d_off
        u_c = tl.load(U_ptr + center_off, mask=mask_d, other=0.0).to(ACC)
        v_c = tl.load(V_ptr + center_off, mask=mask_d, other=0.0).to(ACC)

        m_up = mask_d & (h_idx > 0)
        m_dn = mask_d & (h_idx + 1 < Hs)
        m_lf = mask_d & (w_idx > 0)
        m_rt = mask_d & (w_idx + 1 < Ws)

        u_up = tl.load(U_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
        u_dn = tl.load(U_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
        u_lf = tl.load(U_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
        u_rt = tl.load(U_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)
        nb_u = u_up + u_dn + u_lf + u_rt

        v_up = tl.load(V_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
        v_dn = tl.load(V_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
        v_lf = tl.load(V_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
        v_rt = tl.load(V_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)
        nb_v = v_up + v_dn + v_lf + v_rt

        s_react = 1.0 / (1.0 + kappa_eff * (u_c * u_c + v_c * v_c))
        ru = -v_c - (u_c * u_c * u_c) / 3.0
        rv = u_c - b_eff * (v_c * v_c * v_c) / 3.0

        yu = dt_eff * (du_eff * nb_u + s_react * ru)
        yv = dt_eff * (dv_eff * nb_v + eps_eff * s_react * rv)

        tl.store(YU_ptr + center_off, yu.to(YU_ptr.dtype.element_ty), mask=mask_d)
        tl.store(YV_ptr + center_off, yv.to(YV_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_PIX", "Hs", "Ws", "Dr", "NUM_CTAS", "stride_b", "stride_h", "stride_w", "stride_d"])
def reaction_diffusion_2d_adjoint_bwd_kernel(
    U_ptr,
    V_ptr,
    DYU_ptr,
    DYV_ptr,
    Du_raw_ptr,
    Dv_raw_ptr,
    Dt_raw_ptr,
    Eps_raw_ptr,
    B_raw_ptr,
    Kappa_raw_ptr,
    DU_in_ptr,
    DV_in_ptr,
    DDu_part_ptr,
    DDv_part_ptr,
    DDt_part_ptr,
    DEps_part_ptr,
    DB_part_ptr,
    DKappa_part_ptr,
    stride_b,
    stride_h,
    stride_w,
    stride_d,
    N_PIX,
    Hs,
    Ws,
    Dr,
    NUM_CTAS,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_DR: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage II: Zero-Atomic Self-Adjoint 4-Neighbor Spatial Stencil Backward Kernel.
    Accumulates all 6 parameter gradients in SRAM registers across assigned lattice
    sites and stores deterministic partials [NUM_CTAS, Dr] (no atomic reductions).
    Grid: (NUM_CTAS, triton.cdiv(Dr, BLOCK_DR))
    """
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DR + tl.arange(0, BLOCK_DR)
    mask_d = offs_d < Dr

    du_raw = tl.load(Du_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dv_raw = tl.load(Dv_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dt_raw = tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    eps_raw = tl.load(Eps_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    b_raw = tl.load(B_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    kappa_raw = tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_du = _tl_sigmoid(du_raw, FP64)
    sig_dv = _tl_sigmoid(dv_raw, FP64)
    dt_eff = _tl_sigmoid(dt_raw, FP64)
    eps_eff = _tl_sigmoid(eps_raw, FP64)
    sig_b = _tl_sigmoid(b_raw, FP64)
    sig_kappa = _tl_sigmoid(kappa_raw, FP64)

    du_eff = 0.25 * sig_du
    dv_eff = 0.25 * sig_dv
    b_eff = _tl_softplus_pos(b_raw, EPS_VAL, FP64)
    kappa_eff = _tl_softplus_pos(kappa_raw, EPS_VAL, FP64)

    acc_d_du = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_dv = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_dt = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_eps = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_b = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_kap = tl.zeros([BLOCK_DR], dtype=ACC)

    d_off = offs_d * stride_d
    for pid_bhw in range(pid_c, N_PIX, NUM_CTAS):
        w_idx = pid_bhw % Ws
        hw_rem = pid_bhw // Ws
        h_idx = hw_rem % Hs
        b_idx = hw_rem // Hs

        center_off = b_idx * stride_b + h_idx * stride_h + w_idx * stride_w + d_off
        u_c = tl.load(U_ptr + center_off, mask=mask_d, other=0.0).to(ACC)
        v_c = tl.load(V_ptr + center_off, mask=mask_d, other=0.0).to(ACC)
        dyu_c = tl.load(DYU_ptr + center_off, mask=mask_d, other=0.0).to(ACC)
        dyv_c = tl.load(DYV_ptr + center_off, mask=mask_d, other=0.0).to(ACC)

        m_up = mask_d & (h_idx > 0)
        m_dn = mask_d & (h_idx + 1 < Hs)
        m_lf = mask_d & (w_idx > 0)
        m_rt = mask_d & (w_idx + 1 < Ws)

        nb_u = (
            tl.load(U_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
            + tl.load(U_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
            + tl.load(U_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
            + tl.load(U_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)
        )
        nb_v = (
            tl.load(V_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
            + tl.load(V_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
            + tl.load(V_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
            + tl.load(V_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)
        )
        nb_dyu = (
            tl.load(DYU_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
            + tl.load(DYU_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
            + tl.load(DYU_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
            + tl.load(DYU_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)
        )
        nb_dyv = (
            tl.load(DYV_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
            + tl.load(DYV_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
            + tl.load(DYV_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
            + tl.load(DYV_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)
        )

        e_uv = u_c * u_c + v_c * v_c
        s_react = 1.0 / (1.0 + kappa_eff * e_uv)
        ru = -v_c - (u_c * u_c * u_c) / 3.0
        rv = u_c - b_eff * (v_c * v_c * v_c) / 3.0

        rate_u = du_eff * nb_u + s_react * ru
        rate_v = dv_eff * nb_v + eps_eff * s_react * rv

        g_rate_u = dyu_c * dt_eff
        g_rate_v = dyv_c * dt_eff

        g_s = g_rate_u * ru + g_rate_v * eps_eff * rv
        s_sq = s_react * s_react
        g_euv = -g_s * kappa_eff * s_sq

        g_ru = g_rate_u * s_react
        g_rv = g_rate_v * eps_eff * s_react

        du_in = dt_eff * du_eff * nb_dyu + g_ru * (-u_c * u_c) + g_rv + 2.0 * u_c * g_euv
        dv_in = dt_eff * dv_eff * nb_dyv - g_ru - g_rv * b_eff * (v_c * v_c) + 2.0 * v_c * g_euv

        tl.store(DU_in_ptr + center_off, du_in.to(DU_in_ptr.dtype.element_ty), mask=mask_d)
        tl.store(DV_in_ptr + center_off, dv_in.to(DV_in_ptr.dtype.element_ty), mask=mask_d)

        acc_d_du += g_rate_u * nb_u
        acc_d_dv += g_rate_v * nb_v
        acc_d_dt += dyu_c * rate_u + dyv_c * rate_v
        acc_d_eps += g_rate_v * s_react * rv
        acc_d_b += g_rate_v * eps_eff * s_react * (-(v_c * v_c * v_c) / 3.0)
        acc_d_kap += -g_s * e_uv * s_sq

    part_off = pid_c * Dr + offs_d
    tl.store(DDu_part_ptr + part_off, (acc_d_du * 0.25 * sig_du * (1.0 - sig_du)).to(DDu_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DDv_part_ptr + part_off, (acc_d_dv * 0.25 * sig_dv * (1.0 - sig_dv)).to(DDv_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DDt_part_ptr + part_off, (acc_d_dt * dt_eff * (1.0 - dt_eff)).to(DDt_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DEps_part_ptr + part_off, (acc_d_eps * eps_eff * (1.0 - eps_eff)).to(DEps_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DB_part_ptr + part_off, (acc_d_b * sig_b).to(DB_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DKappa_part_ptr + part_off, (acc_d_kap * sig_kappa).to(DKappa_part_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_TOKENS", "Dg", "stride_bl", "stride_d"])
def dbi_gauge_membrane_damping_fwd_kernel(
    X1_ptr,
    X2_ptr,
    Tau_raw_ptr,
    Beta_raw_ptr,
    Chi_raw_ptr,
    Mu_mem_ptr,
    A_gauge_ptr,
    Y1_ptr,
    Y2_ptr,
    N_TOKENS,
    Dg,
    stride_bl,
    stride_d,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_DG: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage VI: Dirac-Born-Infeld (DBI) Relativistic Membrane Stress & Gauge Flux Forward Kernel.
    2D tiled [BLOCK_M, BLOCK_DG] with single parameter load per tile.
    Grid: (triton.cdiv(N_TOKENS, BLOCK_M), triton.cdiv(Dg, BLOCK_DG))
    """
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_DG + tl.arange(0, BLOCK_DG)
    mask_m = offs_m < N_TOKENS
    mask_d = offs_d < Dg
    mask_2d = mask_m[:, None] & mask_d[None, :]

    tau_raw = tl.load(Tau_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    beta_raw = tl.load(Beta_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    chi_raw = tl.load(Chi_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    mu_mem = tl.load(Mu_mem_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)[None, :]
    a_gauge = tl.load(A_gauge_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)[None, :]

    tau_eff = _tl_softplus_pos(tau_raw, EPS_VAL, FP64)[None, :]
    beta_eff = _tl_softplus_pos(beta_raw, EPS_VAL, FP64)[None, :]
    chi_eff = _tl_sigmoid(chi_raw, FP64)[None, :]

    base = offs_m[:, None] * stride_bl + offs_d[None, :] * stride_d
    x1 = tl.load(X1_ptr + base, mask=mask_2d, other=0.0).to(ACC)
    x2 = tl.load(X2_ptr + base, mask=mask_2d, other=0.0).to(ACC)

    d1 = x1 - mu_mem
    d2 = x2 + mu_mem
    e_stretch = d1 * d1 + d2 * d2
    f_flux = x1 * x2 + a_gauge * (x1 - x2)

    rad = 1.0 + (tau_eff * tau_eff) * e_stretch + (beta_eff * beta_eff) * (f_flux * f_flux)
    d_dbi = 1.0 / tl.sqrt(rad)

    y1 = d_dbi * (-tau_eff * d1 + chi_eff * f_flux * x2)
    y2 = d_dbi * (tau_eff * d2 - chi_eff * f_flux * x1)

    tl.store(Y1_ptr + base, y1.to(Y1_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(Y2_ptr + base, y2.to(Y2_ptr.dtype.element_ty), mask=mask_2d)


@triton.jit(do_not_specialize=["N_TOKENS", "Dg", "NUM_CTAS", "stride_bl", "stride_d"])
def dbi_gauge_membrane_damping_bwd_kernel(
    X1_ptr,
    X2_ptr,
    DY1_ptr,
    DY2_ptr,
    Tau_raw_ptr,
    Beta_raw_ptr,
    Chi_raw_ptr,
    Mu_mem_ptr,
    A_gauge_ptr,
    DX1_ptr,
    DX2_ptr,
    DTau_part_ptr,
    DBeta_part_ptr,
    DChi_part_ptr,
    DMu_part_ptr,
    DA_part_ptr,
    N_TOKENS,
    Dg,
    NUM_CTAS,
    stride_bl,
    stride_d,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_DG: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    Stage VI: Zero-Atomic Deterministic Analytical Backward Kernel for DBI Membrane & Gauge Flux.
    Uses grid-stride 2D tiles [BLOCK_M, BLOCK_DG] with in-register reduction and
    coalesced partial stores [NUM_CTAS, Dg] (no atomic reductions).
    Grid: (NUM_CTAS, triton.cdiv(Dg, BLOCK_DG))
    """
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DG + tl.arange(0, BLOCK_DG)
    mask_d = offs_d < Dg

    tau_raw = tl.load(Tau_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    beta_raw = tl.load(Beta_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    chi_raw = tl.load(Chi_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    mu_mem_1d = tl.load(Mu_mem_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    a_gauge_1d = tl.load(A_gauge_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_tau = _tl_sigmoid(tau_raw, FP64)
    sig_beta = _tl_sigmoid(beta_raw, FP64)
    chi_eff_1d = _tl_sigmoid(chi_raw, FP64)
    d_chi = chi_eff_1d * (1.0 - chi_eff_1d)

    tau_eff_1d = _tl_softplus_pos(tau_raw, EPS_VAL, FP64)
    beta_eff_1d = _tl_softplus_pos(beta_raw, EPS_VAL, FP64)

    tau_eff = tau_eff_1d[None, :]
    beta_eff = beta_eff_1d[None, :]
    chi_eff = chi_eff_1d[None, :]
    mu_mem = mu_mem_1d[None, :]
    a_gauge = a_gauge_1d[None, :]

    acc_d_tau = tl.zeros([BLOCK_DG], dtype=ACC)
    acc_d_beta = tl.zeros([BLOCK_DG], dtype=ACC)
    acc_d_chi = tl.zeros([BLOCK_DG], dtype=ACC)
    acc_d_mu = tl.zeros([BLOCK_DG], dtype=ACC)
    acc_d_ag = tl.zeros([BLOCK_DG], dtype=ACC)

    n_tiles = tl.cdiv(N_TOKENS, BLOCK_M)
    offs_m_base = tl.arange(0, BLOCK_M)
    for tile_idx in range(pid_c, n_tiles, NUM_CTAS):
        offs_m = tile_idx * BLOCK_M + offs_m_base
        mask_m = offs_m < N_TOKENS
        mask_2d = mask_m[:, None] & mask_d[None, :]
        base = offs_m[:, None] * stride_bl + offs_d[None, :] * stride_d

        x1 = tl.load(X1_ptr + base, mask=mask_2d, other=0.0).to(ACC)
        x2 = tl.load(X2_ptr + base, mask=mask_2d, other=0.0).to(ACC)
        dy1 = tl.load(DY1_ptr + base, mask=mask_2d, other=0.0).to(ACC)
        dy2 = tl.load(DY2_ptr + base, mask=mask_2d, other=0.0).to(ACC)

        d1 = x1 - mu_mem
        d2 = x2 + mu_mem
        e_stretch = d1 * d1 + d2 * d2
        f_flux = x1 * x2 + a_gauge * (x1 - x2)

        rad = 1.0 + (tau_eff * tau_eff) * e_stretch + (beta_eff * beta_eff) * (f_flux * f_flux)
        d_dbi = 1.0 / tl.sqrt(rad)

        m1 = -tau_eff * d1 + chi_eff * f_flux * x2
        m2 = tau_eff * d2 - chi_eff * f_flux * x1

        g_dbi = dy1 * m1 + dy2 * m2
        g_m1 = dy1 * d_dbi
        g_m2 = dy2 * d_dbi

        g_rad = -0.5 * (d_dbi / rad) * g_dbi
        g_estretch = g_rad * (tau_eff * tau_eff)
        g_fflux = (
            g_rad * 2.0 * (beta_eff * beta_eff) * f_flux
            + g_m1 * chi_eff * x2
            - g_m2 * chi_eff * x1
        )

        g_d1 = -g_m1 * tau_eff + g_estretch * 2.0 * d1
        g_d2 = g_m2 * tau_eff + g_estretch * 2.0 * d2

        dx1 = g_d1 - g_m2 * chi_eff * f_flux + g_fflux * (x2 + a_gauge)
        dx2 = g_d2 + g_m1 * chi_eff * f_flux + g_fflux * (x1 - a_gauge)

        tl.store(DX1_ptr + base, dx1.to(DX1_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(DX2_ptr + base, dx2.to(DX2_ptr.dtype.element_ty), mask=mask_2d)

        acc_d_tau += tl.sum(tl.where(mask_2d, g_rad * 2.0 * tau_eff * e_stretch - g_m1 * d1 + g_m2 * d2, 0.0), axis=0)
        acc_d_beta += tl.sum(tl.where(mask_2d, g_rad * 2.0 * beta_eff * (f_flux * f_flux), 0.0), axis=0)
        acc_d_chi += tl.sum(tl.where(mask_2d, g_m1 * f_flux * x2 - g_m2 * f_flux * x1, 0.0), axis=0)
        acc_d_mu += tl.sum(tl.where(mask_2d, -g_d1 + g_d2, 0.0), axis=0)
        acc_d_ag += tl.sum(tl.where(mask_2d, g_fflux * (x1 - x2), 0.0), axis=0)

    part_off = pid_c * Dg + offs_d
    tl.store(DTau_part_ptr + part_off, (acc_d_tau * sig_tau).to(DTau_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DBeta_part_ptr + part_off, (acc_d_beta * sig_beta).to(DBeta_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DChi_part_ptr + part_off, (acc_d_chi * d_chi).to(DChi_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DMu_part_ptr + part_off, acc_d_mu.to(DMu_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DA_part_ptr + part_off, acc_d_ag.to(DA_part_ptr.dtype.element_ty), mask=mask_d)


# ==============================================================================
# 2. Operator I: SchwingerZPEWavePacketOp (真空零点能与 Schwinger 隧穿算子)
# ==============================================================================
def schwinger_zpe_wave_forward_numpy(
    x: np.ndarray,
    omega_raw: np.ndarray,
    m_gap_raw: np.ndarray,
    alpha_disp_raw: np.ndarray,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Deterministic Double-Precision NumPy Forward for Schwinger ZPE Wave-Packet Operator."""
    x64 = np.array(x, dtype=np.float64, copy=True)
    omega_raw64 = np.array(omega_raw, dtype=np.float64, copy=True)
    m_raw64 = np.array(m_gap_raw, dtype=np.float64, copy=True)
    alpha_raw64 = np.array(alpha_disp_raw, dtype=np.float64, copy=True)

    omega_d = softplus_pos_np(omega_raw64, eps=eps_zpe)
    m_gap = softplus_pos_np(m_raw64, eps=eps_zpe)
    alpha_eff = sigmoid_np(alpha_raw64)

    e_vac = x64 * x64 + omega_d * omega_d + eps_zpe
    inv_sqrt_evac = 1.0 / np.sqrt(e_vac)
    g_schw = np.exp(-(m_gap * m_gap) / e_vac)
    amp = x64 * (1.0 + alpha_eff * omega_d * inv_sqrt_evac)
    y = g_schw * amp

    cache = {
        "x": x64,
        "omega_raw": omega_raw64,
        "m_gap_raw": m_raw64,
        "alpha_disp_raw": alpha_raw64,
        "omega_d": omega_d,
        "m_gap": m_gap,
        "alpha_eff": alpha_eff,
        "e_vac": e_vac,
        "inv_sqrt_evac": inv_sqrt_evac,
        "g_schw": g_schw,
        "amp": amp,
    }
    return y, cache


def schwinger_zpe_wave_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical Backward Pass for Schwinger ZPE Wave-Packet Operator."""
    dy64 = np.asarray(dy, dtype=np.float64)
    x = cache["x"]
    omega_raw = cache["omega_raw"]
    m_gap_raw = cache["m_gap_raw"]
    alpha_disp_raw = cache["alpha_disp_raw"]
    omega_d = cache["omega_d"]
    m_gap = cache["m_gap"]
    alpha_eff = cache["alpha_eff"]
    e_vac = cache["e_vac"]
    inv_sqrt_evac = cache["inv_sqrt_evac"]
    g_schw = cache["g_schw"]
    amp = cache["amp"]

    inv_evac = 1.0 / e_vac
    g_evac = dy64 * g_schw * (
        amp * (m_gap * m_gap) * (inv_evac * inv_evac)
        - 0.5 * alpha_eff * omega_d * x * inv_sqrt_evac * inv_evac
    )
    dx = dy64 * g_schw * (1.0 + alpha_eff * omega_d * inv_sqrt_evac) + 2.0 * x * g_evac

    reduce_axes = tuple(range(x.ndim - 1))
    d_omega_d = np.sum(dy64 * g_schw * alpha_eff * x * inv_sqrt_evac + 2.0 * omega_d * g_evac, axis=reduce_axes)
    d_m_gap = np.sum(dy64 * amp * (-g_schw * 2.0 * m_gap * inv_evac), axis=reduce_axes)
    d_alpha_eff = np.sum(dy64 * g_schw * omega_d * x * inv_sqrt_evac, axis=reduce_axes)

    d_omega_raw = d_omega_d * d_softplus_np(omega_raw)
    d_m_gap_raw = d_m_gap * d_softplus_np(m_gap_raw)
    d_alpha_disp_raw = d_alpha_eff * d_sigmoid_np(alpha_disp_raw)

    return dx, d_omega_raw, d_m_gap_raw, d_alpha_disp_raw


def schwinger_zpe_wave_sram_tiled_numpy(
    x: np.ndarray,
    omega_raw: np.ndarray,
    m_gap_raw: np.ndarray,
    alpha_disp_raw: np.ndarray,
    block_d: int = 16,
) -> np.ndarray:
    """SRAM Block-Tiled Execution mirroring `schwinger_zpe_wave_fwd_kernel`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = np.asarray(x, dtype=np.float64).reshape(-1, D)
    BL = x_2d.shape[0]
    y_2d = np.zeros_like(x_2d)

    num_blocks_d = triton.cdiv(D, block_d)
    for pid_bl in range(BL):
        for pid_d in range(num_blocks_d):
            d_start = pid_d * block_d
            d_end = min(d_start + block_d, D)
            x_tile = x_2d[pid_bl, d_start:d_end]
            om_tile = softplus_pos_np(omega_raw[d_start:d_end])
            mg_tile = softplus_pos_np(m_gap_raw[d_start:d_end])
            al_tile = sigmoid_np(alpha_disp_raw[d_start:d_end])

            evac_tile = x_tile * x_tile + om_tile * om_tile + EPS_ZPE
            g_tile = np.exp(-(mg_tile * mg_tile) / evac_tile)
            y_2d[pid_bl, d_start:d_end] = g_tile * x_tile * (1.0 + al_tile * om_tile / np.sqrt(evac_tile))

    return y_2d.reshape(orig_shape)


# ==============================================================================
# 3. Operator II: SymplecticDampedHarmonicHamiltonianOp (辛几何阻尼简谐振子算子)
# ==============================================================================
def symplectic_damped_harmonic_forward_numpy(
    x: np.ndarray,
    omega_raw: np.ndarray,
    gamma_raw: np.ndarray,
    dt_raw: np.ndarray,
    kappa_raw: np.ndarray,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Symplectic Euler Phase-Space Integrator with Rational Hamiltonian Energy Envelope.
    Outputs the canonical symplectic vector field J * grad(H) = (+env * p_t, -env * omega_eff * q_t).
    """
    x64 = np.asarray(x, dtype=np.float64)
    B, L, D = x64.shape
    if D % 2 != 0:
        raise ValueError(f"Channel dimension D={D} must be even for phase-space (q, p) splitting.")
    Dh = D // 2

    u = x64[:, :, :Dh]
    v = x64[:, :, Dh:]

    omega_raw64 = np.asarray(omega_raw, dtype=np.float64)
    gamma_raw64 = np.asarray(gamma_raw, dtype=np.float64)
    dt_raw64 = np.asarray(dt_raw, dtype=np.float64)
    kappa_raw64 = np.asarray(kappa_raw, dtype=np.float64)

    omega_eff = softplus_pos_np(omega_raw64, eps=eps_zpe)
    gamma_eff = sigmoid_np(gamma_raw64)
    dt_eff = sigmoid_np(dt_raw64)
    kappa_eff = softplus_pos_np(kappa_raw64, eps=eps_zpe)
    omega_sq = omega_eff * omega_eff

    q_traj = np.zeros((B, L, Dh), dtype=np.float64)
    p_traj = np.zeros((B, L, Dh), dtype=np.float64)
    yq = np.zeros((B, L, Dh), dtype=np.float64)
    yp = np.zeros((B, L, Dh), dtype=np.float64)

    q_prev = np.zeros((B, Dh), dtype=np.float64)
    p_prev = np.zeros((B, Dh), dtype=np.float64)

    for t in range(L):
        p_t = (1.0 - gamma_eff) * p_prev - dt_eff * omega_sq * q_prev + v[:, t, :]
        q_t = q_prev + dt_eff * p_t + u[:, t, :]
        e_ham = 0.5 * (p_t * p_t + omega_sq * q_t * q_t)
        env = 1.0 / np.sqrt(1.0 + kappa_eff * e_ham)

        q_traj[:, t, :] = q_t
        p_traj[:, t, :] = p_t
        yq[:, t, :] = env * p_t
        yp[:, t, :] = -env * omega_eff * q_t

        q_prev = q_t
        p_prev = p_t

    y = np.concatenate([yq, yp], axis=-1)
    cache = {
        "q_traj": q_traj,
        "p_traj": p_traj,
        "omega_raw": omega_raw64,
        "gamma_raw": gamma_raw64,
        "dt_raw": dt_raw64,
        "kappa_raw": kappa_raw64,
        "omega_eff": omega_eff,
        "gamma_eff": gamma_eff,
        "dt_eff": dt_eff,
        "kappa_eff": kappa_eff,
    }
    return y, cache


def symplectic_damped_harmonic_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Discrete Adjoint State Backward Pass for Symplectic Damped Harmonic Oscillator."""
    dy64 = np.asarray(dy, dtype=np.float64)
    q_traj = cache["q_traj"]
    p_traj = cache["p_traj"]
    B, L, Dh = q_traj.shape

    dyq = dy64[:, :, :Dh]
    dyp = dy64[:, :, Dh:]

    omega_raw = cache["omega_raw"]
    gamma_raw = cache["gamma_raw"]
    dt_raw = cache["dt_raw"]
    kappa_raw = cache["kappa_raw"]

    omega_eff = cache["omega_eff"]
    gamma_eff = cache["gamma_eff"]
    dt_eff = cache["dt_eff"]
    kappa_eff = cache["kappa_eff"]
    omega_sq = omega_eff * omega_eff

    du = np.zeros((B, L, Dh), dtype=np.float64)
    dv = np.zeros((B, L, Dh), dtype=np.float64)

    d_omega_eff = np.zeros(Dh, dtype=np.float64)
    d_gamma_eff = np.zeros(Dh, dtype=np.float64)
    d_dt_eff = np.zeros(Dh, dtype=np.float64)
    d_kappa_eff = np.zeros(Dh, dtype=np.float64)

    lam_q_next = np.zeros((B, Dh), dtype=np.float64)
    lam_p_next = np.zeros((B, Dh), dtype=np.float64)

    for t in range(L - 1, -1, -1):
        q_t = q_traj[:, t, :]
        p_t = p_traj[:, t, :]
        q_prev = q_traj[:, t - 1, :] if t > 0 else np.zeros((B, Dh), dtype=np.float64)
        p_prev = p_traj[:, t - 1, :] if t > 0 else np.zeros((B, Dh), dtype=np.float64)

        dyq_t = dyq[:, t, :]
        dyp_t = dyp[:, t, :]

        e_ham = 0.5 * (p_t * p_t + omega_sq * q_t * q_t)
        inv_denom = 1.0 / (1.0 + kappa_eff * e_ham)
        env = np.sqrt(inv_denom)
        env_cubed = env * inv_denom

        g_env = dyq_t * p_t - dyp_t * omega_eff * q_t
        g_eham = -0.5 * kappa_eff * env_cubed * g_env
        d_kappa_eff += np.sum(-0.5 * e_ham * env_cubed * g_env, axis=0)

        g_qt = -env * omega_eff * dyp_t + g_eham * omega_sq * q_t
        g_pt = env * dyq_t + g_eham * p_t

        lam_q = g_qt + lam_q_next
        lam_p = g_pt + dt_eff * lam_q + lam_p_next

        du[:, t, :] = lam_q
        dv[:, t, :] = lam_p

        d_dt_eff += np.sum(lam_q * p_t - lam_p * omega_sq * q_prev, axis=0)
        d_gamma_eff += np.sum(-lam_p * p_prev, axis=0)
        d_omega_eff += np.sum(
            -env * q_t * dyp_t
            + g_eham * omega_eff * q_t * q_t
            - 2.0 * dt_eff * omega_eff * q_prev * lam_p,
            axis=0,
        )

        lam_q_next = lam_q - dt_eff * omega_sq * lam_p
        lam_p_next = (1.0 - gamma_eff) * lam_p

    dx = np.concatenate([du, dv], axis=-1)
    d_omega_raw = d_omega_eff * d_softplus_np(omega_raw)
    d_gamma_raw = d_gamma_eff * d_sigmoid_np(gamma_raw)
    d_dt_raw = d_dt_eff * d_sigmoid_np(dt_raw)
    d_kappa_raw = d_kappa_eff * d_softplus_np(kappa_raw)

    return dx, d_omega_raw, d_gamma_raw, d_dt_raw, d_kappa_raw


def symplectic_damped_harmonic_sram_tiled_numpy(
    x: np.ndarray,
    omega_raw: np.ndarray,
    gamma_raw: np.ndarray,
    dt_raw: np.ndarray,
    kappa_raw: np.ndarray,
    block_dh: int = 8,
) -> np.ndarray:
    """Persistent SRAM-Tiled Execution mirroring `persistent_symplectic_harmonic_sram_fwd_kernel`."""
    B, L, D = x.shape
    Dh = D // 2
    u = x[:, :, :Dh]
    v = x[:, :, Dh:]
    yq = np.zeros((B, L, Dh), dtype=np.float64)
    yp = np.zeros((B, L, Dh), dtype=np.float64)

    num_blocks = triton.cdiv(Dh, block_dh)
    for pid_b in range(B):
        for pid_d in range(num_blocks):
            d0 = pid_d * block_dh
            d1 = min(d0 + block_dh, Dh)
            om_eff = softplus_pos_np(omega_raw[d0:d1])
            om_sq = om_eff * om_eff
            gam = sigmoid_np(gamma_raw[d0:d1])
            dt = sigmoid_np(dt_raw[d0:d1])
            kap = softplus_pos_np(kappa_raw[d0:d1])

            q_reg = np.zeros(d1 - d0, dtype=np.float64)
            p_reg = np.zeros(d1 - d0, dtype=np.float64)
            for t in range(L):
                p_reg = (1.0 - gam) * p_reg - dt * om_sq * q_reg + v[pid_b, t, d0:d1]
                q_reg = q_reg + dt * p_reg + u[pid_b, t, d0:d1]
                e_ham = 0.5 * (p_reg * p_reg + om_sq * q_reg * q_reg)
                env = 1.0 / np.sqrt(1.0 + kap * e_ham)
                yq[pid_b, t, d0:d1] = env * p_reg
                yp[pid_b, t, d0:d1] = -env * om_eff * q_reg

    return np.concatenate([yq, yp], axis=-1)


# ==============================================================================
# 4. Operator III: ReactionDiffusionField2DOp (2D 图灵反应-扩散场算子)
# ==============================================================================
def _infer_2d_grid_shape(L: int) -> Tuple[int, int]:
    """Factorizes sequence length L into a 2D spatial grid (Hs, Ws)."""
    if L <= 0:
        raise ValueError(f"Sequence length must be positive, got {L}")
    hs = int(math.isqrt(L))
    while hs > 1 and (L % hs != 0):
        hs -= 1
    ws = L // hs
    return hs, ws


def _neighbor_diffusion_2d_stencil(field_2d: np.ndarray) -> np.ndarray:
    """
    Self-Adjoint 2D 4-Neighbor Nonlocal Spatial Hopping/Diffusion Stencil:
      N_2D(F)[h, w] = F[h-1, w] + F[h+1, w] + F[h, w-1] + F[h, w+1]
    Strictly self-adjoint ((N_2D)^T = N_2D) and zero-diagonal (orthogonal to pointwise ops).
    """
    out = np.zeros_like(field_2d, dtype=np.float64)
    if field_2d.shape[1] > 1:
        out[:, 1:, :, :] += field_2d[:, :-1, :, :]
        out[:, :-1, :, :] += field_2d[:, 1:, :, :]
    if field_2d.shape[2] > 1:
        out[:, :, 1:, :] += field_2d[:, :, :-1, :]
        out[:, :, :-1, :] += field_2d[:, :, 1:, :]
    return out


def _resolve_2d_grid_shape(L: int, grid_shape: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """Resolves explicit (Hs, Ws) grid topology or falls back to factorization of L."""
    if grid_shape is None:
        return _infer_2d_grid_shape(L)
    hs, ws = int(grid_shape[0]), int(grid_shape[1])
    if hs <= 0 or ws <= 0 or hs * ws != L:
        raise ValueError(f"grid_shape {(hs, ws)} must be positive with hs * ws == {L}.")
    return hs, ws


def reaction_diffusion_2d_forward_numpy(
    x: np.ndarray,
    du_raw: np.ndarray,
    dv_raw: np.ndarray,
    dt_raw: np.ndarray,
    eps_raw: np.ndarray,
    b_raw: np.ndarray,
    kappa_raw: np.ndarray,
    grid_shape: Optional[Tuple[int, int]] = None,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    2D Turing Reaction-Diffusion PDE Differential Operator with Self-Adjoint Nonlocal
    Spatial Hopping Stencil and Cross-Species Morphogen Reaction:
      dU = dt_eff * (Du_eff * N_2D(U) + S_react * (-V - U^3/3))
      dV = dt_eff * (Dv_eff * N_2D(V) + eps_eff * S_react * (U - b_eff * V^3/3))
    """
    x64 = np.asarray(x, dtype=np.float64)
    B, L, D = x64.shape
    if D % 2 != 0:
        raise ValueError(f"Channel dimension D={D} must be even for (Activator U, Inhibitor V) splitting.")
    Dr = D // 2
    Hs, Ws = _resolve_2d_grid_shape(L, grid_shape)

    u_grid = x64[:, :, :Dr].reshape(B, Hs, Ws, Dr)
    v_grid = x64[:, :, Dr:].reshape(B, Hs, Ws, Dr)

    du_raw64 = np.asarray(du_raw, dtype=np.float64)
    dv_raw64 = np.asarray(dv_raw, dtype=np.float64)
    dt_raw64 = np.asarray(dt_raw, dtype=np.float64)
    eps_raw64 = np.asarray(eps_raw, dtype=np.float64)
    b_raw64 = np.asarray(b_raw, dtype=np.float64)
    kappa_raw64 = np.asarray(kappa_raw, dtype=np.float64)

    du_eff = 0.25 * sigmoid_np(du_raw64)
    dv_eff = 0.25 * sigmoid_np(dv_raw64)
    dt_eff = sigmoid_np(dt_raw64)
    eps_eff = sigmoid_np(eps_raw64)
    b_eff = softplus_pos_np(b_raw64, eps=eps_zpe)
    kappa_eff = softplus_pos_np(kappa_raw64, eps=eps_zpe)

    nb_u = _neighbor_diffusion_2d_stencil(u_grid)
    nb_v = _neighbor_diffusion_2d_stencil(v_grid)

    energy_uv = u_grid * u_grid + v_grid * v_grid
    s_react = 1.0 / (1.0 + kappa_eff * energy_uv)

    react_u_raw = -v_grid - (u_grid * u_grid * u_grid) / 3.0
    react_v_raw = u_grid - b_eff * (v_grid * v_grid * v_grid) / 3.0

    rate_u = du_eff * nb_u + s_react * react_u_raw
    rate_v = dv_eff * nb_v + eps_eff * s_react * react_v_raw

    yu_grid = dt_eff * rate_u
    yv_grid = dt_eff * rate_v

    y = np.concatenate([yu_grid.reshape(B, L, Dr), yv_grid.reshape(B, L, Dr)], axis=-1)
    cache = {
        "u_grid": u_grid,
        "v_grid": v_grid,
        "nb_u": nb_u,
        "nb_v": nb_v,
        "energy_uv": energy_uv,
        "s_react": s_react,
        "react_u_raw": react_u_raw,
        "react_v_raw": react_v_raw,
        "rate_u": rate_u,
        "rate_v": rate_v,
        "du_raw": du_raw64,
        "dv_raw": dv_raw64,
        "dt_raw": dt_raw64,
        "eps_raw": eps_raw64,
        "b_raw": b_raw64,
        "kappa_raw": kappa_raw64,
        "du_eff": du_eff,
        "dv_eff": dv_eff,
        "dt_eff": dt_eff,
        "eps_eff": eps_eff,
        "b_eff": b_eff,
        "kappa_eff": kappa_eff,
        "Hs": Hs,
        "Ws": Ws,
    }
    return y, cache


def reaction_diffusion_2d_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical Self-Adjoint Stencil Backward Pass for 2D Turing Reaction-Diffusion PDE."""
    dy64 = np.asarray(dy, dtype=np.float64)
    u_grid = cache["u_grid"]
    v_grid = cache["v_grid"]
    B, Hs, Ws, Dr = u_grid.shape
    L = Hs * Ws

    dyu = dy64[:, :, :Dr].reshape(B, Hs, Ws, Dr)
    dyv = dy64[:, :, Dr:].reshape(B, Hs, Ws, Dr)

    nb_u = cache["nb_u"]
    nb_v = cache["nb_v"]
    energy_uv = cache["energy_uv"]
    s_react = cache["s_react"]
    react_u_raw = cache["react_u_raw"]
    react_v_raw = cache["react_v_raw"]
    rate_u = cache["rate_u"]
    rate_v = cache["rate_v"]

    du_raw = cache["du_raw"]
    dv_raw = cache["dv_raw"]
    dt_raw = cache["dt_raw"]
    eps_raw = cache["eps_raw"]
    b_raw = cache["b_raw"]
    kappa_raw = cache["kappa_raw"]

    du_eff = cache["du_eff"]
    dv_eff = cache["dv_eff"]
    dt_eff = cache["dt_eff"]
    eps_eff = cache["eps_eff"]
    b_eff = cache["b_eff"]
    kappa_eff = cache["kappa_eff"]

    g_rate_u = dyu * dt_eff
    g_rate_v = dyv * dt_eff

    reduce_axes = (0, 1, 2)
    d_dt_eff = np.sum(dyu * rate_u + dyv * rate_v, axis=reduce_axes)
    d_du_eff = np.sum(g_rate_u * nb_u, axis=reduce_axes)
    d_dv_eff = np.sum(g_rate_v * nb_v, axis=reduce_axes)
    d_eps_eff = np.sum(g_rate_v * s_react * react_v_raw, axis=reduce_axes)
    d_b_eff = np.sum(g_rate_v * eps_eff * s_react * (-(v_grid * v_grid * v_grid) / 3.0), axis=reduce_axes)

    g_s_react = g_rate_u * react_u_raw + g_rate_v * eps_eff * react_v_raw
    s_sq = s_react * s_react
    d_kappa_eff = np.sum(-g_s_react * energy_uv * s_sq, axis=reduce_axes)
    g_energy_uv = -g_s_react * kappa_eff * s_sq

    g_react_u_raw = g_rate_u * s_react
    g_react_v_raw = g_rate_v * eps_eff * s_react

    g_nb_u = _neighbor_diffusion_2d_stencil(g_rate_u * du_eff)
    g_nb_v = _neighbor_diffusion_2d_stencil(g_rate_v * dv_eff)

    du_grid = (
        g_nb_u
        + g_react_u_raw * (-u_grid * u_grid)
        + g_react_v_raw
        + 2.0 * u_grid * g_energy_uv
    )
    dv_grid = (
        g_nb_v
        - g_react_u_raw
        - g_react_v_raw * b_eff * (v_grid * v_grid)
        + 2.0 * v_grid * g_energy_uv
    )

    dx = np.concatenate([du_grid.reshape(B, L, Dr), dv_grid.reshape(B, L, Dr)], axis=-1)

    d_du_raw = d_du_eff * 0.25 * d_sigmoid_np(du_raw)
    d_dv_raw = d_dv_eff * 0.25 * d_sigmoid_np(dv_raw)
    d_dt_raw = d_dt_eff * d_sigmoid_np(dt_raw)
    d_eps_raw = d_eps_eff * d_sigmoid_np(eps_raw)
    d_b_raw = d_b_eff * d_softplus_np(b_raw)
    d_kappa_raw = d_kappa_eff * d_softplus_np(kappa_raw)

    return dx, d_du_raw, d_dv_raw, d_dt_raw, d_eps_raw, d_b_raw, d_kappa_raw


def reaction_diffusion_2d_sram_tiled_numpy(
    x: np.ndarray,
    du_raw: np.ndarray,
    dv_raw: np.ndarray,
    dt_raw: np.ndarray,
    eps_raw: np.ndarray,
    b_raw: np.ndarray,
    kappa_raw: np.ndarray,
    block_dr: int = 8,
) -> np.ndarray:
    """2D Stencil Tile Simulator mirroring `reaction_diffusion_2d_stencil_fwd_kernel`."""
    B, L, D = x.shape
    Dr = D // 2
    Hs, Ws = _infer_2d_grid_shape(L)
    u_grid = x[:, :, :Dr].reshape(B, Hs, Ws, Dr)
    v_grid = x[:, :, Dr:].reshape(B, Hs, Ws, Dr)

    yu_grid = np.zeros_like(u_grid)
    yv_grid = np.zeros_like(v_grid)

    num_blocks = triton.cdiv(Dr, block_dr)
    for pid_b in range(B):
        for pid_d in range(num_blocks):
            d0 = pid_d * block_dr
            d1 = min(d0 + block_dr, Dr)
            du_c = 0.25 * sigmoid_np(du_raw[d0:d1])
            dv_c = 0.25 * sigmoid_np(dv_raw[d0:d1])
            dt_c = sigmoid_np(dt_raw[d0:d1])
            eps_c = sigmoid_np(eps_raw[d0:d1])
            b_c = softplus_pos_np(b_raw[d0:d1])
            kap_c = softplus_pos_np(kappa_raw[d0:d1])

            for h in range(Hs):
                for w in range(Ws):
                    u_c = u_grid[pid_b, h, w, d0:d1]
                    v_c = v_grid[pid_b, h, w, d0:d1]

                    u_up = u_grid[pid_b, h - 1, w, d0:d1] if h > 0 else 0.0
                    u_dn = u_grid[pid_b, h + 1, w, d0:d1] if h + 1 < Hs else 0.0
                    u_lf = u_grid[pid_b, h, w - 1, d0:d1] if w > 0 else 0.0
                    u_rt = u_grid[pid_b, h, w + 1, d0:d1] if w + 1 < Ws else 0.0
                    nb_u_pt = u_up + u_dn + u_lf + u_rt

                    v_up = v_grid[pid_b, h - 1, w, d0:d1] if h > 0 else 0.0
                    v_dn = v_grid[pid_b, h + 1, w, d0:d1] if h + 1 < Hs else 0.0
                    v_lf = v_grid[pid_b, h, w - 1, d0:d1] if w > 0 else 0.0
                    v_rt = v_grid[pid_b, h, w + 1, d0:d1] if w + 1 < Ws else 0.0
                    nb_v_pt = v_up + v_dn + v_lf + v_rt

                    s_pt = 1.0 / (1.0 + kap_c * (u_c * u_c + v_c * v_c))
                    ru = -v_c - (u_c * u_c * u_c) / 3.0
                    rv = u_c - b_c * (v_c * v_c * v_c) / 3.0

                    yu_grid[pid_b, h, w, d0:d1] = dt_c * (du_c * nb_u_pt + s_pt * ru)
                    yv_grid[pid_b, h, w, d0:d1] = dt_c * (dv_c * nb_v_pt + eps_c * s_pt * rv)

    return np.concatenate([yu_grid.reshape(B, L, Dr), yv_grid.reshape(B, L, Dr)], axis=-1)


# ==============================================================================
# 5. Operator IV: DBIGaugeMembraneDampingOp (DBI 相对论膜张力与规范场磁通算子)
# ==============================================================================
def _validate_dbi(x, eps_zpe, **params):
    if x.ndim != 3 or x.shape[-1] <= 0 or x.shape[-1] % 2:
        raise ValueError("DBI input requires shape (B, L, D) with positive even width D")
    if not math.isfinite(eps_zpe) or eps_zpe < 0:
        raise ValueError("eps_zpe must be finite and non-negative")
    width = x.shape[-1] // 2
    for name, value in params.items():
        if np.shape(value) != (width,):
            raise ValueError(f"Parameter '{name}' must have shape ({width},), got {tuple(np.shape(value))}")
        if HAS_TORCH and isinstance(x, torch.Tensor) and value.device != x.device:
            raise ValueError(f"Parameter '{name}' must be on {x.device}")


def dbi_gauge_membrane_forward_numpy(
    x: np.ndarray,
    tau_raw: np.ndarray,
    beta_raw: np.ndarray,
    chi_raw: np.ndarray,
    mu_mem: np.ndarray,
    a_gauge: np.ndarray,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Stage VI: Dirac-Born-Infeld (DBI) Relativistic Membrane Stress & Antisymmetric
    Gauge Field Strength Flux Bounded Damping Envelope.
    """
    x64 = np.asarray(x, dtype=np.float64)
    _validate_dbi(x64, eps_zpe, tau_raw=tau_raw, beta_raw=beta_raw, chi_raw=chi_raw,
                  mu_mem=mu_mem, a_gauge=a_gauge)
    Dg = x64.shape[-1] // 2
    x1 = x64[:, :, :Dg]
    x2 = x64[:, :, Dg:]

    tau_raw64 = np.asarray(tau_raw, dtype=np.float64)
    beta_raw64 = np.asarray(beta_raw, dtype=np.float64)
    chi_raw64 = np.asarray(chi_raw, dtype=np.float64)
    mu_mem64 = np.asarray(mu_mem, dtype=np.float64)
    a_gauge64 = np.asarray(a_gauge, dtype=np.float64)

    tau_eff = softplus_pos_np(tau_raw64, eps=eps_zpe)
    beta_eff = softplus_pos_np(beta_raw64, eps=eps_zpe)
    chi_eff = sigmoid_np(chi_raw64)

    d1 = x1 - mu_mem64
    d2 = x2 + mu_mem64
    e_stretch = d1 * d1 + d2 * d2
    f_flux = x1 * x2 + a_gauge64 * (x1 - x2)

    rad = 1.0 + (tau_eff * tau_eff) * e_stretch + (beta_eff * beta_eff) * (f_flux * f_flux)
    d_dbi = 1.0 / np.sqrt(rad)

    m1 = -tau_eff * d1 + chi_eff * f_flux * x2
    m2 = tau_eff * d2 - chi_eff * f_flux * x1

    y1 = d_dbi * m1
    y2 = d_dbi * m2
    y = np.concatenate([y1, y2], axis=-1)

    cache = {
        "eps_zpe": eps_zpe,
        "x1": x1,
        "x2": x2,
        "d1": d1,
        "d2": d2,
        "e_stretch": e_stretch,
        "f_flux": f_flux,
        "rad": rad,
        "d_dbi": d_dbi,
        "m1": m1,
        "m2": m2,
        "tau_raw": tau_raw64,
        "beta_raw": beta_raw64,
        "chi_raw": chi_raw64,
        "mu_mem": mu_mem64,
        "a_gauge": a_gauge64,
        "tau_eff": tau_eff,
        "beta_eff": beta_eff,
        "chi_eff": chi_eff,
    }
    return y, cache


def dbi_gauge_membrane_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical Backward Pass for DBI Relativistic Membrane Stress & Gauge Flux Operator."""
    dy64 = np.asarray(dy, dtype=np.float64)
    x1 = cache["x1"]
    x2 = cache["x2"]
    B, L, Dg = x1.shape
    if dy64.shape != (B, L, 2 * Dg):
        raise ValueError(f"dy shape {dy64.shape} does not match {(B, L, 2 * Dg)}")

    dy1 = dy64[:, :, :Dg]
    dy2 = dy64[:, :, Dg:]

    d1 = cache["d1"]
    d2 = cache["d2"]
    e_stretch = cache["e_stretch"]
    f_flux = cache["f_flux"]
    rad = cache["rad"]
    d_dbi = cache["d_dbi"]
    m1 = cache["m1"]
    m2 = cache["m2"]

    tau_raw = cache["tau_raw"]
    beta_raw = cache["beta_raw"]
    chi_raw = cache["chi_raw"]
    mu_mem = cache["mu_mem"]
    a_gauge = cache["a_gauge"]

    tau_eff = cache["tau_eff"]
    beta_eff = cache["beta_eff"]
    chi_eff = cache["chi_eff"]

    g_dbi = dy1 * m1 + dy2 * m2
    g_m1 = dy1 * d_dbi
    g_m2 = dy2 * d_dbi

    g_rad = -0.5 * (d_dbi / rad) * g_dbi
    reduce_axes = (0, 1)

    d_tau_eff = np.sum(g_rad * 2.0 * tau_eff * e_stretch - g_m1 * d1 + g_m2 * d2, axis=reduce_axes)
    d_beta_eff = np.sum(g_rad * 2.0 * beta_eff * (f_flux * f_flux), axis=reduce_axes)
    d_chi_eff = np.sum(g_m1 * f_flux * x2 - g_m2 * f_flux * x1, axis=reduce_axes)

    g_estretch = g_rad * (tau_eff * tau_eff)
    g_fflux = (
        g_rad * 2.0 * (beta_eff * beta_eff) * f_flux
        + g_m1 * chi_eff * x2
        - g_m2 * chi_eff * x1
    )

    g_d1 = -g_m1 * tau_eff + g_estretch * 2.0 * d1
    g_d2 = g_m2 * tau_eff + g_estretch * 2.0 * d2

    d_mu_mem = np.sum(-g_d1 + g_d2, axis=reduce_axes)
    d_a_gauge = np.sum(g_fflux * (x1 - x2), axis=reduce_axes)

    dx1 = g_d1 - g_m2 * chi_eff * f_flux + g_fflux * (x2 + a_gauge)
    dx2 = g_d2 + g_m1 * chi_eff * f_flux + g_fflux * (x1 - a_gauge)

    dx = np.concatenate([dx1, dx2], axis=-1)
    d_tau_raw = d_tau_eff * d_softplus_np(tau_raw)
    d_beta_raw = d_beta_eff * d_softplus_np(beta_raw)
    d_chi_raw = d_chi_eff * d_sigmoid_np(chi_raw)

    return dx, d_tau_raw, d_beta_raw, d_chi_raw, d_mu_mem, d_a_gauge


def dbi_gauge_membrane_sram_tiled_numpy(
    x: np.ndarray,
    tau_raw: np.ndarray,
    beta_raw: np.ndarray,
    chi_raw: np.ndarray,
    mu_mem: np.ndarray,
    a_gauge: np.ndarray,
    block_dg: int = 8,
    eps_zpe: float = EPS_ZPE,
) -> np.ndarray:
    """SRAM Block-Tiled Execution mirroring `dbi_gauge_membrane_damping_fwd_kernel`."""
    _validate_dbi(x, eps_zpe, tau_raw=tau_raw, beta_raw=beta_raw, chi_raw=chi_raw,
                  mu_mem=mu_mem, a_gauge=a_gauge)
    B, L, D = x.shape
    Dg = D // 2
    x1_2d = x[:, :, :Dg].reshape(-1, Dg)
    x2_2d = x[:, :, Dg:].reshape(-1, Dg)
    BL = x1_2d.shape[0]
    y1_2d = np.zeros_like(x1_2d)
    y2_2d = np.zeros_like(x2_2d)

    num_blocks = triton.cdiv(Dg, block_dg)
    for pid_bl in range(BL):
        for pid_d in range(num_blocks):
            d0 = pid_d * block_dg
            d1_idx = min(d0 + block_dg, Dg)
            c1 = x1_2d[pid_bl, d0:d1_idx]
            c2 = x2_2d[pid_bl, d0:d1_idx]

            tau_c = softplus_pos_np(tau_raw[d0:d1_idx], eps=eps_zpe)
            beta_c = softplus_pos_np(beta_raw[d0:d1_idx], eps=eps_zpe)
            chi_c = sigmoid_np(chi_raw[d0:d1_idx])
            mu_c = mu_mem[d0:d1_idx]
            ag_c = a_gauge[d0:d1_idx]

            d1_c = c1 - mu_c
            d2_c = c2 + mu_c
            e_str = d1_c * d1_c + d2_c * d2_c
            f_flx = c1 * c2 + ag_c * (c1 - c2)
            d_dbi = 1.0 / np.sqrt(1.0 + (tau_c ** 2) * e_str + (beta_c ** 2) * (f_flx ** 2))

            y1_2d[pid_bl, d0:d1_idx] = d_dbi * (-tau_c * d1_c + chi_c * f_flx * c2)
            y2_2d[pid_bl, d0:d1_idx] = d_dbi * (tau_c * d2_c - chi_c * f_flx * c1)

    return np.concatenate([y1_2d.reshape(B, L, Dg), y2_2d.reshape(B, L, Dg)], axis=-1)


# ==============================================================================
# 6. PyTorch Custom Autograd Functions (All 8 Triton Kernels Wired) & nn.Modules
# ==============================================================================
if HAS_TORCH:

    def _pwd_acc_cfg(dtype: "torch.dtype"):
        is_fp64 = bool(dtype == torch.float64)
        acc_dtype = torch.float64 if is_fp64 else torch.float32
        tl_acc = tl.float64 if is_fp64 else tl.float32
        return is_fp64, acc_dtype, tl_acc

    class SchwingerZPEWaveAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            omega_raw: torch.Tensor,
            m_gap_raw: torch.Tensor,
            alpha_disp_raw: torch.Tensor,
            eps_zpe: float = EPS_ZPE,
        ) -> torch.Tensor:
            ctx.eps_zpe = float(eps_zpe)
            orig_shape = x.shape
            D = orig_shape[-1]
            n_tokens = x.numel() // D if D > 0 else 0
            if x.is_cuda and HAS_TRITON and n_tokens > 0:
                x_c = x.contiguous()
                om_c = omega_raw.contiguous()
                mg_c = m_gap_raw.contiguous()
                al_c = alpha_disp_raw.contiguous()
                y = torch.empty_like(x_c)
                is_fp64, _, tl_acc = _pwd_acc_cfg(x_c.dtype)
                block_d = min(128, max(16, triton.next_power_of_2(D)))
                block_m = 16 if is_fp64 else 32
                grid = (triton.cdiv(n_tokens, block_m), triton.cdiv(D, block_d))
                schwinger_zpe_wave_fwd_kernel[grid](
                    x_c, om_c, mg_c, al_c, y,
                    n_tokens, D, D, 1,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_M=block_m,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(x_c, om_c, mg_c, al_c)
                ctx.used_triton = True
                return y

            y_np, cache = schwinger_zpe_wave_forward_numpy(
                _numpy_input(x),
                _numpy_input(omega_raw),
                _numpy_input(m_gap_raw),
                _numpy_input(alpha_disp_raw),
                eps_zpe=ctx.eps_zpe,
            )
            ctx.cache = cache
            ctx.used_triton = False
            ctx.device = x.device
            ctx.dtype = x.dtype
            ctx.param_dtypes = (omega_raw.dtype, m_gap_raw.dtype, alpha_disp_raw.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_c, om_c, mg_c, al_c = ctx.saved_tensors
                D = x_c.shape[-1]
                n_tokens = x_c.numel() // D
                dy_c = dy.to(x_c.dtype).contiguous()
                is_fp64, acc_dtype, tl_acc = _pwd_acc_cfg(x_c.dtype)
                block_d = min(128, max(16, triton.next_power_of_2(D)))
                block_m = 16 if is_fp64 else 32
                n_tiles = triton.cdiv(n_tokens, block_m)
                num_ctas = min(64, n_tiles)

                dx = torch.empty_like(x_c)
                d_om_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                d_mg_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                d_al_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                grid = (num_ctas, triton.cdiv(D, block_d))
                schwinger_zpe_wave_bwd_kernel[grid](
                    x_c, dy_c, om_c, mg_c, al_c,
                    dx, d_om_p, d_mg_p, d_al_p,
                    n_tokens, D, num_ctas, D, 1,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_M=block_m,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    dx.to(dy.dtype),
                    d_om_p.sum(dim=0).to(om_c.dtype),
                    d_mg_p.sum(dim=0).to(mg_c.dtype),
                    d_al_p.sum(dim=0).to(al_c.dtype),
                    None,
                )

            dx_np, d_om, d_mg, d_al = schwinger_zpe_wave_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            om_dt, mg_dt, al_dt = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_om).to(device=dev, dtype=om_dt),
                torch.from_numpy(d_mg).to(device=dev, dtype=mg_dt),
                torch.from_numpy(d_al).to(device=dev, dtype=al_dt),
                None,
            )


    class SymplecticDampedHarmonicAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            omega_raw: torch.Tensor,
            gamma_raw: torch.Tensor,
            dt_raw: torch.Tensor,
            kappa_raw: torch.Tensor,
            eps_zpe: float = EPS_ZPE,
        ) -> torch.Tensor:
            B, L, D = x.shape
            if D % 2 != 0:
                raise ValueError(f"Channel dimension D={D} must be even for phase-space (q, p) splitting.")
            Dh = D // 2
            ctx.eps_zpe = float(eps_zpe)

            if x.is_cuda and HAS_TRITON and B > 0 and L > 0:
                x_c = x.contiguous()
                om_c = omega_raw.contiguous()
                ga_c = gamma_raw.contiguous()
                dt_c = dt_raw.contiguous()
                ka_c = kappa_raw.contiguous()
                is_fp64, acc_dtype, tl_acc = _pwd_acc_cfg(x_c.dtype)

                y = torch.empty_like(x_c)
                q_traj = torch.empty((B, L, Dh), device=x_c.device, dtype=acc_dtype)
                p_traj = torch.empty((B, L, Dh), device=x_c.device, dtype=acc_dtype)
                block_dh = min(128, max(16, triton.next_power_of_2(Dh)))
                grid = (B, triton.cdiv(Dh, block_dh))
                persistent_symplectic_harmonic_sram_fwd_kernel[grid](
                    x_c, x_c[:, :, Dh:],
                    om_c, ga_c, dt_c, ka_c,
                    q_traj, p_traj,
                    y, y[:, :, Dh:],
                    x_c.stride(0), x_c.stride(1), x_c.stride(2),
                    q_traj.stride(0), q_traj.stride(1), q_traj.stride(2),
                    L, Dh,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_DH=block_dh,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(q_traj, p_traj, om_c, ga_c, dt_c, ka_c)
                ctx.x_dtype = x_c.dtype
                ctx.used_triton = True
                return y

            y_np, cache = symplectic_damped_harmonic_forward_numpy(
                _numpy_input(x),
                _numpy_input(omega_raw),
                _numpy_input(gamma_raw),
                _numpy_input(dt_raw),
                _numpy_input(kappa_raw),
                eps_zpe=ctx.eps_zpe,
            )
            ctx.cache = cache
            ctx.used_triton = False
            ctx.device = x.device
            ctx.dtype = x.dtype
            ctx.param_dtypes = (omega_raw.dtype, gamma_raw.dtype, dt_raw.dtype, kappa_raw.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                q_traj, p_traj, om_c, ga_c, dt_c, ka_c = ctx.saved_tensors
                B, L, Dh = q_traj.shape
                D = 2 * Dh
                dy_c = dy.to(ctx.x_dtype).contiguous()
                is_fp64, acc_dtype, tl_acc = _pwd_acc_cfg(ctx.x_dtype)

                dx = torch.empty((B, L, D), device=dy_c.device, dtype=ctx.x_dtype)
                d_om_p = torch.empty((B, Dh), device=dy_c.device, dtype=acc_dtype)
                d_ga_p = torch.empty((B, Dh), device=dy_c.device, dtype=acc_dtype)
                d_dt_p = torch.empty((B, Dh), device=dy_c.device, dtype=acc_dtype)
                d_ka_p = torch.empty((B, Dh), device=dy_c.device, dtype=acc_dtype)
                block_dh = min(128, max(16, triton.next_power_of_2(Dh)))
                grid = (B, triton.cdiv(Dh, block_dh))
                persistent_symplectic_harmonic_adjoint_bwd_kernel[grid](
                    q_traj, p_traj,
                    dy_c, dy_c[:, :, Dh:],
                    om_c, ga_c, dt_c, ka_c,
                    dx, dx[:, :, Dh:],
                    d_om_p, d_ga_p, d_dt_p, d_ka_p,
                    dy_c.stride(0), dy_c.stride(1), dy_c.stride(2),
                    q_traj.stride(0), q_traj.stride(1), q_traj.stride(2),
                    L, Dh,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_DH=block_dh,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    dx.to(dy.dtype),
                    d_om_p.sum(dim=0).to(om_c.dtype),
                    d_ga_p.sum(dim=0).to(ga_c.dtype),
                    d_dt_p.sum(dim=0).to(dt_c.dtype),
                    d_ka_p.sum(dim=0).to(ka_c.dtype),
                    None,
                )

            dx_np, d_om, d_ga, d_dt, d_ka = symplectic_damped_harmonic_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            om_dt, ga_dt, dt_dt, ka_dt = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_om).to(device=dev, dtype=om_dt),
                torch.from_numpy(d_ga).to(device=dev, dtype=ga_dt),
                torch.from_numpy(d_dt).to(device=dev, dtype=dt_dt),
                torch.from_numpy(d_ka).to(device=dev, dtype=ka_dt),
                None,
            )


    class ReactionDiffusion2DAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            du_raw: torch.Tensor,
            dv_raw: torch.Tensor,
            dt_raw: torch.Tensor,
            eps_raw: torch.Tensor,
            b_raw: torch.Tensor,
            kappa_raw: torch.Tensor,
            eps_zpe: float = EPS_ZPE,
            grid_shape: Optional[Tuple[int, int]] = None,
        ) -> torch.Tensor:
            B, L, D = x.shape
            if D % 2 != 0:
                raise ValueError(f"Channel dimension D={D} must be even for (Activator U, Inhibitor V) splitting.")
            Dr = D // 2
            Hs, Ws = _resolve_2d_grid_shape(L, grid_shape)
            ctx.eps_zpe = float(eps_zpe)
            ctx.Hs = Hs
            ctx.Ws = Ws

            if x.is_cuda and HAS_TRITON and B > 0 and L > 0:
                x_c = x.contiguous()
                x4 = x_c.view(B, Hs, Ws, D)
                y = torch.empty_like(x_c)
                y4 = y.view(B, Hs, Ws, D)
                du_c = du_raw.contiguous()
                dv_c = dv_raw.contiguous()
                dt_c = dt_raw.contiguous()
                ep_c = eps_raw.contiguous()
                b_c = b_raw.contiguous()
                ka_c = kappa_raw.contiguous()
                is_fp64, _, tl_acc = _pwd_acc_cfg(x_c.dtype)

                n_pix = B * Hs * Ws
                num_ctas = min(128, n_pix)
                block_dr = min(128, max(16, triton.next_power_of_2(Dr)))
                grid = (num_ctas, triton.cdiv(Dr, block_dr))
                reaction_diffusion_2d_stencil_fwd_kernel[grid](
                    x4, x4[:, :, :, Dr:],
                    du_c, dv_c, dt_c, ep_c, b_c, ka_c,
                    y4, y4[:, :, :, Dr:],
                    x4.stride(0), x4.stride(1), x4.stride(2), x4.stride(3),
                    n_pix, Hs, Ws, Dr, num_ctas,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_DR=block_dr,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(x_c, du_c, dv_c, dt_c, ep_c, b_c, ka_c)
                ctx.used_triton = True
                return y

            y_np, cache = reaction_diffusion_2d_forward_numpy(
                _numpy_input(x),
                _numpy_input(du_raw),
                _numpy_input(dv_raw),
                _numpy_input(dt_raw),
                _numpy_input(eps_raw),
                _numpy_input(b_raw),
                _numpy_input(kappa_raw),
                grid_shape=(Hs, Ws),
                eps_zpe=ctx.eps_zpe,
            )
            ctx.cache = cache
            ctx.used_triton = False
            ctx.device = x.device
            ctx.dtype = x.dtype
            ctx.param_dtypes = (du_raw.dtype, dv_raw.dtype, dt_raw.dtype, eps_raw.dtype, b_raw.dtype, kappa_raw.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_c, du_c, dv_c, dt_c, ep_c, b_c, ka_c = ctx.saved_tensors
                B, L, D = x_c.shape
                Dr = D // 2
                Hs, Ws = ctx.Hs, ctx.Ws
                x4 = x_c.view(B, Hs, Ws, D)
                dy_c = dy.to(x_c.dtype).contiguous()
                dy4 = dy_c.view(B, Hs, Ws, D)
                dx = torch.empty_like(x_c)
                dx4 = dx.view(B, Hs, Ws, D)
                is_fp64, acc_dtype, tl_acc = _pwd_acc_cfg(x_c.dtype)

                n_pix = B * Hs * Ws
                num_ctas = min(64, n_pix)
                block_dr = min(128, max(16, triton.next_power_of_2(Dr)))
                d_du_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_dv_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_dt_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_ep_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_b_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_ka_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)

                grid = (num_ctas, triton.cdiv(Dr, block_dr))
                reaction_diffusion_2d_adjoint_bwd_kernel[grid](
                    x4, x4[:, :, :, Dr:],
                    dy4, dy4[:, :, :, Dr:],
                    du_c, dv_c, dt_c, ep_c, b_c, ka_c,
                    dx4, dx4[:, :, :, Dr:],
                    d_du_p, d_dv_p, d_dt_p, d_ep_p, d_b_p, d_ka_p,
                    x4.stride(0), x4.stride(1), x4.stride(2), x4.stride(3),
                    n_pix, Hs, Ws, Dr, num_ctas,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_DR=block_dr,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    dx.to(dy.dtype),
                    d_du_p.sum(dim=0).to(du_c.dtype),
                    d_dv_p.sum(dim=0).to(dv_c.dtype),
                    d_dt_p.sum(dim=0).to(dt_c.dtype),
                    d_ep_p.sum(dim=0).to(ep_c.dtype),
                    d_b_p.sum(dim=0).to(b_c.dtype),
                    d_ka_p.sum(dim=0).to(ka_c.dtype),
                    None,
                    None,
                )

            dx_np, d_du, d_dv, d_dt, d_ep, d_b, d_ka = reaction_diffusion_2d_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            p_dts = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_du).to(device=dev, dtype=p_dts[0]),
                torch.from_numpy(d_dv).to(device=dev, dtype=p_dts[1]),
                torch.from_numpy(d_dt).to(device=dev, dtype=p_dts[2]),
                torch.from_numpy(d_ep).to(device=dev, dtype=p_dts[3]),
                torch.from_numpy(d_b).to(device=dev, dtype=p_dts[4]),
                torch.from_numpy(d_ka).to(device=dev, dtype=p_dts[5]),
                None,
                None,
            )


    class DBIGaugeMembraneAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            tau_raw: torch.Tensor,
            beta_raw: torch.Tensor,
            chi_raw: torch.Tensor,
            mu_mem: torch.Tensor,
            a_gauge: torch.Tensor,
            eps_zpe: float = EPS_ZPE,
        ) -> torch.Tensor:
            _validate_dbi(x, eps_zpe, tau_raw=tau_raw, beta_raw=beta_raw, chi_raw=chi_raw,
                          mu_mem=mu_mem, a_gauge=a_gauge)
            D = x.shape[-1]
            Dg = D // 2
            n_tokens = x.numel() // D if D > 0 else 0
            ctx.eps_zpe = float(eps_zpe)

            if x.is_cuda and HAS_TRITON and n_tokens > 0:
                x_c = x.contiguous()
                x2d = x_c.view(n_tokens, D)
                y = torch.empty_like(x_c)
                y2d = y.view(n_tokens, D)
                tau_c = tau_raw.contiguous()
                bet_c = beta_raw.contiguous()
                chi_c = chi_raw.contiguous()
                mu_c = mu_mem.contiguous()
                ag_c = a_gauge.contiguous()
                is_fp64, _, tl_acc = _pwd_acc_cfg(x_c.dtype)

                block_dg = min(128, max(16, triton.next_power_of_2(Dg)))
                block_m = 16 if is_fp64 else 32
                grid = (triton.cdiv(n_tokens, block_m), triton.cdiv(Dg, block_dg))
                dbi_gauge_membrane_damping_fwd_kernel[grid](
                    x2d, x2d[:, Dg:],
                    tau_c, bet_c, chi_c, mu_c, ag_c,
                    y2d, y2d[:, Dg:],
                    n_tokens, Dg, D, 1,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_M=block_m,
                    BLOCK_DG=block_dg,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(x_c, tau_c, bet_c, chi_c, mu_c, ag_c)
                ctx.used_triton = True
                return y

            y_np, cache = dbi_gauge_membrane_forward_numpy(
                _numpy_input(x),
                _numpy_input(tau_raw),
                _numpy_input(beta_raw),
                _numpy_input(chi_raw),
                _numpy_input(mu_mem),
                _numpy_input(a_gauge),
                eps_zpe=ctx.eps_zpe,
            )
            ctx.cache = cache
            ctx.used_triton = False
            ctx.device = x.device
            ctx.dtype = x.dtype
            ctx.param_dtypes = (tau_raw.dtype, beta_raw.dtype, chi_raw.dtype, mu_mem.dtype, a_gauge.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_c, tau_c, bet_c, chi_c, mu_c, ag_c = ctx.saved_tensors
                D = x_c.shape[-1]
                Dg = D // 2
                n_tokens = x_c.numel() // D
                x2d = x_c.view(n_tokens, D)
                dy_c = dy.to(x_c.dtype).contiguous()
                dy2d = dy_c.view(n_tokens, D)
                dx = torch.empty_like(x_c)
                dx2d = dx.view(n_tokens, D)
                is_fp64, acc_dtype, tl_acc = _pwd_acc_cfg(x_c.dtype)

                block_dg = min(128, max(16, triton.next_power_of_2(Dg)))
                block_m = 16 if is_fp64 else 32
                n_tiles = triton.cdiv(n_tokens, block_m)
                num_ctas = min(64, n_tiles)

                d_tau_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_bet_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_chi_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_mu_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_ag_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)

                grid = (num_ctas, triton.cdiv(Dg, block_dg))
                dbi_gauge_membrane_damping_bwd_kernel[grid](
                    x2d, x2d[:, Dg:],
                    dy2d, dy2d[:, Dg:],
                    tau_c, bet_c, chi_c, mu_c, ag_c,
                    dx2d, dx2d[:, Dg:],
                    d_tau_p, d_bet_p, d_chi_p, d_mu_p, d_ag_p,
                    n_tokens, Dg, num_ctas, D, 1,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_M=block_m,
                    BLOCK_DG=block_dg,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    dx.to(dy.dtype),
                    d_tau_p.sum(dim=0).to(tau_c.dtype),
                    d_bet_p.sum(dim=0).to(bet_c.dtype),
                    d_chi_p.sum(dim=0).to(chi_c.dtype),
                    d_mu_p.sum(dim=0).to(mu_c.dtype),
                    d_ag_p.sum(dim=0).to(ag_c.dtype),
                    None,
                )

            dx_np, d_tau, d_bet, d_chi, d_mu, d_ag = dbi_gauge_membrane_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            p_dts = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_tau).to(device=dev, dtype=p_dts[0]),
                torch.from_numpy(d_bet).to(device=dev, dtype=p_dts[1]),
                torch.from_numpy(d_chi).to(device=dev, dtype=p_dts[2]),
                torch.from_numpy(d_mu).to(device=dev, dtype=p_dts[3]),
                torch.from_numpy(d_ag).to(device=dev, dtype=p_dts[4]),
                None,
            )


    class SchwingerZPEWavePacketModule(nn.Module):
        """GPU/Triton-native trainable PyTorch nn.Module for Stage 0 Schwinger ZPE Wave-Packet."""

        def __init__(self, d_model: int, eps_zpe: float = EPS_ZPE, seed: int = 101):
            super().__init__()
            self.d_model = d_model
            self.eps_zpe = float(eps_zpe)
            rng = np.random.default_rng(seed)
            self.omega_raw = nn.Parameter(torch.from_numpy(rng.normal(0.25, 0.3, size=(d_model,)).astype(np.float32)))
            self.m_gap_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.1, 0.3, size=(d_model,)).astype(np.float32)))
            self.alpha_disp_raw = nn.Parameter(torch.from_numpy(rng.normal(0.2, 0.3, size=(d_model,)).astype(np.float32)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return SchwingerZPEWaveAutogradFn.apply(
                x, self.omega_raw, self.m_gap_raw, self.alpha_disp_raw, self.eps_zpe
            )


    class SymplecticDampedHarmonicModule(nn.Module):
        """GPU/Triton-native trainable PyTorch nn.Module for Stage I Symplectic Damped Harmonic Oscillator."""

        def __init__(self, d_model: int, eps_zpe: float = EPS_ZPE, seed: int = 202):
            super().__init__()
            if d_model % 2 != 0:
                raise ValueError("d_model must be even.")
            self.d_model = d_model
            self.dh = d_model // 2
            self.eps_zpe = float(eps_zpe)
            rng = np.random.default_rng(seed)
            self.omega_raw = nn.Parameter(torch.from_numpy(rng.normal(0.35, 0.25, size=(self.dh,)).astype(np.float32)))
            self.gamma_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.3, 0.25, size=(self.dh,)).astype(np.float32)))
            self.dt_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.4, 0.25, size=(self.dh,)).astype(np.float32)))
            self.kappa_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.1, 0.25, size=(self.dh,)).astype(np.float32)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return SymplecticDampedHarmonicAutogradFn.apply(
                x, self.omega_raw, self.gamma_raw, self.dt_raw, self.kappa_raw, self.eps_zpe
            )


    class ReactionDiffusionField2DModule(nn.Module):
        """GPU/Triton-native trainable PyTorch nn.Module for Stage II 2D Turing Reaction-Diffusion Field."""

        def __init__(self, d_model: int, eps_zpe: float = EPS_ZPE, seed: int = 303):
            super().__init__()
            if d_model % 2 != 0:
                raise ValueError("d_model must be even.")
            self.d_model = d_model
            self.dr = d_model // 2
            self.eps_zpe = float(eps_zpe)
            rng = np.random.default_rng(seed)
            self.du_raw = nn.Parameter(torch.from_numpy(rng.normal(0.2, 0.25, size=(self.dr,)).astype(np.float32)))
            self.dv_raw = nn.Parameter(torch.from_numpy(rng.normal(0.5, 0.25, size=(self.dr,)).astype(np.float32)))
            self.dt_raw = nn.Parameter(torch.from_numpy(rng.normal(0.45, 0.2, size=(self.dr,)).astype(np.float32)))
            self.eps_raw = nn.Parameter(torch.from_numpy(rng.normal(0.55, 0.2, size=(self.dr,)).astype(np.float32)))
            self.b_raw = nn.Parameter(torch.from_numpy(rng.normal(0.4, 0.2, size=(self.dr,)).astype(np.float32)))
            self.kappa_raw = nn.Parameter(torch.from_numpy(rng.normal(0.1, 0.25, size=(self.dr,)).astype(np.float32)))

        def forward(
            self, x: torch.Tensor, grid_shape: Optional[Tuple[int, int]] = None
        ) -> torch.Tensor:
            return ReactionDiffusion2DAutogradFn.apply(
                x, self.du_raw, self.dv_raw, self.dt_raw, self.eps_raw, self.b_raw, self.kappa_raw, self.eps_zpe, grid_shape
            )


    class DBIGaugeMembraneDampingModule(nn.Module):
        """GPU/Triton-native trainable PyTorch nn.Module for Stage VI DBI Membrane & Gauge Flux."""

        def __init__(self, d_model: int, eps_zpe: float = EPS_ZPE, seed: int = 404):
            super().__init__()
            if d_model % 2 != 0:
                raise ValueError("d_model must be even.")
            self.d_model = d_model
            self.dg = d_model // 2
            self.eps_zpe = float(eps_zpe)
            rng = np.random.default_rng(seed)
            self.tau_raw = nn.Parameter(torch.from_numpy(rng.normal(0.35, 0.25, size=(self.dg,)).astype(np.float32)))
            self.beta_raw = nn.Parameter(torch.from_numpy(rng.normal(0.25, 0.25, size=(self.dg,)).astype(np.float32)))
            self.chi_raw = nn.Parameter(torch.from_numpy(rng.normal(0.1, 0.25, size=(self.dg,)).astype(np.float32)))
            self.mu_mem = nn.Parameter(torch.from_numpy(rng.normal(0.2, 0.25, size=(self.dg,)).astype(np.float32)))
            self.a_gauge = nn.Parameter(torch.from_numpy(rng.normal(-0.25, 0.25, size=(self.dg,)).astype(np.float32)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return DBIGaugeMembraneAutogradFn.apply(
                x, self.tau_raw, self.beta_raw, self.chi_raw, self.mu_mem, self.a_gauge, self.eps_zpe
            )


    class UnifiedPhysicalWaveDynamicsModule(nn.Module):
        """GPU/Triton-native Multi-Stage Unified Physical Field & Wave Dynamics nn.Module."""

        def __init__(self, config: "PhysicalWaveDynamicsConfig"):
            super().__init__()
            self.config = config
            D = config.d_model
            self.op_zpe = SchwingerZPEWavePacketModule(D, eps_zpe=config.eps_zpe, seed=101)
            self.op_ham = SymplecticDampedHarmonicModule(D, eps_zpe=config.eps_zpe, seed=202)
            self.op_rd = ReactionDiffusionField2DModule(D, eps_zpe=config.eps_zpe, seed=303)
            self.op_dbi = DBIGaugeMembraneDampingModule(D, eps_zpe=config.eps_zpe, seed=404)

            self.zpe_tunnel_gate = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
            self.hamiltonian_symplectic_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
            self.reaction_diffusion_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            self.dbi_membrane_gate = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
            kappa = torch.tensor(-0.2, dtype=torch.float32)
            if config.enable_shutdown_gate:
                self.kappa_shut_raw = nn.Parameter(kappa)
            else:
                self.register_buffer("kappa_shut_raw", kappa)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            y_total = x
            stages: Dict[str, torch.Tensor] = {}
            if self.config.enable_schwinger_zpe:
                out_zpe = self.op_zpe(x)
                y_total = y_total + torch.sigmoid(self.zpe_tunnel_gate).to(x.dtype) * out_zpe
                stages["zpe"] = out_zpe
            if self.config.enable_symplectic_harmonic:
                out_ham = self.op_ham(x)
                y_total = y_total + torch.sigmoid(self.hamiltonian_symplectic_gate).to(x.dtype) * out_ham
                stages["ham"] = out_ham
            if self.config.enable_reaction_diffusion:
                out_rd = self.op_rd(x)
                y_total = y_total + torch.sigmoid(self.reaction_diffusion_gate).to(x.dtype) * out_rd
                stages["rd"] = out_rd
            if self.config.enable_dbi_membrane:
                out_dbi = self.op_dbi(x)
                y_total = y_total + torch.sigmoid(self.dbi_membrane_gate).to(x.dtype) * out_dbi
                stages["dbi"] = out_dbi

            acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            kappa_d = torch.nn.functional.softplus(self.kappa_shut_raw.to(acc_dt)) + self.config.eps_zpe
            e_ex = (x.to(acc_dt) ** 2).sum(dim=tuple(range(x.ndim)), keepdim=True) / max(x.numel(), 1)
            stages["g_shut_tensor"] = torch.sigmoid(-kappa_d * e_ex).to(x.dtype)
            if self.config.enable_shutdown_gate:
                y_total = x + stages["g_shut_tensor"] * (y_total - x)
            return y_total, stages
else:
    class SchwingerZPEWaveAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SchwingerZPEWaveAutogradFn.")

    class SymplecticDampedHarmonicAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SymplecticDampedHarmonicAutogradFn.")

    class ReactionDiffusion2DAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate ReactionDiffusion2DAutogradFn.")

    class DBIGaugeMembraneAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate DBIGaugeMembraneAutogradFn.")

    class SchwingerZPEWavePacketModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SchwingerZPEWavePacketModule.")

    class SymplecticDampedHarmonicModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SymplecticDampedHarmonicModule.")

    class ReactionDiffusionField2DModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate ReactionDiffusionField2DModule.")

    class DBIGaugeMembraneDampingModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate DBIGaugeMembraneDampingModule.")

    class UnifiedPhysicalWaveDynamicsModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate UnifiedPhysicalWaveDynamicsModule.")


# ==============================================================================
# 7. Modular Operator Classes & Unified Multi-Stage Layer
# ==============================================================================
@dataclass
class PhysicalWaveDynamicsConfig:
    """Configuration for Unified Physical Field & Wave Dynamics Backbone Layer."""
    d_model: int = 16
    eps_zpe: float = 1e-4
    enable_schwinger_zpe: bool = True
    enable_symplectic_harmonic: bool = True
    enable_reaction_diffusion: bool = True
    enable_dbi_membrane: bool = True
    enable_shutdown_gate: bool = False


class _NumpyContexts:
    """普通前向按后进先出配对，显式上下文由调用方持有，可跨调用重用。"""

    def __init__(self):
        self._contexts = deque(maxlen=8)
        self._last_cache = None

    def _remember(self, ctx):
        self._contexts.append(ctx)
        self._last_cache = ctx  # 兼容检查点轨迹诊断

    def _context(self, dy, ctx):
        if ctx is None and not self._contexts:
            raise RuntimeError("Must call forward() before backward(), or pass ctx from forward_with_context().")
        cache = self._contexts[-1] if ctx is None else ctx
        if np.shape(dy) != cache["output_shape"]:
            raise ValueError(f"dy shape {np.shape(dy)} does not match output shape {cache['output_shape']}")
        if ctx is None:
            self._contexts.pop()
        return cache


def _snapshot_numpy_cache(cache: Dict[str, Any]) -> Dict[str, Any]:
    """Snapshot NumPy arrays in a forward cache so caller buffer reuse cannot alter backward()."""
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in cache.items()}


class SchwingerZPEWavePacketOp(_NumpyContexts):
    """Stage 0 Operator: Vacuum Zero-Point Energy & Schwinger Quantum Tunneling Wave-Packet."""

    def __init__(self, d_model: int, seed: int = 101, eps_zpe: float = EPS_ZPE):
        self.eps_zpe = eps_zpe
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        self.omega_raw = rng.normal(0.25, 0.3, size=(d_model,)).astype(np.float64)
        self.m_gap_raw = rng.normal(-0.1, 0.3, size=(d_model,)).astype(np.float64)
        self.alpha_disp_raw = rng.normal(0.2, 0.3, size=(d_model,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "omega_raw": self.omega_raw,
            "m_gap_raw": self.m_gap_raw,
            "alpha_disp_raw": self.alpha_disp_raw,
        }

    def to_torch(
        self,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
    ) -> "SchwingerZPEWavePacketModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = SchwingerZPEWavePacketModule(self.d_model, eps_zpe=self.eps_zpe).to(dtype=dt)
        with torch.no_grad():
            mod.omega_raw.copy_(torch.from_numpy(self.omega_raw).to(dtype=dt))
            mod.m_gap_raw.copy_(torch.from_numpy(self.m_gap_raw).to(dtype=dt))
            mod.alpha_disp_raw.copy_(torch.from_numpy(self.alpha_disp_raw).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = schwinger_zpe_wave_forward_numpy(
            x, self.omega_raw, self.m_gap_raw, self.alpha_disp_raw, eps_zpe=self.eps_zpe
        )
        ctx = _snapshot_numpy_cache(cache)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            om = torch.as_tensor(self.omega_raw, device=x.device, dtype=x.dtype)
            mg = torch.as_tensor(self.m_gap_raw, device=x.device, dtype=x.dtype)
            al = torch.as_tensor(self.alpha_disp_raw, device=x.device, dtype=x.dtype)
            return SchwingerZPEWaveAutogradFn.apply(x, om, mg, al, self.eps_zpe)
        y, ctx = self.forward_with_context(x)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_om, d_mg, d_al = schwinger_zpe_wave_backward_numpy(dy, cache)
        return dx, {
            "omega_raw": d_om,
            "m_gap_raw": d_mg,
            "alpha_disp_raw": d_al,
        }


class SymplecticDampedHarmonicHamiltonianOp(_NumpyContexts):
    """Stage I Operator: Symplectic Damped Harmonic Oscillator with Discrete Adjoint Backward."""

    def __init__(self, d_model: int, seed: int = 202, eps_zpe: float = EPS_ZPE):
        self.eps_zpe = eps_zpe
        if d_model % 2 != 0:
            raise ValueError("d_model must be even.")
        self.d_model = d_model
        self.dh = d_model // 2
        rng = np.random.default_rng(seed)
        self.omega_raw = rng.normal(0.35, 0.25, size=(self.dh,)).astype(np.float64)
        self.gamma_raw = rng.normal(-0.3, 0.25, size=(self.dh,)).astype(np.float64)
        self.dt_raw = rng.normal(-0.4, 0.25, size=(self.dh,)).astype(np.float64)
        self.kappa_raw = rng.normal(-0.1, 0.25, size=(self.dh,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "omega_raw": self.omega_raw,
            "gamma_raw": self.gamma_raw,
            "dt_raw": self.dt_raw,
            "kappa_raw": self.kappa_raw,
        }

    def to_torch(
        self,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
    ) -> "SymplecticDampedHarmonicModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = SymplecticDampedHarmonicModule(self.d_model, eps_zpe=self.eps_zpe).to(dtype=dt)
        with torch.no_grad():
            mod.omega_raw.copy_(torch.from_numpy(self.omega_raw).to(dtype=dt))
            mod.gamma_raw.copy_(torch.from_numpy(self.gamma_raw).to(dtype=dt))
            mod.dt_raw.copy_(torch.from_numpy(self.dt_raw).to(dtype=dt))
            mod.kappa_raw.copy_(torch.from_numpy(self.kappa_raw).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = symplectic_damped_harmonic_forward_numpy(
            x, self.omega_raw, self.gamma_raw, self.dt_raw, self.kappa_raw, eps_zpe=self.eps_zpe
        )
        ctx = _snapshot_numpy_cache(cache)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            om = torch.as_tensor(self.omega_raw, device=x.device, dtype=x.dtype)
            ga = torch.as_tensor(self.gamma_raw, device=x.device, dtype=x.dtype)
            dt = torch.as_tensor(self.dt_raw, device=x.device, dtype=x.dtype)
            ka = torch.as_tensor(self.kappa_raw, device=x.device, dtype=x.dtype)
            return SymplecticDampedHarmonicAutogradFn.apply(x, om, ga, dt, ka, self.eps_zpe)
        y, ctx = self.forward_with_context(x)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_om, d_gam, d_dt, d_kap = symplectic_damped_harmonic_backward_numpy(dy, cache)
        return dx, {
            "omega_raw": d_om,
            "gamma_raw": d_gam,
            "dt_raw": d_dt,
            "kappa_raw": d_kap,
        }


class ReactionDiffusionField2DOp(_NumpyContexts):
    """Stage II Operator: 2D Turing Reaction-Diffusion PDE Field Operator."""

    def __init__(self, d_model: int, seed: int = 303, eps_zpe: float = EPS_ZPE):
        self.eps_zpe = eps_zpe
        if d_model % 2 != 0:
            raise ValueError("d_model must be even.")
        self.d_model = d_model
        self.dr = d_model // 2
        rng = np.random.default_rng(seed)
        self.du_raw = rng.normal(0.2, 0.25, size=(self.dr,)).astype(np.float64)
        self.dv_raw = rng.normal(0.5, 0.25, size=(self.dr,)).astype(np.float64)
        self.dt_raw = rng.normal(0.45, 0.2, size=(self.dr,)).astype(np.float64)
        self.eps_raw = rng.normal(0.55, 0.2, size=(self.dr,)).astype(np.float64)
        self.b_raw = rng.normal(0.4, 0.2, size=(self.dr,)).astype(np.float64)
        self.kappa_raw = rng.normal(0.1, 0.25, size=(self.dr,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "du_raw": self.du_raw,
            "dv_raw": self.dv_raw,
            "dt_raw": self.dt_raw,
            "eps_raw": self.eps_raw,
            "b_raw": self.b_raw,
            "kappa_raw": self.kappa_raw,
        }

    def to_torch(
        self,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
    ) -> "ReactionDiffusionField2DModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = ReactionDiffusionField2DModule(self.d_model, eps_zpe=self.eps_zpe).to(dtype=dt)
        with torch.no_grad():
            mod.du_raw.copy_(torch.from_numpy(self.du_raw).to(dtype=dt))
            mod.dv_raw.copy_(torch.from_numpy(self.dv_raw).to(dtype=dt))
            mod.dt_raw.copy_(torch.from_numpy(self.dt_raw).to(dtype=dt))
            mod.eps_raw.copy_(torch.from_numpy(self.eps_raw).to(dtype=dt))
            mod.b_raw.copy_(torch.from_numpy(self.b_raw).to(dtype=dt))
            mod.kappa_raw.copy_(torch.from_numpy(self.kappa_raw).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = reaction_diffusion_2d_forward_numpy(
            x,
            self.du_raw,
            self.dv_raw,
            self.dt_raw,
            self.eps_raw,
            self.b_raw,
            self.kappa_raw,
            eps_zpe=self.eps_zpe,
        )
        ctx = _snapshot_numpy_cache(cache)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            du = torch.as_tensor(self.du_raw, device=x.device, dtype=x.dtype)
            dv = torch.as_tensor(self.dv_raw, device=x.device, dtype=x.dtype)
            dt = torch.as_tensor(self.dt_raw, device=x.device, dtype=x.dtype)
            ep = torch.as_tensor(self.eps_raw, device=x.device, dtype=x.dtype)
            b = torch.as_tensor(self.b_raw, device=x.device, dtype=x.dtype)
            ka = torch.as_tensor(self.kappa_raw, device=x.device, dtype=x.dtype)
            return ReactionDiffusion2DAutogradFn.apply(x, du, dv, dt, ep, b, ka, self.eps_zpe)
        y, ctx = self.forward_with_context(x)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_du, d_dv, d_dt, d_eps, d_b, d_kap = reaction_diffusion_2d_backward_numpy(dy, cache)
        return dx, {
            "du_raw": d_du,
            "dv_raw": d_dv,
            "dt_raw": d_dt,
            "eps_raw": d_eps,
            "b_raw": d_b,
            "kappa_raw": d_kap,
        }


class DBIGaugeMembraneDampingOp(_NumpyContexts):
    """Stage VI Operator: Dirac-Born-Infeld Relativistic Membrane Tension & Gauge Flux Operator."""

    def __init__(self, d_model: int, seed: int = 404, eps_zpe: float = EPS_ZPE):
        self.eps_zpe = eps_zpe
        if d_model % 2 != 0:
            raise ValueError("d_model must be even.")
        self.d_model = d_model
        self.dg = d_model // 2
        rng = np.random.default_rng(seed)
        self.tau_raw = rng.normal(0.35, 0.25, size=(self.dg,)).astype(np.float64)
        self.beta_raw = rng.normal(0.25, 0.25, size=(self.dg,)).astype(np.float64)
        self.chi_raw = rng.normal(0.1, 0.25, size=(self.dg,)).astype(np.float64)
        self.mu_mem = rng.normal(0.2, 0.25, size=(self.dg,)).astype(np.float64)
        self.a_gauge = rng.normal(-0.25, 0.25, size=(self.dg,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "tau_raw": self.tau_raw,
            "beta_raw": self.beta_raw,
            "chi_raw": self.chi_raw,
            "mu_mem": self.mu_mem,
            "a_gauge": self.a_gauge,
        }

    def to_torch(
        self,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
    ) -> "DBIGaugeMembraneDampingModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = DBIGaugeMembraneDampingModule(self.d_model, eps_zpe=self.eps_zpe).to(dtype=dt)
        with torch.no_grad():
            mod.tau_raw.copy_(torch.from_numpy(self.tau_raw).to(dtype=dt))
            mod.beta_raw.copy_(torch.from_numpy(self.beta_raw).to(dtype=dt))
            mod.chi_raw.copy_(torch.from_numpy(self.chi_raw).to(dtype=dt))
            mod.mu_mem.copy_(torch.from_numpy(self.mu_mem).to(dtype=dt))
            mod.a_gauge.copy_(torch.from_numpy(self.a_gauge).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = dbi_gauge_membrane_forward_numpy(
            x, self.tau_raw, self.beta_raw, self.chi_raw, self.mu_mem, self.a_gauge, eps_zpe=self.eps_zpe
        )
        ctx = _snapshot_numpy_cache(cache)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            tau = torch.as_tensor(self.tau_raw, device=x.device, dtype=x.dtype)
            bet = torch.as_tensor(self.beta_raw, device=x.device, dtype=x.dtype)
            chi = torch.as_tensor(self.chi_raw, device=x.device, dtype=x.dtype)
            mu = torch.as_tensor(self.mu_mem, device=x.device, dtype=x.dtype)
            ag = torch.as_tensor(self.a_gauge, device=x.device, dtype=x.dtype)
            return DBIGaugeMembraneAutogradFn.apply(x, tau, bet, chi, mu, ag, self.eps_zpe)
        y, ctx = self.forward_with_context(x)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_tau, d_beta, d_chi, d_mu, d_ag = dbi_gauge_membrane_backward_numpy(dy, cache)
        return dx, {
            "tau_raw": d_tau,
            "beta_raw": d_beta,
            "chi_raw": d_chi,
            "mu_mem": d_mu,
            "a_gauge": d_ag,
        }


class UnifiedPhysicalWaveDynamicsLayer(_NumpyContexts):
    """
    Multi-Stage Unified Physical Field & Wave Dynamics Layer with Learnable Stage Gates:
      - Stage 0: SchwingerZPEWavePacketOp gated by sigmoid(zpe_tunnel_gate)
      - Stage I: SymplecticDampedHarmonicHamiltonianOp gated by sigmoid(hamiltonian_symplectic_gate)
      - Stage II: ReactionDiffusionField2DOp gated by sigmoid(reaction_diffusion_gate)
      - Stage VI: DBIGaugeMembraneDampingOp gated by sigmoid(dbi_membrane_gate)
    """

    def __init__(self, config: PhysicalWaveDynamicsConfig):
        self.config = config
        D = config.d_model
        self.op_zpe = SchwingerZPEWavePacketOp(D, seed=101, eps_zpe=config.eps_zpe)
        self.op_ham = SymplecticDampedHarmonicHamiltonianOp(D, seed=202, eps_zpe=config.eps_zpe)
        self.op_rd = ReactionDiffusionField2DOp(D, seed=303, eps_zpe=config.eps_zpe)
        self.op_dbi = DBIGaugeMembraneDampingOp(D, seed=404, eps_zpe=config.eps_zpe)

        self.zpe_tunnel_gate = np.array(0.45, dtype=np.float64)
        self.hamiltonian_symplectic_gate = np.array(0.35, dtype=np.float64)
        self.reaction_diffusion_gate = np.array(0.25, dtype=np.float64)
        self.dbi_membrane_gate = np.array(0.55, dtype=np.float64)
        self.kappa_shut_raw = np.array(-0.2, dtype=np.float64)

        self._stage_outputs: Dict[str, np.ndarray] = {}
        super().__init__()

    def to_torch(
        self,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
    ) -> "UnifiedPhysicalWaveDynamicsModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = UnifiedPhysicalWaveDynamicsModule(self.config).to(dtype=dt)
        with torch.no_grad():
            mod.op_zpe.load_state_dict(self.op_zpe.to_torch(dtype=dt).state_dict())
            mod.op_ham.load_state_dict(self.op_ham.to_torch(dtype=dt).state_dict())
            mod.op_rd.load_state_dict(self.op_rd.to_torch(dtype=dt).state_dict())
            mod.op_dbi.load_state_dict(self.op_dbi.to_torch(dtype=dt).state_dict())
            mod.zpe_tunnel_gate.copy_(torch.as_tensor(self.zpe_tunnel_gate, dtype=dt))
            mod.hamiltonian_symplectic_gate.copy_(torch.as_tensor(self.hamiltonian_symplectic_gate, dtype=dt))
            mod.reaction_diffusion_gate.copy_(torch.as_tensor(self.reaction_diffusion_gate, dtype=dt))
            mod.dbi_membrane_gate.copy_(torch.as_tensor(self.dbi_membrane_gate, dtype=dt))
            mod.kappa_shut_raw.copy_(torch.as_tensor(self.kappa_shut_raw, dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward(self, x: Any) -> Tuple[Any, Dict[str, Any]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            return self.to_torch(device=x.device, dtype=x.dtype)(x)
        y, diag, ctx = self.forward_with_context(x)
        self._remember(ctx)
        self._stage_outputs = {k: v.copy() for k, v in diag.items()}
        return y, diag

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs")
        x64 = np.asarray(x, dtype=np.float64)
        enable_zpe = bool(self.config.enable_schwinger_zpe)
        enable_ham = bool(self.config.enable_symplectic_harmonic)
        enable_rd = bool(self.config.enable_reaction_diffusion)
        enable_dbi = bool(self.config.enable_dbi_membrane)

        if enable_zpe:
            out_zpe, ctx_zpe = self.op_zpe.forward_with_context(x64)
        else:
            out_zpe, ctx_zpe = np.zeros_like(x64), None
        if enable_ham:
            out_ham, ctx_ham = self.op_ham.forward_with_context(x64)
        else:
            out_ham, ctx_ham = np.zeros_like(x64), None
        if enable_rd:
            out_rd, ctx_rd = self.op_rd.forward_with_context(x64)
        else:
            out_rd, ctx_rd = np.zeros_like(x64), None
        if enable_dbi:
            out_dbi, ctx_dbi = self.op_dbi.forward_with_context(x64)
        else:
            out_dbi, ctx_dbi = np.zeros_like(x64), None

        zpe_gate_raw = self.zpe_tunnel_gate.copy()
        ham_gate_raw = self.hamiltonian_symplectic_gate.copy()
        rd_gate_raw = self.reaction_diffusion_gate.copy()
        dbi_gate_raw = self.dbi_membrane_gate.copy()

        g_zpe = sigmoid_np(zpe_gate_raw) if enable_zpe else 0.0
        g_ham = sigmoid_np(ham_gate_raw) if enable_ham else 0.0
        g_rd = sigmoid_np(rd_gate_raw) if enable_rd else 0.0
        g_dbi = sigmoid_np(dbi_gate_raw) if enable_dbi else 0.0

        kappa_d = softplus_pos_np(self.kappa_shut_raw, eps=self.config.eps_zpe)
        e_ex = np.sum(x64 * x64, keepdims=True) / max(x64.size, 1)
        g_shut_tensor = sigmoid_np(-kappa_d * e_ex)

        y_total = x64 + g_zpe * out_zpe + g_ham * out_ham + g_rd * out_rd + g_dbi * out_dbi
        ctx = {
            "output_shape": y_total.shape,
            "zpe": out_zpe.copy(),
            "ham": out_ham.copy(),
            "rd": out_rd.copy(),
            "dbi": out_dbi.copy(),
            "enable_zpe": enable_zpe,
            "enable_ham": enable_ham,
            "enable_rd": enable_rd,
            "enable_dbi": enable_dbi,
            "zpe_tunnel_gate": zpe_gate_raw,
            "hamiltonian_symplectic_gate": ham_gate_raw,
            "reaction_diffusion_gate": rd_gate_raw,
            "dbi_membrane_gate": dbi_gate_raw,
            "g_zpe": g_zpe,
            "g_ham": g_ham,
            "g_rd": g_rd,
            "g_dbi": g_dbi,
            "ctx_zpe": ctx_zpe,
            "ctx_ham": ctx_ham,
            "ctx_rd": ctx_rd,
            "ctx_dbi": ctx_dbi,
        }
        if self.config.enable_shutdown_gate:
            excitation = y_total - x64
            y_total = x64 + g_shut_tensor * excitation
            ctx["shutdown"] = (x64.copy(), excitation, g_shut_tensor, kappa_d,
                               e_ex, self.kappa_shut_raw.copy())
        public_outputs = {
            "zpe": out_zpe.copy(),
            "ham": out_ham.copy(),
            "rd": out_rd.copy(),
            "dbi": out_dbi.copy(),
            "g_shut_tensor": g_shut_tensor.copy(),
        }
        return y_total, public_outputs, ctx

    def backward(
        self, dy: np.ndarray, ctx: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        cache = self._context(dy, ctx)
        dy64 = np.asarray(dy, dtype=np.float64)
        dx_residual = dy64
        gate_grads = {}
        if "shutdown" in cache:
            x, excitation, gate, kappa, energy, raw = cache["shutdown"]
            d_logit = np.sum(dy64 * excitation) * gate * (1.0 - gate)
            gate_grads["kappa_shut_raw"] = (-d_logit * energy * d_softplus_np(raw)).reshape(())
            dx_residual = dy64 - d_logit * kappa * 2.0 * x / max(x.size, 1)
            dy64 = dy64 * gate
        enable_zpe = cache["enable_zpe"]
        enable_ham = cache["enable_ham"]
        enable_rd = cache["enable_rd"]
        enable_dbi = cache["enable_dbi"]
        g_zpe = cache["g_zpe"]
        g_ham = cache["g_ham"]
        g_rd = cache["g_rd"]
        g_dbi = cache["g_dbi"]

        def _zero_grads(operator: Any) -> Dict[str, np.ndarray]:
            return {name: np.zeros_like(value) for name, value in operator.parameters().items()}

        if enable_zpe:
            dx_zpe, grads_zpe = self.op_zpe.backward(dy64 * g_zpe, ctx=cache["ctx_zpe"])
        else:
            dx_zpe, grads_zpe = np.zeros_like(dy64), _zero_grads(self.op_zpe)
        if enable_ham:
            dx_ham, grads_ham = self.op_ham.backward(dy64 * g_ham, ctx=cache["ctx_ham"])
        else:
            dx_ham, grads_ham = np.zeros_like(dy64), _zero_grads(self.op_ham)
        if enable_rd:
            dx_rd, grads_rd = self.op_rd.backward(dy64 * g_rd, ctx=cache["ctx_rd"])
        else:
            dx_rd, grads_rd = np.zeros_like(dy64), _zero_grads(self.op_rd)
        if enable_dbi:
            dx_dbi, grads_dbi = self.op_dbi.backward(dy64 * g_dbi, ctx=cache["ctx_dbi"])
        else:
            dx_dbi, grads_dbi = np.zeros_like(dy64), _zero_grads(self.op_dbi)

        dx_total = dx_residual + dx_zpe + dx_ham + dx_rd + dx_dbi

        d_gate_zpe = (
            np.sum(dy64 * cache["zpe"]) * d_sigmoid_np(cache["zpe_tunnel_gate"])
            if enable_zpe
            else 0.0
        )
        d_gate_ham = (
            np.sum(dy64 * cache["ham"]) * d_sigmoid_np(cache["hamiltonian_symplectic_gate"])
            if enable_ham
            else 0.0
        )
        d_gate_rd = (
            np.sum(dy64 * cache["rd"]) * d_sigmoid_np(cache["reaction_diffusion_gate"])
            if enable_rd
            else 0.0
        )
        d_gate_dbi = (
            np.sum(dy64 * cache["dbi"]) * d_sigmoid_np(cache["dbi_membrane_gate"])
            if enable_dbi
            else 0.0
        )

        return dx_total, {
            **gate_grads,
            "zpe": grads_zpe,
            "ham": grads_ham,
            "rd": grads_rd,
            "dbi": grads_dbi,
            "zpe_tunnel_gate": d_gate_zpe,
            "hamiltonian_symplectic_gate": d_gate_ham,
            "reaction_diffusion_gate": d_gate_rd,
            "dbi_membrane_gate": d_gate_dbi,
        }


# ==============================================================================
# 8. Verification Suite: Triple Equivalence, Gradcheck & 5D Independence Audit
# ==============================================================================
