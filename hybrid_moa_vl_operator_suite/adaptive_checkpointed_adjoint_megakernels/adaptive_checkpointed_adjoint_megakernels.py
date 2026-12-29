#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adaptive Step-Size & O(sqrt(L)*D) Checkpointed Adjoint Physical Megakernels
(自适应步长控制与 O(sqrt(L)*D) 分段 SRAM 检查点重计算伴随状态法 Triton Megakernels)
================================================================================
Zero-Sibling-Dependency, Self-Contained Differentiable Physical Dynamics Library
Designed for Ultra-Long Sequences (L >= 16384) Implementing:
  1. CheckpointedAdaptiveStormerVerletOp
     - Embedded Local Phase-Space Error Controller: dt_adapt = dt_base / sqrt(1 + eta_err * E_loc)
     - O(sqrt(L) * D) Two-Level Segment Checkpointing: stores only N_seg = ceil(L / sqrt(L))
       boundary states in HBM during forward integration
     - On-Chip SRAM Segment Recomputation & 3-Stage Reverse Discrete Adjoint Backward Kernel
       (`checkpointed_adaptive_verlet_adjoint_bwd_kernel`), achieving < 1e-14 bit-level
       equivalence against uncheckpointed O(L * D) adjoint while saving >99.4% HBM state memory
  2. AdaptiveCrankNicolsonIMEX2DOp
     - Local Stiffness-Adaptive Padé(1,1) Crank-Nicolson 2D Reaction-Diffusion Megakernel
  3. AdaptiveEmbeddedRK21ZPEWaveOp
     - Embedded Bogacki-Shampine / RK2(1) Local Truncation Error delta = k2 - k1 Adaptive
       Step-Size Limiter with analytical derivative d(w * delta)/d(delta) = w^3
  4. AdaptiveDBIGaugeMembraneOp
     - Relativistic Dirac-Born-Infeld Membrane Tension & Gauge Lorentz Flux Operator
  5. Ultra-Long Sequence (L = 16384 & 65536) HBM Memory & Roofline Analyzer
"""

from __future__ import annotations

import ast
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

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
        static_range = range
        float32 = float
        float64 = float

    triton = _TritonDummy()  # type: ignore
    tl = _TritonLangDummy()  # type: ignore
    tld = None  # type: ignore


# ==============================================================================
# 0. Universal Positive & Bounded Reparameterization Primitives
# ==============================================================================
EPS_ZPE: float = 1e-4


__all__ = [
    "CheckpointedAdaptiveStormerVerletOp",
    "AdaptiveCrankNicolsonIMEX2DOp",
    "AdaptiveEmbeddedRK21ZPEWaveOp",
    "AdaptiveDBIGaugeMembraneOp",
    "CheckpointedAdaptiveStormerVerletAutogradFn",
    "AdaptiveCrankNicolsonIMEX2DAutogradFn",
    "AdaptiveEmbeddedRK21ZPEWaveAutogradFn",
    "AdaptiveDBIGaugeMembraneAutogradFn",
    "CheckpointedAdaptiveStormerVerletModule",
    "AdaptiveCrankNicolsonIMEX2DModule",
    "AdaptiveEmbeddedRK21ZPEWaveModule",
    "AdaptiveDBIGaugeMembraneModule",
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
    """Derivative of softplus(x) + eps w.r.t. x."""
    return sigmoid_np(x)


def d_sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid(x) w.r.t. x."""
    s = sigmoid_np(x)
    return s * (1.0 - s)


# ==============================================================================
# 1. @triton.jit Checkpointed & Adaptive Megakernels (All 8 Fwd/Bwd Kernels)
#    O(sqrt(L)*D) HBM checkpointing with strict O(L) compute, dynamic shapes
#    (do_not_specialize), multi-precision (fp64/fp32/bf16/fp16), zero atomics.
# ==============================================================================
@triton.jit
def _ac_exp(x, FP64: tl.constexpr):
    if FP64:
        return tld.exp(x)
    return tl.exp(x)


@triton.jit
def _ac_log(x, FP64: tl.constexpr):
    if FP64:
        return tld.log(x)
    return tl.log(x)


@triton.jit
def _ac_sigmoid(x, FP64: tl.constexpr):
    pos = x >= 0.0
    z_pos = _ac_exp(-tl.where(pos, x, 0.0), FP64)
    z_neg = _ac_exp(tl.where(pos, 0.0, x), FP64)
    return tl.where(pos, 1.0 / (1.0 + z_pos), z_neg / (1.0 + z_neg))


@triton.jit
def _ac_softplus_pos(x, eps, FP64: tl.constexpr):
    return _ac_log(1.0 + _ac_exp(-tl.abs(x), FP64), FP64) + tl.maximum(x, 0.0) + eps


@triton.jit(
    do_not_specialize=[
        "L", "SEG_LEN", "Dh",
        "stride_xb", "stride_xl", "stride_xd",
        "stride_cb", "stride_cs", "stride_cd",
    ]
)
def checkpointed_adaptive_verlet_fwd_kernel(
    U_ptr,
    V_ptr,
    Omega_raw_ptr,
    Gamma_raw_ptr,
    Dt_raw_ptr,
    Eta_err_raw_ptr,
    Lambda_raw_ptr,
    Kappa_raw_ptr,
    Q_ckpt_ptr,
    P_ckpt_ptr,
    YQ_ptr,
    YP_ptr,
    stride_xb,
    stride_xl,
    stride_xd,
    stride_cb,
    stride_cs,
    stride_cd,
    L,
    SEG_LEN,
    Dh,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_DH: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    O(sqrt(L) * D) Checkpointed Adaptive Störmer-Verlet Forward Megakernel.
    Streams through dynamic runtime L steps in SRAM registers, storing ONLY
    segment boundary checkpoints (q_ckpt[s], p_ckpt[s]) every SEG_LEN steps.
    Grid: (B, triton.cdiv(Dh, BLOCK_DH))
    """
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DH + tl.arange(0, BLOCK_DH)
    mask_d = offs_d < Dh

    omega_eff = _ac_softplus_pos(tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)
    gamma_eff = _ac_sigmoid(tl.load(Gamma_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)
    dt_base = _ac_sigmoid(tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)
    eta_eff = _ac_softplus_pos(tl.load(Eta_err_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)
    lam_eff = _ac_softplus_pos(tl.load(Lambda_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)
    kappa_eff = _ac_softplus_pos(tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)

    omega_sq = omega_eff * omega_eff
    damp_half = 1.0 - 0.5 * gamma_eff

    q_reg = tl.zeros([BLOCK_DH], dtype=ACC)
    p_reg = tl.zeros([BLOCK_DH], dtype=ACC)

    x_b_base = pid_b * stride_xb + offs_d * stride_xd
    c_b_base = pid_b * stride_cb + offs_d * stride_cd

    for t in range(0, L):
        if (t % SEG_LEN) == 0:
            seg_idx = t // SEG_LEN
            ckpt_off = c_b_base + seg_idx * stride_cs
            tl.store(Q_ckpt_ptr + ckpt_off, q_reg.to(Q_ckpt_ptr.dtype.element_ty), mask=mask_d)
            tl.store(P_ckpt_ptr + ckpt_off, p_reg.to(P_ckpt_ptr.dtype.element_ty), mask=mask_d)

        base_off = x_b_base + t * stride_xl
        u_t = tl.load(U_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
        v_t = tl.load(V_ptr + base_off, mask=mask_d, other=0.0).to(ACC)

        e_loc = u_t * u_t + v_t * v_t + omega_sq * (q_reg * q_reg) + p_reg * p_reg
        dt_t = dt_base / tl.sqrt(1.0 + eta_eff * e_loc)

        q_prev_sq = q_reg * q_reg
        s_prev = 1.0 / (1.0 + kappa_eff * q_prev_sq)
        f_prev = -omega_sq * q_reg - lam_eff * q_reg * q_prev_sq * (s_prev * s_prev) * (1.0 + 0.5 * kappa_eff * q_prev_sq)
        p_half = damp_half * p_reg + 0.5 * dt_t * f_prev + 0.5 * v_t

        q_next = q_reg + dt_t * p_half + u_t

        q_next_sq = q_next * q_next
        s_next = 1.0 / (1.0 + kappa_eff * q_next_sq)
        f_next = -omega_sq * q_next - lam_eff * q_next * q_next_sq * (s_next * s_next) * (1.0 + 0.5 * kappa_eff * q_next_sq)
        p_next = damp_half * p_half + 0.5 * dt_t * f_next + 0.5 * v_t

        e_ham = 0.5 * (p_next * p_next + omega_sq * q_next_sq) + 0.25 * lam_eff * (q_next_sq * q_next_sq) * s_next
        env = 1.0 / tl.sqrt(1.0 + kappa_eff * e_ham)

        tl.store(YQ_ptr + base_off, (env * p_next).to(YQ_ptr.dtype.element_ty), mask=mask_d)
        tl.store(YP_ptr + base_off, (-env * omega_eff * q_next).to(YP_ptr.dtype.element_ty), mask=mask_d)

        q_reg = q_next
        p_reg = p_next


@triton.jit(
    do_not_specialize=[
        "L", "SEG_LEN", "NUM_SEGS", "Dh",
        "stride_xb", "stride_xl", "stride_xd",
        "stride_cb", "stride_cs", "stride_cd",
        "stride_wb", "stride_ws", "stride_wd",
    ]
)
def checkpointed_adaptive_verlet_adjoint_bwd_kernel(
    U_ptr,
    V_ptr,
    Q_ckpt_ptr,
    P_ckpt_ptr,
    Q_work_ptr,
    P_work_ptr,
    DYQ_ptr,
    DYP_ptr,
    Omega_raw_ptr,
    Gamma_raw_ptr,
    Dt_raw_ptr,
    Eta_err_raw_ptr,
    Lambda_raw_ptr,
    Kappa_raw_ptr,
    DU_ptr,
    DV_ptr,
    DOmega_part_ptr,
    DGamma_part_ptr,
    DDt_part_ptr,
    DEta_part_ptr,
    DLambda_part_ptr,
    DKappa_part_ptr,
    stride_xb,
    stride_xl,
    stride_xd,
    stride_cb,
    stride_cs,
    stride_cd,
    stride_wb,
    stride_ws,
    stride_wd,
    L,
    SEG_LEN,
    NUM_SEGS,
    Dh,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_DH: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """
    True O(sqrt(L) * D) HBM + Strict O(L) Compute Segment-Recomputed Discrete Adjoint
    Backward Megakernel. Replays each segment once into a reused O(sqrt(L)*D) scratch
    buffer (Q_work, P_work) and sweeps backward with no atomic reductions.
    Grid: (B, triton.cdiv(Dh, BLOCK_DH))
    """
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DH + tl.arange(0, BLOCK_DH)
    mask_d = offs_d < Dh

    omega_raw = tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    gamma_raw = tl.load(Gamma_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dt_raw = tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    eta_raw = tl.load(Eta_err_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    lam_raw = tl.load(Lambda_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    kappa_raw = tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_omega = _ac_sigmoid(omega_raw, FP64)
    gamma_eff = _ac_sigmoid(gamma_raw, FP64)
    d_gamma = gamma_eff * (1.0 - gamma_eff)
    dt_base = _ac_sigmoid(dt_raw, FP64)
    d_dt = dt_base * (1.0 - dt_base)
    sig_eta = _ac_sigmoid(eta_raw, FP64)
    sig_lam = _ac_sigmoid(lam_raw, FP64)
    sig_kappa = _ac_sigmoid(kappa_raw, FP64)

    omega_eff = _ac_softplus_pos(omega_raw, EPS_VAL, FP64)
    eta_eff = _ac_softplus_pos(eta_raw, EPS_VAL, FP64)
    lam_eff = _ac_softplus_pos(lam_raw, EPS_VAL, FP64)
    kappa_eff = _ac_softplus_pos(kappa_raw, EPS_VAL, FP64)

    omega_sq = omega_eff * omega_eff
    damp_half = 1.0 - 0.5 * gamma_eff

    lam_q_next = tl.zeros([BLOCK_DH], dtype=ACC)
    lam_p_next = tl.zeros([BLOCK_DH], dtype=ACC)

    acc_d_omega = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_gamma = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_dt = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_eta = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_lam = tl.zeros([BLOCK_DH], dtype=ACC)
    acc_d_kappa = tl.zeros([BLOCK_DH], dtype=ACC)

    x_b_base = pid_b * stride_xb + offs_d * stride_xd
    c_b_base = pid_b * stride_cb + offs_d * stride_cd
    w_b_base = pid_b * stride_wb + offs_d * stride_wd

    for seg_rev in range(0, NUM_SEGS):
        s = NUM_SEGS - 1 - seg_rev
        t_start = s * SEG_LEN
        t_end = tl.minimum(t_start + SEG_LEN, L)
        seg_steps = t_end - t_start

        # Pass 1 (O(seg_steps)): Forward replay from checkpoint s into reused O(sqrt(L)*D) scratch
        ckpt_off = c_b_base + s * stride_cs
        q_cur = tl.load(Q_ckpt_ptr + ckpt_off, mask=mask_d, other=0.0).to(ACC)
        p_cur = tl.load(P_ckpt_ptr + ckpt_off, mask=mask_d, other=0.0).to(ACC)

        for local_idx in range(0, seg_steps):
            w_off = w_b_base + local_idx * stride_ws
            tl.store(Q_work_ptr + w_off, q_cur.to(Q_work_ptr.dtype.element_ty), mask=mask_d)
            tl.store(P_work_ptr + w_off, p_cur.to(P_work_ptr.dtype.element_ty), mask=mask_d)

            t = t_start + local_idx
            tau_off = x_b_base + t * stride_xl
            u_tau = tl.load(U_ptr + tau_off, mask=mask_d, other=0.0).to(ACC)
            v_tau = tl.load(V_ptr + tau_off, mask=mask_d, other=0.0).to(ACC)

            e_loc_tau = u_tau * u_tau + v_tau * v_tau + omega_sq * (q_cur * q_cur) + p_cur * p_cur
            dt_tau = dt_base / tl.sqrt(1.0 + eta_eff * e_loc_tau)

            q_sq_tau = q_cur * q_cur
            s_tau = 1.0 / (1.0 + kappa_eff * q_sq_tau)
            f_tau = -omega_sq * q_cur - lam_eff * q_cur * q_sq_tau * (s_tau * s_tau) * (1.0 + 0.5 * kappa_eff * q_sq_tau)
            p_half_tau = damp_half * p_cur + 0.5 * dt_tau * f_tau + 0.5 * v_tau
            q_next_tau = q_cur + dt_tau * p_half_tau + u_tau

            qn_sq_tau = q_next_tau * q_next_tau
            sn_tau = 1.0 / (1.0 + kappa_eff * qn_sq_tau)
            fn_tau = -omega_sq * q_next_tau - lam_eff * q_next_tau * qn_sq_tau * (sn_tau * sn_tau) * (1.0 + 0.5 * kappa_eff * qn_sq_tau)
            p_next_tau = damp_half * p_half_tau + 0.5 * dt_tau * fn_tau + 0.5 * v_tau

            q_cur = q_next_tau
            p_cur = p_next_tau

        # Pass 2 (O(seg_steps)): Exact reverse discrete adjoint sweep across segment s
        for local_rev in range(0, seg_steps):
            local_idx = seg_steps - 1 - local_rev
            t = t_start + local_idx
            w_off = w_b_base + local_idx * stride_ws
            q_prev = tl.load(Q_work_ptr + w_off, mask=mask_d, other=0.0).to(ACC)
            p_prev = tl.load(P_work_ptr + w_off, mask=mask_d, other=0.0).to(ACC)

            base_off = x_b_base + t * stride_xl
            u_t = tl.load(U_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
            v_t = tl.load(V_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
            dyq_t = tl.load(DYQ_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
            dyp_t = tl.load(DYP_ptr + base_off, mask=mask_d, other=0.0).to(ACC)

            e_loc = u_t * u_t + v_t * v_t + omega_sq * (q_prev * q_prev) + p_prev * p_prev
            r_dt = 1.0 / tl.sqrt(1.0 + eta_eff * e_loc)
            dt_t = dt_base * r_dt

            q_prev_sq = q_prev * q_prev
            s_prev = 1.0 / (1.0 + kappa_eff * q_prev_sq)
            f_prev = -omega_sq * q_prev - lam_eff * q_prev * q_prev_sq * (s_prev * s_prev) * (1.0 + 0.5 * kappa_eff * q_prev_sq)
            df_dq_prev = -omega_sq - lam_eff * q_prev_sq * (s_prev * s_prev * s_prev) * (
                3.0 + 1.5 * kappa_eff * q_prev_sq + 0.5 * kappa_eff * kappa_eff * q_prev_sq * q_prev_sq
            )

            p_half = damp_half * p_prev + 0.5 * dt_t * f_prev + 0.5 * v_t
            q_t = q_prev + dt_t * p_half + u_t

            q_t_sq = q_t * q_t
            s_t = 1.0 / (1.0 + kappa_eff * q_t_sq)
            f_t = -omega_sq * q_t - lam_eff * q_t * q_t_sq * (s_t * s_t) * (1.0 + 0.5 * kappa_eff * q_t_sq)
            df_dq_t = -omega_sq - lam_eff * q_t_sq * (s_t * s_t * s_t) * (
                3.0 + 1.5 * kappa_eff * q_t_sq + 0.5 * kappa_eff * kappa_eff * q_t_sq * q_t_sq
            )
            p_t = damp_half * p_half + 0.5 * dt_t * f_t + 0.5 * v_t

            e_ham = 0.5 * (p_t * p_t + omega_sq * q_t_sq) + 0.25 * lam_eff * (q_t_sq * q_t_sq) * s_t
            inv_denom = 1.0 / (1.0 + kappa_eff * e_ham)
            env = tl.sqrt(inv_denom)
            env_cubed = env * inv_denom

            g_env = dyq_t * p_t - dyp_t * omega_eff * q_t
            g_eham = -0.5 * kappa_eff * env_cubed * g_env

            acc_d_kappa += -0.5 * e_ham * env_cubed * g_env + g_eham * (-0.25 * lam_eff * (q_t_sq * q_t_sq * q_t_sq) * (s_t * s_t))
            acc_d_lam += g_eham * (0.25 * (q_t_sq * q_t_sq) * s_t)
            acc_d_omega += -env * q_t * dyp_t + g_eham * omega_eff * q_t_sq

            g_qt_readout = -env * omega_eff * dyp_t + g_eham * (-f_t)
            g_pt_readout = env * dyq_t + g_eham * p_t

            mu_pt = g_pt_readout + lam_p_next
            g_ft = 0.5 * dt_t * mu_pt
            acc_d_gamma += -0.5 * p_half * mu_pt
            acc_d_omega += g_ft * (-2.0 * omega_eff * q_t)
            acc_d_lam += g_ft * (-q_t * q_t_sq * (s_t * s_t) * (1.0 + 0.5 * kappa_eff * q_t_sq))
            acc_d_kappa += g_ft * (0.5 * lam_eff * q_t * (q_t_sq * q_t_sq) * (s_t * s_t * s_t) * (3.0 + kappa_eff * q_t_sq))

            mu_qt = g_qt_readout + lam_q_next + g_ft * df_dq_t
            mu_p_half = damp_half * mu_pt + dt_t * mu_qt

            g_fprev = 0.5 * dt_t * mu_p_half
            acc_d_gamma += -0.5 * p_prev * mu_p_half
            acc_d_omega += g_fprev * (-2.0 * omega_eff * q_prev)
            acc_d_lam += g_fprev * (-q_prev * q_prev_sq * (s_prev * s_prev) * (1.0 + 0.5 * kappa_eff * q_prev_sq))
            acc_d_kappa += g_fprev * (0.5 * lam_eff * q_prev * (q_prev_sq * q_prev_sq) * (s_prev * s_prev * s_prev) * (3.0 + kappa_eff * q_prev_sq))

            g_dt_t = 0.5 * f_t * mu_pt + p_half * mu_qt + 0.5 * f_prev * mu_p_half
            r_dt_cubed = r_dt * r_dt * r_dt
            acc_d_dt += g_dt_t * r_dt
            acc_d_eta += g_dt_t * (-0.5 * dt_base * e_loc * r_dt_cubed)
            g_eloc = g_dt_t * (-0.5 * dt_base * eta_eff * r_dt_cubed)

            acc_d_omega += g_eloc * 2.0 * omega_eff * q_prev_sq

            du_t = mu_qt + 2.0 * u_t * g_eloc
            dv_t = 0.5 * (mu_pt + mu_p_half) + 2.0 * v_t * g_eloc
            tl.store(DU_ptr + base_off, du_t.to(DU_ptr.dtype.element_ty), mask=mask_d)
            tl.store(DV_ptr + base_off, dv_t.to(DV_ptr.dtype.element_ty), mask=mask_d)

            lam_q_next = mu_qt + g_fprev * df_dq_prev + 2.0 * omega_sq * q_prev * g_eloc
            lam_p_next = damp_half * mu_p_half + 2.0 * p_prev * g_eloc

    part_off = pid_b * Dh + offs_d
    tl.store(DOmega_part_ptr + part_off, (sig_omega * acc_d_omega).to(DOmega_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DGamma_part_ptr + part_off, (d_gamma * acc_d_gamma).to(DGamma_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DDt_part_ptr + part_off, (d_dt * acc_d_dt).to(DDt_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DEta_part_ptr + part_off, (sig_eta * acc_d_eta).to(DEta_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DLambda_part_ptr + part_off, (sig_lam * acc_d_lam).to(DLambda_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DKappa_part_ptr + part_off, (sig_kappa * acc_d_kappa).to(DKappa_part_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_PIX", "Hs", "Ws", "Dr", "NUM_CTAS", "stride_b", "stride_h", "stride_w", "stride_d"])
def adaptive_crank_nicolson_2d_fwd_kernel(
    U_ptr,
    V_ptr,
    Du_raw_ptr,
    Dv_raw_ptr,
    Dt_raw_ptr,
    Mu_imp_raw_ptr,
    Eta_stiff_raw_ptr,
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
    """Stiffness-Adaptive Crank-Nicolson IMEX 2D Forward Kernel."""
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DR + tl.arange(0, BLOCK_DR)
    mask_d = offs_d < Dr

    du_eff = 0.25 * _ac_sigmoid(tl.load(Du_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)
    dv_eff = 0.25 * _ac_sigmoid(tl.load(Dv_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)
    dt_eff = _ac_sigmoid(tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)
    mu_eff = _ac_softplus_pos(tl.load(Mu_imp_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)
    eta_stiff = _ac_softplus_pos(tl.load(Eta_stiff_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)
    eps_eff = _ac_sigmoid(tl.load(Eps_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)
    b_eff = _ac_softplus_pos(tl.load(B_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)
    kappa_eff = _ac_softplus_pos(tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)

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

        e_uv = u_c * u_c + v_c * v_c
        r_cn = 1.0 / (1.0 + 0.5 * dt_eff * mu_eff * (1.0 + eta_stiff * e_uv))
        eff_step = dt_eff * r_cn
        s_react = 1.0 / (1.0 + kappa_eff * e_uv)
        ru = -v_c - (u_c * u_c * u_c) / 3.0
        rv = u_c - b_eff * (v_c * v_c * v_c) / 3.0

        tl.store(YU_ptr + center_off, (eff_step * (du_eff * nb_u + s_react * ru)).to(YU_ptr.dtype.element_ty), mask=mask_d)
        tl.store(YV_ptr + center_off, (eff_step * (dv_eff * nb_v + eps_eff * s_react * rv)).to(YV_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_PIX", "Hs", "Ws", "Dr", "NUM_CTAS", "stride_b", "stride_h", "stride_w", "stride_d"])
def adaptive_crank_nicolson_2d_bwd_kernel(
    U_ptr,
    V_ptr,
    DYU_ptr,
    DYV_ptr,
    Du_raw_ptr,
    Dv_raw_ptr,
    Dt_raw_ptr,
    Mu_imp_raw_ptr,
    Eta_stiff_raw_ptr,
    Eps_raw_ptr,
    B_raw_ptr,
    Kappa_raw_ptr,
    DU_in_ptr,
    DV_in_ptr,
    DDu_part_ptr,
    DDv_part_ptr,
    DDt_part_ptr,
    DMu_part_ptr,
    DEta_part_ptr,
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
    """Zero-Atomic Backward Kernel for Stiffness-Adaptive Crank-Nicolson 2D PDE."""
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DR + tl.arange(0, BLOCK_DR)
    mask_d = offs_d < Dr

    du_raw = tl.load(Du_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dv_raw = tl.load(Dv_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    dt_raw = tl.load(Dt_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    mu_raw = tl.load(Mu_imp_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    eta_raw = tl.load(Eta_stiff_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    eps_raw = tl.load(Eps_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    b_raw = tl.load(B_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    kappa_raw = tl.load(Kappa_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_du = _ac_sigmoid(du_raw, FP64)
    sig_dv = _ac_sigmoid(dv_raw, FP64)
    dt_eff = _ac_sigmoid(dt_raw, FP64)
    sig_mu = _ac_sigmoid(mu_raw, FP64)
    sig_eta = _ac_sigmoid(eta_raw, FP64)
    eps_eff = _ac_sigmoid(eps_raw, FP64)
    sig_b = _ac_sigmoid(b_raw, FP64)
    sig_kap = _ac_sigmoid(kappa_raw, FP64)

    du_eff = 0.25 * sig_du
    dv_eff = 0.25 * sig_dv
    mu_eff = _ac_softplus_pos(mu_raw, EPS_VAL, FP64)
    eta_stiff = _ac_softplus_pos(eta_raw, EPS_VAL, FP64)
    b_eff = _ac_softplus_pos(b_raw, EPS_VAL, FP64)
    kappa_eff = _ac_softplus_pos(kappa_raw, EPS_VAL, FP64)
    half_dt_mu = 0.5 * dt_eff * mu_eff

    acc_d_du = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_dv = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_dt = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_mu = tl.zeros([BLOCK_DR], dtype=ACC)
    acc_d_eta = tl.zeros([BLOCK_DR], dtype=ACC)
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

        dyu_up = tl.load(DYU_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
        dyu_dn = tl.load(DYU_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
        dyu_lf = tl.load(DYU_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
        dyu_rt = tl.load(DYU_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)

        dyv_up = tl.load(DYV_ptr + center_off - stride_h, mask=m_up, other=0.0).to(ACC)
        dyv_dn = tl.load(DYV_ptr + center_off + stride_h, mask=m_dn, other=0.0).to(ACC)
        dyv_lf = tl.load(DYV_ptr + center_off - stride_w, mask=m_lf, other=0.0).to(ACC)
        dyv_rt = tl.load(DYV_ptr + center_off + stride_w, mask=m_rt, other=0.0).to(ACC)

        # Neighbor spatially-varying eff_step for exact adjoint of N_2D
        eff_up = dt_eff / (1.0 + half_dt_mu * (1.0 + eta_stiff * (u_up * u_up + v_up * v_up)))
        eff_dn = dt_eff / (1.0 + half_dt_mu * (1.0 + eta_stiff * (u_dn * u_dn + v_dn * v_dn)))
        eff_lf = dt_eff / (1.0 + half_dt_mu * (1.0 + eta_stiff * (u_lf * u_lf + v_lf * v_lf)))
        eff_rt = dt_eff / (1.0 + half_dt_mu * (1.0 + eta_stiff * (u_rt * u_rt + v_rt * v_rt)))

        g_nb_u = du_eff * (dyu_up * eff_up + dyu_dn * eff_dn + dyu_lf * eff_lf + dyu_rt * eff_rt)
        g_nb_v = dv_eff * (dyv_up * eff_up + dyv_dn * eff_dn + dyv_lf * eff_lf + dyv_rt * eff_rt)

        e_uv = u_c * u_c + v_c * v_c
        stiff_factor = 1.0 + eta_stiff * e_uv
        r_cn = 1.0 / (1.0 + half_dt_mu * stiff_factor)
        r_cn_sq = r_cn * r_cn
        eff_step = dt_eff * r_cn

        s_react = 1.0 / (1.0 + kappa_eff * e_uv)
        s_sq = s_react * s_react
        ru = -v_c - (u_c * u_c * u_c) / 3.0
        rv = u_c - b_eff * (v_c * v_c * v_c) / 3.0
        rate_u = du_eff * nb_u + s_react * ru
        rate_v = dv_eff * nb_v + eps_eff * s_react * rv

        g_eff_step = dyu_c * rate_u + dyv_c * rate_v
        g_denom = -g_eff_step * dt_eff * r_cn_sq
        g_energy_stiff = g_denom * half_dt_mu * eta_stiff

        g_rate_u = dyu_c * eff_step
        g_rate_v = dyv_c * eff_step
        g_s = g_rate_u * ru + g_rate_v * eps_eff * rv
        g_euv = -g_s * kappa_eff * s_sq + g_energy_stiff
        g_ru = g_rate_u * s_react
        g_rv = g_rate_v * eps_eff * s_react

        du_in = g_nb_u + g_ru * (-u_c * u_c) + g_rv + 2.0 * u_c * g_euv
        dv_in = g_nb_v - g_ru - g_rv * b_eff * (v_c * v_c) + 2.0 * v_c * g_euv
        tl.store(DU_in_ptr + center_off, du_in.to(DU_in_ptr.dtype.element_ty), mask=mask_d)
        tl.store(DV_in_ptr + center_off, dv_in.to(DV_in_ptr.dtype.element_ty), mask=mask_d)

        acc_d_dt += g_eff_step * r_cn_sq
        acc_d_mu += g_denom * 0.5 * dt_eff * stiff_factor
        acc_d_eta += g_denom * half_dt_mu * e_uv
        acc_d_du += g_rate_u * nb_u
        acc_d_dv += g_rate_v * nb_v
        acc_d_eps += g_rate_v * s_react * rv
        acc_d_b += g_rate_v * eps_eff * s_react * (-(v_c * v_c * v_c) / 3.0)
        acc_d_kap += -g_s * e_uv * s_sq

    part_off = pid_c * Dr + offs_d
    tl.store(DDu_part_ptr + part_off, (acc_d_du * 0.25 * sig_du * (1.0 - sig_du)).to(DDu_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DDv_part_ptr + part_off, (acc_d_dv * 0.25 * sig_dv * (1.0 - sig_dv)).to(DDv_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DDt_part_ptr + part_off, (acc_d_dt * dt_eff * (1.0 - dt_eff)).to(DDt_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DMu_part_ptr + part_off, (acc_d_mu * sig_mu).to(DMu_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DEta_part_ptr + part_off, (acc_d_eta * sig_eta).to(DEta_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DEps_part_ptr + part_off, (acc_d_eps * eps_eff * (1.0 - eps_eff)).to(DEps_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DB_part_ptr + part_off, (acc_d_b * sig_b).to(DB_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DKappa_part_ptr + part_off, (acc_d_kap * sig_kap).to(DKappa_part_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_TOKENS", "D", "stride_bl", "stride_d"])
def adaptive_rk21_zpe_wave_fwd_kernel(
    X_ptr,
    Omega_raw_ptr,
    M_gap_raw_ptr,
    Alpha_raw_ptr,
    H_rk_raw_ptr,
    Beta_tol_raw_ptr,
    Y_ptr,
    N_TOKENS,
    D,
    stride_bl,
    stride_d,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_D: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """2D-Tiled Embedded RK2(1) Adaptive Quantum ZPE Wave-Packet Forward Kernel."""
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_m = offs_m < N_TOKENS
    mask_d = offs_d < D
    mask_2d = mask_m[:, None] & mask_d[None, :]

    omega_d = _ac_softplus_pos(tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)[None, :]
    m_gap = _ac_softplus_pos(tl.load(M_gap_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)[None, :]
    alpha_eff = _ac_sigmoid(tl.load(Alpha_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)[None, :]
    h_rk = _ac_sigmoid(tl.load(H_rk_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)[None, :]
    beta_tol = _ac_softplus_pos(tl.load(Beta_tol_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)[None, :]

    base = offs_m[:, None] * stride_bl + offs_d[None, :] * stride_d
    x = tl.load(X_ptr + base, mask=mask_2d, other=0.0).to(ACC)

    ev1 = x * x + omega_d * omega_d + EPS_VAL
    k1 = _ac_exp(-(m_gap * m_gap) / ev1, FP64) * x * (1.0 + alpha_eff * omega_d / tl.sqrt(ev1))

    x_mid = x + 0.5 * h_rk * k1
    ev2 = x_mid * x_mid + omega_d * omega_d + EPS_VAL
    k2 = _ac_exp(-(m_gap * m_gap) / ev2, FP64) * x_mid * (1.0 + alpha_eff * omega_d / tl.sqrt(ev2))

    delta = k2 - k1
    w_adapt = 1.0 / tl.sqrt(1.0 + beta_tol * (delta * delta))
    y = h_rk * (k1 + w_adapt * delta)
    tl.store(Y_ptr + base, y.to(Y_ptr.dtype.element_ty), mask=mask_2d)


@triton.jit(do_not_specialize=["N_TOKENS", "D", "NUM_CTAS", "stride_bl", "stride_d"])
def adaptive_rk21_zpe_wave_bwd_kernel(
    X_ptr,
    DY_ptr,
    Omega_raw_ptr,
    M_gap_raw_ptr,
    Alpha_raw_ptr,
    H_rk_raw_ptr,
    Beta_tol_raw_ptr,
    DX_ptr,
    DOmega_part_ptr,
    DM_gap_part_ptr,
    DAlpha_part_ptr,
    DH_rk_part_ptr,
    DBeta_tol_part_ptr,
    N_TOKENS,
    D,
    NUM_CTAS,
    stride_bl,
    stride_d,
    EPS_VAL: tl.constexpr = 1e-4,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_D: tl.constexpr = 64,
    ACC: tl.constexpr = tl.float32,
    FP64: tl.constexpr = False,
):
    """Zero-Atomic 2D-Tiled Backward Kernel for Embedded RK2(1) Adaptive ZPE Wave-Packet."""
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    omega_raw = tl.load(Omega_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    m_raw = tl.load(M_gap_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    alpha_raw = tl.load(Alpha_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    h_raw = tl.load(H_rk_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    beta_raw = tl.load(Beta_tol_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)

    sig_om = _ac_sigmoid(omega_raw, FP64)
    sig_mg = _ac_sigmoid(m_raw, FP64)
    alpha_1d = _ac_sigmoid(alpha_raw, FP64)
    h_1d = _ac_sigmoid(h_raw, FP64)
    sig_bt = _ac_sigmoid(beta_raw, FP64)

    omega_d = _ac_softplus_pos(omega_raw, EPS_VAL, FP64)[None, :]
    m_gap = _ac_softplus_pos(m_raw, EPS_VAL, FP64)[None, :]
    alpha_eff = alpha_1d[None, :]
    h_rk = h_1d[None, :]
    beta_tol = _ac_softplus_pos(beta_raw, EPS_VAL, FP64)[None, :]

    acc_d_om = tl.zeros([BLOCK_D], dtype=ACC)
    acc_d_mg = tl.zeros([BLOCK_D], dtype=ACC)
    acc_d_al = tl.zeros([BLOCK_D], dtype=ACC)
    acc_d_hrk = tl.zeros([BLOCK_D], dtype=ACC)
    acc_d_bt = tl.zeros([BLOCK_D], dtype=ACC)

    n_tiles = tl.cdiv(N_TOKENS, BLOCK_M)
    offs_m_base = tl.arange(0, BLOCK_M)
    for tile_idx in range(pid_c, n_tiles, NUM_CTAS):
        offs_m = tile_idx * BLOCK_M + offs_m_base
        mask_m = offs_m < N_TOKENS
        mask_2d = mask_m[:, None] & mask_d[None, :]
        base = offs_m[:, None] * stride_bl + offs_d[None, :] * stride_d

        x = tl.load(X_ptr + base, mask=mask_2d, other=0.0).to(ACC)
        dy = tl.load(DY_ptr + base, mask=mask_2d, other=0.0).to(ACC)

        ev1 = x * x + omega_d * omega_d + EPS_VAL
        inv_ev1 = 1.0 / ev1
        inv_sq1 = tl.sqrt(inv_ev1)
        g1 = _ac_exp(-(m_gap * m_gap) * inv_ev1, FP64)
        amp1 = x * (1.0 + alpha_eff * omega_d * inv_sq1)
        k1 = g1 * amp1
        df1_dev = g1 * (amp1 * (m_gap * m_gap) * (inv_ev1 * inv_ev1) - 0.5 * alpha_eff * omega_d * x * inv_sq1 * inv_ev1)
        dk1_dx = g1 * (1.0 + alpha_eff * omega_d * inv_sq1) + 2.0 * x * df1_dev
        dk1_dom = g1 * alpha_eff * x * inv_sq1 + 2.0 * omega_d * df1_dev
        dk1_dmg = amp1 * (-g1 * 2.0 * m_gap * inv_ev1)
        dk1_dal = g1 * omega_d * x * inv_sq1

        x_mid = x + 0.5 * h_rk * k1
        ev2 = x_mid * x_mid + omega_d * omega_d + EPS_VAL
        inv_ev2 = 1.0 / ev2
        inv_sq2 = tl.sqrt(inv_ev2)
        g2 = _ac_exp(-(m_gap * m_gap) * inv_ev2, FP64)
        amp2 = x_mid * (1.0 + alpha_eff * omega_d * inv_sq2)
        k2 = g2 * amp2
        df2_dev = g2 * (amp2 * (m_gap * m_gap) * (inv_ev2 * inv_ev2) - 0.5 * alpha_eff * omega_d * x_mid * inv_sq2 * inv_ev2)
        dk2_dxm = g2 * (1.0 + alpha_eff * omega_d * inv_sq2) + 2.0 * x_mid * df2_dev
        dk2_dom = g2 * alpha_eff * x_mid * inv_sq2 + 2.0 * omega_d * df2_dev
        dk2_dmg = amp2 * (-g2 * 2.0 * m_gap * inv_ev2)
        dk2_dal = g2 * omega_d * x_mid * inv_sq2

        delta = k2 - k1
        w = 1.0 / tl.sqrt(1.0 + beta_tol * (delta * delta))
        w_cu = w * w * w

        g_k2 = dy * h_rk * w_cu
        g_k1_dir = dy * h_rk * (1.0 - w_cu)
        g_xmid = g_k2 * dk2_dxm
        g_k1 = g_k1_dir + g_xmid * 0.5 * h_rk
        dx = g_xmid + g_k1 * dk1_dx
        tl.store(DX_ptr + base, dx.to(DX_ptr.dtype.element_ty), mask=mask_2d)

        acc_d_hrk += tl.sum(tl.where(mask_2d, dy * (k1 + w * delta) + g_xmid * 0.5 * k1, 0.0), axis=0)
        acc_d_bt += tl.sum(tl.where(mask_2d, dy * h_rk * (-0.5 * (delta * delta * delta) * w_cu), 0.0), axis=0)
        acc_d_om += tl.sum(tl.where(mask_2d, g_k2 * dk2_dom + g_k1 * dk1_dom, 0.0), axis=0)
        acc_d_mg += tl.sum(tl.where(mask_2d, g_k2 * dk2_dmg + g_k1 * dk1_dmg, 0.0), axis=0)
        acc_d_al += tl.sum(tl.where(mask_2d, g_k2 * dk2_dal + g_k1 * dk1_dal, 0.0), axis=0)

    part_off = pid_c * D + offs_d
    tl.store(DOmega_part_ptr + part_off, (acc_d_om * sig_om).to(DOmega_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DM_gap_part_ptr + part_off, (acc_d_mg * sig_mg).to(DM_gap_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DAlpha_part_ptr + part_off, (acc_d_al * alpha_1d * (1.0 - alpha_1d)).to(DAlpha_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DH_rk_part_ptr + part_off, (acc_d_hrk * h_1d * (1.0 - h_1d)).to(DH_rk_part_ptr.dtype.element_ty), mask=mask_d)
    tl.store(DBeta_tol_part_ptr + part_off, (acc_d_bt * sig_bt).to(DBeta_tol_part_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["N_TOKENS", "Dg", "stride_bl", "stride_d"])
def adaptive_dbi_gauge_membrane_fwd_kernel(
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
    """2D-Tiled Adaptive DBI Relativistic Membrane Stress & Gauge Flux Forward Kernel."""
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_DG + tl.arange(0, BLOCK_DG)
    mask_m = offs_m < N_TOKENS
    mask_d = offs_d < Dg
    mask_2d = mask_m[:, None] & mask_d[None, :]

    tau_eff = _ac_softplus_pos(tl.load(Tau_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)[None, :]
    beta_eff = _ac_softplus_pos(tl.load(Beta_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), EPS_VAL, FP64)[None, :]
    chi_eff = _ac_sigmoid(tl.load(Chi_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC), FP64)[None, :]
    mu_mem = tl.load(Mu_mem_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)[None, :]
    a_gauge = tl.load(A_gauge_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)[None, :]

    base = offs_m[:, None] * stride_bl + offs_d[None, :] * stride_d
    x1 = tl.load(X1_ptr + base, mask=mask_2d, other=0.0).to(ACC)
    x2 = tl.load(X2_ptr + base, mask=mask_2d, other=0.0).to(ACC)

    d1 = x1 - mu_mem
    d2 = x2 + mu_mem
    e_stretch = d1 * d1 + d2 * d2
    f_flux = x1 * x2 + a_gauge * (x1 - x2)
    rad = 1.0 + (tau_eff * tau_eff) * e_stretch + (beta_eff * beta_eff) * (f_flux * f_flux)
    d_dbi = 1.0 / tl.sqrt(rad)

    tl.store(Y1_ptr + base, (d_dbi * (-tau_eff * d1 + chi_eff * f_flux * x2)).to(Y1_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(Y2_ptr + base, (d_dbi * (tau_eff * d2 - chi_eff * f_flux * x1)).to(Y2_ptr.dtype.element_ty), mask=mask_2d)


@triton.jit(do_not_specialize=["N_TOKENS", "Dg", "NUM_CTAS", "stride_bl", "stride_d"])
def adaptive_dbi_gauge_membrane_bwd_kernel(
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
    """Zero-Atomic 2D-Tiled Adaptive DBI Membrane Stress & Gauge Flux Backward Kernel."""
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_DG + tl.arange(0, BLOCK_DG)
    mask_d = offs_d < Dg

    tau_raw = tl.load(Tau_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    beta_raw = tl.load(Beta_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    chi_raw = tl.load(Chi_raw_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)
    mu_mem = tl.load(Mu_mem_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)[None, :]
    a_gauge = tl.load(A_gauge_ptr + offs_d, mask=mask_d, other=0.0).to(ACC)[None, :]

    sig_tau = _ac_sigmoid(tau_raw, FP64)
    sig_beta = _ac_sigmoid(beta_raw, FP64)
    chi_1d = _ac_sigmoid(chi_raw, FP64)
    d_chi = chi_1d * (1.0 - chi_1d)

    tau_eff = _ac_softplus_pos(tau_raw, EPS_VAL, FP64)[None, :]
    beta_eff = _ac_softplus_pos(beta_raw, EPS_VAL, FP64)[None, :]
    chi_eff = chi_1d[None, :]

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
        g_fflux = g_rad * 2.0 * (beta_eff * beta_eff) * f_flux + g_m1 * chi_eff * x2 - g_m2 * chi_eff * x1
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
# 2. Operator I: CheckpointedAdaptiveStormerVerletOp (自适应步长 + O(sqrt(L)*D) 伴随检查点)
# ==============================================================================
def _anharmonic_force_and_derivs(
    q: np.ndarray,
    omega_eff: np.ndarray,
    lam_eff: np.ndarray,
    kappa_eff: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_sq = q * q
    s_q = 1.0 / (1.0 + kappa_eff * q_sq)
    s_sq = s_q * s_q
    s_cu = s_sq * s_q
    omega_sq = omega_eff * omega_eff

    f_q = -omega_sq * q - lam_eff * q * q_sq * s_sq * (1.0 + 0.5 * kappa_eff * q_sq)
    df_dq = -omega_sq - lam_eff * q_sq * s_cu * (
        3.0 + 1.5 * kappa_eff * q_sq + 0.5 * (kappa_eff * kappa_eff) * (q_sq * q_sq)
    )
    return f_q, df_dq, s_q


def checkpointed_adaptive_verlet_forward_numpy(
    x: np.ndarray,
    omega_raw: np.ndarray,
    gamma_raw: np.ndarray,
    dt_raw: np.ndarray,
    eta_err_raw: np.ndarray,
    lam_raw: np.ndarray,
    kappa_raw: np.ndarray,
    seg_len: Optional[int] = None,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Forward Pass with Adaptive Step-Size Control and O(sqrt(L) * D) Segment Checkpointing.
    """
    x64 = np.asarray(x, dtype=np.float64)
    B, L, D = x64.shape
    Dh = D // 2
    if seg_len is None:
        seg_len = max(1, int(math.ceil(math.sqrt(L))))
    elif int(seg_len) <= 0:
        raise ValueError(f"seg_len must be positive, got {seg_len}")
    num_segs = triton.cdiv(L, seg_len)

    u = x64[:, :, :Dh]
    v = x64[:, :, Dh:]

    omega_raw64 = np.asarray(omega_raw, dtype=np.float64)
    gamma_raw64 = np.asarray(gamma_raw, dtype=np.float64)
    dt_raw64 = np.asarray(dt_raw, dtype=np.float64)
    eta_raw64 = np.asarray(eta_err_raw, dtype=np.float64)
    lam_raw64 = np.asarray(lam_raw, dtype=np.float64)
    kappa_raw64 = np.asarray(kappa_raw, dtype=np.float64)

    omega_eff = softplus_pos_np(omega_raw64, eps=eps_zpe)
    gamma_eff = sigmoid_np(gamma_raw64)
    dt_base = sigmoid_np(dt_raw64)
    eta_eff = softplus_pos_np(eta_raw64, eps=eps_zpe)
    lam_eff = softplus_pos_np(lam_raw64, eps=eps_zpe)
    kappa_eff = softplus_pos_np(kappa_raw64, eps=eps_zpe)

    omega_sq = omega_eff * omega_eff
    damp_half = 1.0 - 0.5 * gamma_eff

    q_ckpt = np.zeros((B, num_segs, Dh), dtype=np.float64)
    p_ckpt = np.zeros((B, num_segs, Dh), dtype=np.float64)

    yq = np.zeros((B, L, Dh), dtype=np.float64)
    yp = np.zeros((B, L, Dh), dtype=np.float64)

    q_prev = np.zeros((B, Dh), dtype=np.float64)
    p_prev = np.zeros((B, Dh), dtype=np.float64)

    for t in range(L):
        if (t % seg_len) == 0:
            s_idx = t // seg_len
            q_ckpt[:, s_idx, :] = q_prev
            p_ckpt[:, s_idx, :] = p_prev

        u_t = u[:, t, :]
        v_t = v[:, t, :]

        e_loc = u_t * u_t + v_t * v_t + omega_sq * (q_prev * q_prev) + p_prev * p_prev
        dt_t = dt_base / np.sqrt(1.0 + eta_eff * e_loc)

        f_prev, _, _ = _anharmonic_force_and_derivs(q_prev, omega_eff, lam_eff, kappa_eff)
        p_half = damp_half * p_prev + 0.5 * dt_t * f_prev + 0.5 * v_t
        q_t = q_prev + dt_t * p_half + u_t
        f_t, _, s_t = _anharmonic_force_and_derivs(q_t, omega_eff, lam_eff, kappa_eff)
        p_t = damp_half * p_half + 0.5 * dt_t * f_t + 0.5 * v_t

        q_t_sq = q_t * q_t
        e_ham = 0.5 * (p_t * p_t + omega_sq * q_t_sq) + 0.25 * lam_eff * (q_t_sq * q_t_sq) * s_t
        env = 1.0 / np.sqrt(1.0 + kappa_eff * e_ham)

        yq[:, t, :] = env * p_t
        yp[:, t, :] = -env * omega_eff * q_t

        q_prev = q_t
        p_prev = p_t

    y = np.concatenate([yq, yp], axis=-1)
    cache = {
        "u": u,
        "v": v,
        "q_ckpt": q_ckpt,
        "p_ckpt": p_ckpt,
        "seg_len": seg_len,
        "num_segs": num_segs,
        "eps_zpe": float(eps_zpe),
        "omega_raw": omega_raw64,
        "gamma_raw": gamma_raw64,
        "dt_raw": dt_raw64,
        "eta_err_raw": eta_raw64,
        "lam_raw": lam_raw64,
        "kappa_raw": kappa_raw64,
        "omega_eff": omega_eff,
        "gamma_eff": gamma_eff,
        "dt_base": dt_base,
        "eta_eff": eta_eff,
        "lam_eff": lam_eff,
        "kappa_eff": kappa_eff,
    }
    return y, cache


def checkpointed_adaptive_verlet_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    O(sqrt(L) * D) Segment-Recomputed Discrete Adjoint Backward Pass.
    """
    dy64 = np.asarray(dy, dtype=np.float64)
    u = cache["u"]
    v = cache["v"]
    q_ckpt = cache["q_ckpt"]
    p_ckpt = cache["p_ckpt"]
    seg_len = cache["seg_len"]
    num_segs = cache["num_segs"]
    B, L, Dh = u.shape

    dyq = dy64[:, :, :Dh]
    dyp = dy64[:, :, Dh:]

    omega_eff = cache["omega_eff"]
    gamma_eff = cache["gamma_eff"]
    dt_base = cache["dt_base"]
    eta_eff = cache["eta_eff"]
    lam_eff = cache["lam_eff"]
    kappa_eff = cache["kappa_eff"]

    omega_sq = omega_eff * omega_eff
    damp_half = 1.0 - 0.5 * gamma_eff

    du = np.zeros((B, L, Dh), dtype=np.float64)
    dv = np.zeros((B, L, Dh), dtype=np.float64)

    d_omega_eff = np.zeros(Dh, dtype=np.float64)
    d_gamma_eff = np.zeros(Dh, dtype=np.float64)
    d_dt_base = np.zeros(Dh, dtype=np.float64)
    d_eta_eff = np.zeros(Dh, dtype=np.float64)
    d_lam_eff = np.zeros(Dh, dtype=np.float64)
    d_kappa_eff = np.zeros(Dh, dtype=np.float64)

    lam_q_next = np.zeros((B, Dh), dtype=np.float64)
    lam_p_next = np.zeros((B, Dh), dtype=np.float64)

    q_prev_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)
    p_prev_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)
    p_half_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)
    q_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)
    p_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)
    eloc_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)
    rdt_seg = np.zeros((B, seg_len, Dh), dtype=np.float64)

    for s in range(num_segs - 1, -1, -1):
        t_start = s * seg_len
        t_end = min(t_start + seg_len, L)
        cur_len = t_end - t_start

        q_cur = q_ckpt[:, s, :].copy()
        p_cur = p_ckpt[:, s, :].copy()
        for local_idx in range(cur_len):
            t = t_start + local_idx
            u_t = u[:, t, :]
            v_t = v[:, t, :]

            q_prev_seg[:, local_idx, :] = q_cur
            p_prev_seg[:, local_idx, :] = p_cur

            e_loc = u_t * u_t + v_t * v_t + omega_sq * (q_cur * q_cur) + p_cur * p_cur
            r_dt = 1.0 / np.sqrt(1.0 + eta_eff * e_loc)
            dt_t = dt_base * r_dt

            eloc_seg[:, local_idx, :] = e_loc
            rdt_seg[:, local_idx, :] = r_dt

            f_prev, _, _ = _anharmonic_force_and_derivs(q_cur, omega_eff, lam_eff, kappa_eff)
            p_half = damp_half * p_cur + 0.5 * dt_t * f_prev + 0.5 * v_t
            q_next = q_cur + dt_t * p_half + u_t
            f_next, _, _ = _anharmonic_force_and_derivs(q_next, omega_eff, lam_eff, kappa_eff)
            p_next = damp_half * p_half + 0.5 * dt_t * f_next + 0.5 * v_t

            p_half_seg[:, local_idx, :] = p_half
            q_seg[:, local_idx, :] = q_next
            p_seg[:, local_idx, :] = p_next

            q_cur = q_next
            p_cur = p_next

        for local_idx in range(cur_len - 1, -1, -1):
            t = t_start + local_idx
            u_t = u[:, t, :]
            v_t = v[:, t, :]
            dyq_t = dyq[:, t, :]
            dyp_t = dyp[:, t, :]

            q_prev = q_prev_seg[:, local_idx, :]
            p_prev = p_prev_seg[:, local_idx, :]
            p_half = p_half_seg[:, local_idx, :]
            q_t = q_seg[:, local_idx, :]
            p_t = p_seg[:, local_idx, :]
            e_loc = eloc_seg[:, local_idx, :]
            r_dt = rdt_seg[:, local_idx, :]
            dt_t = dt_base * r_dt

            f_t, df_dq_t, s_t = _anharmonic_force_and_derivs(q_t, omega_eff, lam_eff, kappa_eff)
            q_t_sq = q_t * q_t
            e_ham = 0.5 * (p_t * p_t + omega_sq * q_t_sq) + 0.25 * lam_eff * (q_t_sq * q_t_sq) * s_t
            inv_denom = 1.0 / (1.0 + kappa_eff * e_ham)
            env = np.sqrt(inv_denom)
            env_cubed = env * inv_denom

            g_env = dyq_t * p_t - dyp_t * omega_eff * q_t
            g_eham = -0.5 * kappa_eff * env_cubed * g_env

            d_kappa_eff += np.sum(
                -0.5 * e_ham * env_cubed * g_env
                + g_eham * (-0.25 * lam_eff * (q_t_sq * q_t_sq * q_t_sq) * (s_t * s_t)),
                axis=0,
            )
            d_lam_eff += np.sum(g_eham * (0.25 * (q_t_sq * q_t_sq) * s_t), axis=0)
            d_omega_eff += np.sum(-env * q_t * dyp_t + g_eham * omega_eff * q_t_sq, axis=0)

            g_qt_readout = -env * omega_eff * dyp_t + g_eham * (-f_t)
            g_pt_readout = env * dyq_t + g_eham * p_t

            mu_pt = g_pt_readout + lam_p_next
            g_ft = 0.5 * dt_t * mu_pt
            d_gamma_eff += np.sum(-0.5 * p_half * mu_pt, axis=0)

            d_omega_eff += np.sum(g_ft * (-2.0 * omega_eff * q_t), axis=0)
            d_lam_eff += np.sum(g_ft * (-q_t * q_t_sq * (s_t * s_t) * (1.0 + 0.5 * kappa_eff * q_t_sq)), axis=0)
            d_kappa_eff += np.sum(
                g_ft * (0.5 * lam_eff * q_t * (q_t_sq * q_t_sq) * (s_t * s_t * s_t) * (3.0 + kappa_eff * q_t_sq)),
                axis=0,
            )

            mu_qt = g_qt_readout + lam_q_next + g_ft * df_dq_t
            mu_p_half = damp_half * mu_pt + dt_t * mu_qt

            f_prev, df_dq_prev, s_prev = _anharmonic_force_and_derivs(q_prev, omega_eff, lam_eff, kappa_eff)
            q_prev_sq = q_prev * q_prev
            g_fprev = 0.5 * dt_t * mu_p_half
            d_gamma_eff += np.sum(-0.5 * p_prev * mu_p_half, axis=0)

            d_omega_eff += np.sum(g_fprev * (-2.0 * omega_eff * q_prev), axis=0)
            d_lam_eff += np.sum(
                g_fprev * (-q_prev * q_prev_sq * (s_prev * s_prev) * (1.0 + 0.5 * kappa_eff * q_prev_sq)),
                axis=0,
            )
            d_kappa_eff += np.sum(
                g_fprev
                * (0.5 * lam_eff * q_prev * (q_prev_sq * q_prev_sq) * (s_prev * s_prev * s_prev) * (3.0 + kappa_eff * q_prev_sq)),
                axis=0,
            )

            g_dt_t = 0.5 * f_t * mu_pt + p_half * mu_qt + 0.5 * f_prev * mu_p_half
            r_dt_cubed = r_dt * r_dt * r_dt
            d_dt_base += np.sum(g_dt_t * r_dt, axis=0)
            d_eta_eff += np.sum(g_dt_t * (-0.5 * dt_base * e_loc * r_dt_cubed), axis=0)
            g_eloc = g_dt_t * (-0.5 * dt_base * eta_eff * r_dt_cubed)

            d_omega_eff += np.sum(g_eloc * 2.0 * omega_eff * q_prev_sq, axis=0)

            du[:, t, :] = mu_qt + 2.0 * u_t * g_eloc
            dv[:, t, :] = 0.5 * (mu_pt + mu_p_half) + 2.0 * v_t * g_eloc

            lam_q_next = mu_qt + g_fprev * df_dq_prev + 2.0 * omega_sq * q_prev * g_eloc
            lam_p_next = damp_half * mu_p_half + 2.0 * p_prev * g_eloc

    dx = np.concatenate([du, dv], axis=-1)
    return (
        dx,
        d_omega_eff * d_softplus_np(cache["omega_raw"]),
        d_gamma_eff * d_sigmoid_np(cache["gamma_raw"]),
        d_dt_base * d_sigmoid_np(cache["dt_raw"]),
        d_eta_eff * d_softplus_np(cache["eta_err_raw"]),
        d_lam_eff * d_softplus_np(cache["lam_raw"]),
        d_kappa_eff * d_softplus_np(cache["kappa_raw"]),
    )


def uncheckpointed_full_traj_adaptive_verlet_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, Any],
    eps_zpe: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent reference O(L * D) full-trajectory reverse-mode adjoint backward pass."""
    dy64 = np.asarray(dy, dtype=np.float64)
    u = np.asarray(cache["u"], dtype=np.float64)
    v = np.asarray(cache["v"], dtype=np.float64)
    B, L, Dh = u.shape
    dyq = dy64[:, :, :Dh]
    dyp = dy64[:, :, Dh:]

    eff_eps = float(cache.get("eps_zpe", EPS_ZPE) if eps_zpe is None else eps_zpe)
    omega_raw = np.asarray(cache["omega_raw"], dtype=np.float64)
    gamma_raw = np.asarray(cache["gamma_raw"], dtype=np.float64)
    dt_raw = np.asarray(cache["dt_raw"], dtype=np.float64)
    eta_raw = np.asarray(cache["eta_err_raw"], dtype=np.float64)
    lam_raw = np.asarray(cache["lam_raw"], dtype=np.float64)
    kappa_raw = np.asarray(cache["kappa_raw"], dtype=np.float64)

    def _local_softplus(z: np.ndarray) -> np.ndarray:
        return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)

    def _local_sigmoid(z: np.ndarray) -> np.ndarray:
        return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    def _force(q: np.ndarray, om: np.ndarray, lm: np.ndarray, kp: np.ndarray):
        q2 = q * q
        denom = 1.0 + kp * q2
        inv_d = 1.0 / denom
        inv_d2 = inv_d * inv_d
        inv_d3 = inv_d2 * inv_d
        f = -(om * om) * q - 0.5 * lm * q * q2 * (inv_d + inv_d2)
        df_dq = -(om * om) - lm * q2 * inv_d3 * (3.0 + 1.5 * kp * q2 + 0.5 * kp * kp * q2 * q2)
        return f, df_dq, inv_d

    om_sig = _local_sigmoid(omega_raw)
    ga_sig = _local_sigmoid(gamma_raw)
    dt_sig = _local_sigmoid(dt_raw)
    et_sig = _local_sigmoid(eta_raw)
    lm_sig = _local_sigmoid(lam_raw)
    kp_sig = _local_sigmoid(kappa_raw)

    om = _local_softplus(omega_raw) + eff_eps
    ga = ga_sig
    dt0 = dt_sig
    et = _local_softplus(eta_raw) + eff_eps
    lm = _local_softplus(lam_raw) + eff_eps
    kp = _local_softplus(kappa_raw) + eff_eps
    om2 = om * om
    c_damp = 1.0 - 0.5 * ga

    # Record full uncheckpointed O(L * D) trajectory tape (no segmentation / recomputation).
    q_hist = np.zeros((B, L + 1, Dh), dtype=np.float64)
    p_hist = np.zeros((B, L + 1, Dh), dtype=np.float64)
    p_half_hist = np.zeros((B, L, Dh), dtype=np.float64)
    e_loc_hist = np.zeros((B, L, Dh), dtype=np.float64)
    r_dt_hist = np.zeros((B, L, Dh), dtype=np.float64)
    dt_hist = np.zeros((B, L, Dh), dtype=np.float64)
    f_prev_hist = np.zeros((B, L, Dh), dtype=np.float64)
    f_next_hist = np.zeros((B, L, Dh), dtype=np.float64)
    df_prev_hist = np.zeros((B, L, Dh), dtype=np.float64)
    df_next_hist = np.zeros((B, L, Dh), dtype=np.float64)
    s_prev_hist = np.zeros((B, L, Dh), dtype=np.float64)
    s_next_hist = np.zeros((B, L, Dh), dtype=np.float64)

    for t in range(L):
        qp = q_hist[:, t, :]
        pp = p_hist[:, t, :]
        ut = u[:, t, :]
        vt = v[:, t, :]

        e_loc = ut * ut + vt * vt + om2 * qp * qp + pp * pp
        r_dt = 1.0 / np.sqrt(1.0 + et * e_loc)
        dt_t = dt0 * r_dt

        fp, dfp, sp = _force(qp, om, lm, kp)
        ph = c_damp * pp + 0.5 * dt_t * fp + 0.5 * vt
        qn = qp + dt_t * ph + ut
        fn, dfn, sn = _force(qn, om, lm, kp)
        pn = c_damp * ph + 0.5 * dt_t * fn + 0.5 * vt

        e_loc_hist[:, t, :] = e_loc
        r_dt_hist[:, t, :] = r_dt
        dt_hist[:, t, :] = dt_t
        f_prev_hist[:, t, :] = fp
        f_next_hist[:, t, :] = fn
        df_prev_hist[:, t, :] = dfp
        df_next_hist[:, t, :] = dfn
        s_prev_hist[:, t, :] = sp
        s_next_hist[:, t, :] = sn
        p_half_hist[:, t, :] = ph
        q_hist[:, t + 1, :] = qn
        p_hist[:, t + 1, :] = pn

    du = np.zeros((B, L, Dh), dtype=np.float64)
    dv = np.zeros((B, L, Dh), dtype=np.float64)
    g_om = np.zeros(Dh, dtype=np.float64)
    g_ga = np.zeros(Dh, dtype=np.float64)
    g_dt0 = np.zeros(Dh, dtype=np.float64)
    g_et = np.zeros(Dh, dtype=np.float64)
    g_lm = np.zeros(Dh, dtype=np.float64)
    g_kp = np.zeros(Dh, dtype=np.float64)

    adj_q = np.zeros((B, Dh), dtype=np.float64)
    adj_p = np.zeros((B, Dh), dtype=np.float64)

    for t in range(L - 1, -1, -1):
        qp = q_hist[:, t, :]
        pp = p_hist[:, t, :]
        ph = p_half_hist[:, t, :]
        qn = q_hist[:, t + 1, :]
        pn = p_hist[:, t + 1, :]
        ut = u[:, t, :]
        vt = v[:, t, :]
        e_loc = e_loc_hist[:, t, :]
        r_dt = r_dt_hist[:, t, :]
        dt_t = dt_hist[:, t, :]
        fp = f_prev_hist[:, t, :]
        fn = f_next_hist[:, t, :]
        dfp = df_prev_hist[:, t, :]
        dfn = df_next_hist[:, t, :]
        sp = s_prev_hist[:, t, :]
        sn = s_next_hist[:, t, :]

        # Readout adjoint: yq = env * pn, yp = -env * om * qn
        qn2 = qn * qn
        e_ham = 0.5 * (pn * pn + om2 * qn2) + 0.25 * lm * (qn2 * qn2) * sn
        inv_ham = 1.0 / (1.0 + kp * e_ham)
        env = np.sqrt(inv_ham)
        d_env = dyq[:, t, :] * pn - dyp[:, t, :] * om * qn
        d_eham = -0.5 * kp * env * inv_ham * d_env

        g_kp += np.sum(-0.5 * e_ham * env * inv_ham * d_env + d_eham * (-0.25 * lm * qn2 * qn2 * qn2 * sn * sn), axis=0)
        g_lm += np.sum(d_eham * (0.25 * qn2 * qn2 * sn), axis=0)
        g_om += np.sum(-env * qn * dyp[:, t, :] + d_eham * om * qn2, axis=0)

        adj_p = adj_p + env * dyq[:, t, :] + d_eham * pn
        adj_q = adj_q - env * om * dyp[:, t, :] + d_eham * (-fn)

        # Kick 2 adjoint: pn = c_damp * ph + 0.5 * dt_t * fn + 0.5 * vt
        d_fn = 0.5 * dt_t * adj_p
        d_dt = 0.5 * fn * adj_p
        g_ga += np.sum(-0.5 * ph * adj_p, axis=0)
        d_ph = c_damp * adj_p
        dv[:, t, :] += 0.5 * adj_p

        g_om += np.sum(d_fn * (-2.0 * om * qn), axis=0)
        g_lm += np.sum(d_fn * (-0.5 * qn * qn2 * (sn + sn * sn)), axis=0)
        g_kp += np.sum(d_fn * (0.5 * lm * qn * qn2 * qn2 * sn * sn * sn * (3.0 + kp * qn2)), axis=0)
        adj_q = adj_q + d_fn * dfn

        # Drift adjoint: qn = qp + dt_t * ph + ut
        d_ph = d_ph + dt_t * adj_q
        d_dt = d_dt + ph * adj_q
        du[:, t, :] += adj_q
        adj_qp = adj_q.copy()

        # Kick 1 adjoint: ph = c_damp * pp + 0.5 * dt_t * fp + 0.5 * vt
        d_fp = 0.5 * dt_t * d_ph
        d_dt = d_dt + 0.5 * fp * d_ph
        g_ga += np.sum(-0.5 * pp * d_ph, axis=0)
        adj_pp = c_damp * d_ph
        dv[:, t, :] += 0.5 * d_ph

        qp2 = qp * qp
        g_om += np.sum(d_fp * (-2.0 * om * qp), axis=0)
        g_lm += np.sum(d_fp * (-0.5 * qp * qp2 * (sp + sp * sp)), axis=0)
        g_kp += np.sum(d_fp * (0.5 * lm * qp * qp2 * qp2 * sp * sp * sp * (3.0 + kp * qp2)), axis=0)
        adj_qp = adj_qp + d_fp * dfp

        # Step-size controller adjoint: dt_t = dt0 * (1 + et * e_loc)^(-1/2)
        r_dt3 = r_dt * r_dt * r_dt
        g_dt0 += np.sum(d_dt * r_dt, axis=0)
        g_et += np.sum(d_dt * (-0.5 * dt0 * e_loc * r_dt3), axis=0)
        d_eloc = d_dt * (-0.5 * dt0 * et * r_dt3)

        g_om += np.sum(d_eloc * (2.0 * om * qp2), axis=0)
        du[:, t, :] += 2.0 * ut * d_eloc
        dv[:, t, :] += 2.0 * vt * d_eloc
        adj_q = adj_qp + 2.0 * om2 * qp * d_eloc
        adj_p = adj_pp + 2.0 * pp * d_eloc

    return (
        np.concatenate([du, dv], axis=-1),
        g_om * om_sig,
        g_ga * ga_sig * (1.0 - ga_sig),
        g_dt0 * dt_sig * (1.0 - dt_sig),
        g_et * et_sig,
        g_lm * lm_sig,
        g_kp * kp_sig,
    )


# ==============================================================================
# 3. Operator II: AdaptiveCrankNicolsonIMEX2DOp (局部刚度自适应 Crank-Nicolson 2D 算子)
# ==============================================================================
def _infer_2d_grid_shape(L: int) -> Tuple[int, int]:
    if L <= 0:
        raise ValueError(f"Sequence length must be positive, got {L}")
    hs = int(math.isqrt(L))
    while hs > 1 and (L % hs != 0):
        hs -= 1
    return hs, L // hs


def _neighbor_diffusion_2d_stencil(field_2d: np.ndarray) -> np.ndarray:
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


def adaptive_crank_nicolson_2d_forward_numpy(
    x: np.ndarray,
    du_raw: np.ndarray,
    dv_raw: np.ndarray,
    dt_raw: np.ndarray,
    mu_imp_raw: np.ndarray,
    eta_stiff_raw: np.ndarray,
    eps_raw: np.ndarray,
    b_raw: np.ndarray,
    kappa_raw: np.ndarray,
    grid_shape: Optional[Tuple[int, int]] = None,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    x64 = np.asarray(x, dtype=np.float64)
    B, L, D = x64.shape
    Dr = D // 2
    Hs, Ws = _resolve_2d_grid_shape(L, grid_shape)

    u_grid = x64[:, :, :Dr].reshape(B, Hs, Ws, Dr)
    v_grid = x64[:, :, Dr:].reshape(B, Hs, Ws, Dr)

    du_raw64 = np.asarray(du_raw, dtype=np.float64)
    dv_raw64 = np.asarray(dv_raw, dtype=np.float64)
    dt_raw64 = np.asarray(dt_raw, dtype=np.float64)
    mu_raw64 = np.asarray(mu_imp_raw, dtype=np.float64)
    eta_raw64 = np.asarray(eta_stiff_raw, dtype=np.float64)
    eps_raw64 = np.asarray(eps_raw, dtype=np.float64)
    b_raw64 = np.asarray(b_raw, dtype=np.float64)
    kappa_raw64 = np.asarray(kappa_raw, dtype=np.float64)

    du_eff = 0.25 * sigmoid_np(du_raw64)
    dv_eff = 0.25 * sigmoid_np(dv_raw64)
    dt_eff = sigmoid_np(dt_raw64)
    mu_eff = softplus_pos_np(mu_raw64, eps=eps_zpe)
    eta_stiff = softplus_pos_np(eta_raw64, eps=eps_zpe)
    eps_eff = sigmoid_np(eps_raw64)
    b_eff = softplus_pos_np(b_raw64, eps=eps_zpe)
    kappa_eff = softplus_pos_np(kappa_raw64, eps=eps_zpe)

    energy_uv = u_grid * u_grid + v_grid * v_grid
    stiff_factor = 1.0 + eta_stiff * energy_uv
    r_cn = 1.0 / (1.0 + 0.5 * dt_eff * mu_eff * stiff_factor)
    eff_step = dt_eff * r_cn

    nb_u = _neighbor_diffusion_2d_stencil(u_grid)
    nb_v = _neighbor_diffusion_2d_stencil(v_grid)

    s_react = 1.0 / (1.0 + kappa_eff * energy_uv)
    react_u_raw = -v_grid - (u_grid * u_grid * u_grid) / 3.0
    react_v_raw = u_grid - b_eff * (v_grid * v_grid * v_grid) / 3.0

    rate_u = du_eff * nb_u + s_react * react_u_raw
    rate_v = dv_eff * nb_v + eps_eff * s_react * react_v_raw

    yu_grid = eff_step * rate_u
    yv_grid = eff_step * rate_v

    y = np.concatenate([yu_grid.reshape(B, L, Dr), yv_grid.reshape(B, L, Dr)], axis=-1)
    cache = {
        "u_grid": u_grid,
        "v_grid": v_grid,
        "nb_u": nb_u,
        "nb_v": nb_v,
        "energy_uv": energy_uv,
        "stiff_factor": stiff_factor,
        "r_cn": r_cn,
        "eff_step": eff_step,
        "s_react": s_react,
        "react_u_raw": react_u_raw,
        "react_v_raw": react_v_raw,
        "rate_u": rate_u,
        "rate_v": rate_v,
        "du_raw": du_raw64,
        "dv_raw": dv_raw64,
        "dt_raw": dt_raw64,
        "mu_raw": mu_raw64,
        "eta_raw": eta_raw64,
        "eps_raw": eps_raw64,
        "b_raw": b_raw64,
        "kappa_raw": kappa_raw64,
        "du_eff": du_eff,
        "dv_eff": dv_eff,
        "dt_eff": dt_eff,
        "mu_eff": mu_eff,
        "eta_stiff": eta_stiff,
        "eps_eff": eps_eff,
        "b_eff": b_eff,
        "kappa_eff": kappa_eff,
    }
    return y, cache


def adaptive_crank_nicolson_2d_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, Any],
) -> Tuple[np.ndarray, ...]:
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
    stiff_factor = cache["stiff_factor"]
    r_cn = cache["r_cn"]
    eff_step = cache["eff_step"]
    s_react = cache["s_react"]
    react_u_raw = cache["react_u_raw"]
    react_v_raw = cache["react_v_raw"]
    rate_u = cache["rate_u"]
    rate_v = cache["rate_v"]

    du_eff = cache["du_eff"]
    dv_eff = cache["dv_eff"]
    dt_eff = cache["dt_eff"]
    mu_eff = cache["mu_eff"]
    eta_stiff = cache["eta_stiff"]
    eps_eff = cache["eps_eff"]
    b_eff = cache["b_eff"]
    kappa_eff = cache["kappa_eff"]

    reduce_axes = (0, 1, 2)
    g_eff_step = dyu * rate_u + dyv * rate_v
    r_cn_sq = r_cn * r_cn

    d_dt_eff = np.sum(g_eff_step * r_cn_sq, axis=reduce_axes)
    g_denom = -g_eff_step * dt_eff * r_cn_sq
    d_mu_eff = np.sum(g_denom * 0.5 * dt_eff * stiff_factor, axis=reduce_axes)
    d_eta_stiff = np.sum(g_denom * 0.5 * dt_eff * mu_eff * energy_uv, axis=reduce_axes)
    g_energy_stiff = g_denom * 0.5 * dt_eff * mu_eff * eta_stiff

    g_rate_u = dyu * eff_step
    g_rate_v = dyv * eff_step

    d_du_eff = np.sum(g_rate_u * nb_u, axis=reduce_axes)
    d_dv_eff = np.sum(g_rate_v * nb_v, axis=reduce_axes)
    d_eps_eff = np.sum(g_rate_v * s_react * react_v_raw, axis=reduce_axes)
    d_b_eff = np.sum(g_rate_v * eps_eff * s_react * (-(v_grid * v_grid * v_grid) / 3.0), axis=reduce_axes)

    g_s_react = g_rate_u * react_u_raw + g_rate_v * eps_eff * react_v_raw
    s_sq = s_react * s_react
    d_kappa_eff = np.sum(-g_s_react * energy_uv * s_sq, axis=reduce_axes)
    g_energy_uv = -g_s_react * kappa_eff * s_sq + g_energy_stiff

    g_ru = g_rate_u * s_react
    g_rv = g_rate_v * eps_eff * s_react

    g_nb_u = _neighbor_diffusion_2d_stencil(g_rate_u * du_eff)
    g_nb_v = _neighbor_diffusion_2d_stencil(g_rate_v * dv_eff)

    du_grid = g_nb_u + g_ru * (-u_grid * u_grid) + g_rv + 2.0 * u_grid * g_energy_uv
    dv_grid = g_nb_v - g_ru - g_rv * b_eff * (v_grid * v_grid) + 2.0 * v_grid * g_energy_uv

    dx = np.concatenate([du_grid.reshape(B, L, Dr), dv_grid.reshape(B, L, Dr)], axis=-1)
    return (
        dx,
        d_du_eff * 0.25 * d_sigmoid_np(cache["du_raw"]),
        d_dv_eff * 0.25 * d_sigmoid_np(cache["dv_raw"]),
        d_dt_eff * d_sigmoid_np(cache["dt_raw"]),
        d_mu_eff * d_softplus_np(cache["mu_raw"]),
        d_eta_stiff * d_softplus_np(cache["eta_raw"]),
        d_eps_eff * d_sigmoid_np(cache["eps_raw"]),
        d_b_eff * d_softplus_np(cache["b_raw"]),
        d_kappa_eff * d_softplus_np(cache["kappa_raw"]),
    )


# ==============================================================================
# 4. Operator III: AdaptiveEmbeddedRK21ZPEWaveOp (嵌入式 RK2(1) 截断误差自适应算子)
# ==============================================================================
def _zpe_slope_and_jacobians(
    state: np.ndarray,
    omega_d: np.ndarray,
    m_gap: np.ndarray,
    alpha_eff: np.ndarray,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    e_vac = state * state + omega_d * omega_d + eps_zpe
    inv_evac = 1.0 / e_vac
    inv_sqrt_evac = np.sqrt(inv_evac)
    g_schw = np.exp(-(m_gap * m_gap) * inv_evac)
    amp = state * (1.0 + alpha_eff * omega_d * inv_sqrt_evac)
    k_val = g_schw * amp

    df_devac = g_schw * (
        amp * (m_gap * m_gap) * (inv_evac * inv_evac)
        - 0.5 * alpha_eff * omega_d * state * inv_sqrt_evac * inv_evac
    )
    dk_dstate = g_schw * (1.0 + alpha_eff * omega_d * inv_sqrt_evac) + 2.0 * state * df_devac
    dk_domega = g_schw * alpha_eff * state * inv_sqrt_evac + 2.0 * omega_d * df_devac
    dk_dmgap = amp * (-g_schw * 2.0 * m_gap * inv_evac)
    dk_dalpha = g_schw * omega_d * state * inv_sqrt_evac
    return k_val, dk_dstate, dk_domega, dk_dmgap, dk_dalpha


def adaptive_rk21_zpe_wave_forward_numpy(
    x: np.ndarray,
    omega_raw: np.ndarray,
    m_gap_raw: np.ndarray,
    alpha_raw: np.ndarray,
    h_rk_raw: np.ndarray,
    beta_tol_raw: np.ndarray,
    eps_zpe: float = EPS_ZPE,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    x64 = np.asarray(x, dtype=np.float64)
    omega_raw64 = np.asarray(omega_raw, dtype=np.float64)
    m_raw64 = np.asarray(m_gap_raw, dtype=np.float64)
    alpha_raw64 = np.asarray(alpha_raw, dtype=np.float64)
    h_raw64 = np.asarray(h_rk_raw, dtype=np.float64)
    beta_raw64 = np.asarray(beta_tol_raw, dtype=np.float64)

    omega_d = softplus_pos_np(omega_raw64, eps=eps_zpe)
    m_gap = softplus_pos_np(m_raw64, eps=eps_zpe)
    alpha_eff = sigmoid_np(alpha_raw64)
    h_rk = sigmoid_np(h_raw64)
    beta_tol = softplus_pos_np(beta_raw64, eps=eps_zpe)

    k1, dk1_dx, dk1_dom, dk1_dmg, dk1_dal = _zpe_slope_and_jacobians(
        x64, omega_d, m_gap, alpha_eff, eps_zpe=eps_zpe
    )
    x_mid = x64 + 0.5 * h_rk * k1
    k2, dk2_dxmid, dk2_dom, dk2_dmg, dk2_dal = _zpe_slope_and_jacobians(
        x_mid, omega_d, m_gap, alpha_eff, eps_zpe=eps_zpe
    )

    delta = k2 - k1
    w_adapt = 1.0 / np.sqrt(1.0 + beta_tol * (delta * delta))
    y = h_rk * (k1 + w_adapt * delta)

    cache = {
        "omega_raw": omega_raw64,
        "m_gap_raw": m_raw64,
        "alpha_raw": alpha_raw64,
        "h_rk_raw": h_raw64,
        "beta_tol_raw": beta_raw64,
        "h_rk": h_rk,
        "beta_tol": beta_tol,
        "k1": k1,
        "k2": k2,
        "delta": delta,
        "w_adapt": w_adapt,
        "dk1_dx": dk1_dx,
        "dk1_dom": dk1_dom,
        "dk1_dmg": dk1_dmg,
        "dk1_dal": dk1_dal,
        "dk2_dxmid": dk2_dxmid,
        "dk2_dom": dk2_dom,
        "dk2_dmg": dk2_dmg,
        "dk2_dal": dk2_dal,
    }
    return y, cache


def adaptive_rk21_zpe_wave_backward_numpy(
    dy: np.ndarray,
    cache: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dy64 = np.asarray(dy, dtype=np.float64)
    h_rk = cache["h_rk"]
    k1 = cache["k1"]
    delta = cache["delta"]
    w = cache["w_adapt"]
    w_cubed = w * w * w

    dk1_dx = cache["dk1_dx"]
    dk1_dom = cache["dk1_dom"]
    dk1_dmg = cache["dk1_dmg"]
    dk1_dal = cache["dk1_dal"]

    dk2_dxmid = cache["dk2_dxmid"]
    dk2_dom = cache["dk2_dom"]
    dk2_dmg = cache["dk2_dmg"]
    dk2_dal = cache["dk2_dal"]

    g_k2 = dy64 * h_rk * w_cubed
    g_k1_direct = dy64 * h_rk * (1.0 - w_cubed)

    g_xmid = g_k2 * dk2_dxmid
    g_k1 = g_k1_direct + g_xmid * 0.5 * h_rk

    dx = g_xmid + g_k1 * dk1_dx
    reduce_axes = tuple(range(dy64.ndim - 1))

    d_h_rk = np.sum(dy64 * (k1 + w * delta) + g_xmid * 0.5 * k1, axis=reduce_axes)
    d_beta_tol = np.sum(dy64 * h_rk * (-0.5 * (delta * delta * delta) * w_cubed), axis=reduce_axes)
    d_omega_d = np.sum(g_k2 * dk2_dom + g_k1 * dk1_dom, axis=reduce_axes)
    d_m_gap = np.sum(g_k2 * dk2_dmg + g_k1 * dk1_dmg, axis=reduce_axes)
    d_alpha_eff = np.sum(g_k2 * dk2_dal + g_k1 * dk1_dal, axis=reduce_axes)

    return (
        dx,
        d_omega_d * d_softplus_np(cache["omega_raw"]),
        d_m_gap * d_softplus_np(cache["m_gap_raw"]),
        d_alpha_eff * d_sigmoid_np(cache["alpha_raw"]),
        d_h_rk * d_sigmoid_np(cache["h_rk_raw"]),
        d_beta_tol * d_softplus_np(cache["beta_tol_raw"]),
    )


# ==============================================================================
# 5. Operator IV: AdaptiveDBIGaugeMembraneOp (DBI 相对论膜应力与规范磁通算子)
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

    y = np.concatenate([d_dbi * m1, d_dbi * m2], axis=-1)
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

    tau_eff = cache["tau_eff"]
    beta_eff = cache["beta_eff"]
    chi_eff = cache["chi_eff"]
    a_gauge = cache["a_gauge"]

    g_dbi = dy1 * m1 + dy2 * m2
    g_m1 = dy1 * d_dbi
    g_m2 = dy2 * d_dbi

    g_rad = -0.5 * (d_dbi / rad) * g_dbi
    reduce_axes = (0, 1)

    d_tau_eff = np.sum(g_rad * 2.0 * tau_eff * e_stretch - g_m1 * d1 + g_m2 * d2, axis=reduce_axes)
    d_beta_eff = np.sum(g_rad * 2.0 * beta_eff * (f_flux * f_flux), axis=reduce_axes)
    d_chi_eff = np.sum(g_m1 * f_flux * x2 - g_m2 * f_flux * x1, axis=reduce_axes)

    g_estretch = g_rad * (tau_eff * tau_eff)
    g_fflux = g_rad * 2.0 * (beta_eff * beta_eff) * f_flux + g_m1 * chi_eff * x2 - g_m2 * chi_eff * x1

    g_d1 = -g_m1 * tau_eff + g_estretch * 2.0 * d1
    g_d2 = g_m2 * tau_eff + g_estretch * 2.0 * d2

    d_mu_mem = np.sum(-g_d1 + g_d2, axis=reduce_axes)
    d_a_gauge = np.sum(g_fflux * (x1 - x2), axis=reduce_axes)

    dx1 = g_d1 - g_m2 * chi_eff * f_flux + g_fflux * (x2 + a_gauge)
    dx2 = g_d2 + g_m1 * chi_eff * f_flux + g_fflux * (x1 - a_gauge)

    dx = np.concatenate([dx1, dx2], axis=-1)
    return (
        dx,
        d_tau_eff * d_softplus_np(cache["tau_raw"]),
        d_beta_eff * d_softplus_np(cache["beta_raw"]),
        d_chi_eff * d_sigmoid_np(cache["chi_raw"]),
        d_mu_mem,
        d_a_gauge,
    )


# ==============================================================================
# 5B. PyTorch Custom Autograd Functions (All 8 Triton Kernels Wired) & nn.Modules
# ==============================================================================
if HAS_TORCH:

    def _numpy_input(tensor: torch.Tensor) -> np.ndarray:
        """NumPy 不直接接收 BF16，先升为 FP32，并拷贝以避免与调用方共享存储。"""
        value = tensor.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        return value.numpy().copy()

    def _validate_param_widths(expected: int, **params: torch.Tensor) -> None:
        for name, tensor in params.items():
            if tensor.ndim != 1 or tensor.shape[0] != expected:
                raise ValueError(
                    f"Parameter '{name}' must have shape ({expected},), got {tuple(tensor.shape)}."
                )

    def _ac_acc_cfg(dtype: "torch.dtype"):
        is_fp64 = bool(dtype == torch.float64)
        acc_dtype = torch.float64 if is_fp64 else torch.float32
        tl_acc = tl.float64 if is_fp64 else tl.float32
        return is_fp64, acc_dtype, tl_acc

    class CheckpointedAdaptiveStormerVerletAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            omega_raw: torch.Tensor,
            gamma_raw: torch.Tensor,
            dt_raw: torch.Tensor,
            eta_err_raw: torch.Tensor,
            lam_raw: torch.Tensor,
            kappa_raw: torch.Tensor,
            seg_len: Optional[int] = None,
            eps_zpe: float = EPS_ZPE,
        ) -> torch.Tensor:
            B, L, D = x.shape
            if D % 2 != 0:
                raise ValueError(f"Channel dimension D={D} must be even.")
            Dh = D // 2
            _validate_param_widths(
                Dh,
                omega_raw=omega_raw,
                gamma_raw=gamma_raw,
                dt_raw=dt_raw,
                eta_err_raw=eta_err_raw,
                lam_raw=lam_raw,
                kappa_raw=kappa_raw,
            )
            if seg_len is not None and int(seg_len) <= 0:
                raise ValueError(f"seg_len must be positive, got {seg_len}")
            eff_seg = max(1, int(math.ceil(math.sqrt(L)))) if seg_len is None else int(seg_len)
            num_segs = triton.cdiv(L, eff_seg) if L > 0 else 0
            ctx.seg_len = eff_seg
            ctx.num_segs = num_segs
            ctx.eps_zpe = float(eps_zpe)

            if x.is_cuda and HAS_TRITON and B > 0 and L > 0:
                x_c = x.contiguous()
                om_c = omega_raw.contiguous()
                ga_c = gamma_raw.contiguous()
                dt_c = dt_raw.contiguous()
                et_c = eta_err_raw.contiguous()
                la_c = lam_raw.contiguous()
                ka_c = kappa_raw.contiguous()
                is_fp64, acc_dtype, tl_acc = _ac_acc_cfg(x_c.dtype)

                y = torch.empty_like(x_c)
                q_ckpt = torch.empty((B, num_segs, Dh), device=x_c.device, dtype=acc_dtype)
                p_ckpt = torch.empty((B, num_segs, Dh), device=x_c.device, dtype=acc_dtype)
                block_dh = min(128, max(16, triton.next_power_of_2(Dh)))
                grid = (B, triton.cdiv(Dh, block_dh))
                checkpointed_adaptive_verlet_fwd_kernel[grid](
                    x_c, x_c[:, :, Dh:],
                    om_c, ga_c, dt_c, et_c, la_c, ka_c,
                    q_ckpt, p_ckpt,
                    y, y[:, :, Dh:],
                    x_c.stride(0), x_c.stride(1), x_c.stride(2),
                    q_ckpt.stride(0), q_ckpt.stride(1), q_ckpt.stride(2),
                    L, eff_seg, Dh,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_DH=block_dh,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(x_c, q_ckpt, p_ckpt, om_c, ga_c, dt_c, et_c, la_c, ka_c)
                ctx.used_triton = True
                return y

            y_np, cache = checkpointed_adaptive_verlet_forward_numpy(
                _numpy_input(x),
                _numpy_input(omega_raw),
                _numpy_input(gamma_raw),
                _numpy_input(dt_raw),
                _numpy_input(eta_err_raw),
                _numpy_input(lam_raw),
                _numpy_input(kappa_raw),
                seg_len=eff_seg,
                eps_zpe=ctx.eps_zpe,
            )
            ctx.cache = cache
            ctx.used_triton = False
            ctx.device = x.device
            ctx.dtype = x.dtype
            ctx.param_dtypes = (omega_raw.dtype, gamma_raw.dtype, dt_raw.dtype, eta_err_raw.dtype, lam_raw.dtype, kappa_raw.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_c, q_ckpt, p_ckpt, om_c, ga_c, dt_c, et_c, la_c, ka_c = ctx.saved_tensors
                B, L, D = x_c.shape
                Dh = D // 2
                dy_c = dy.to(x_c.dtype).contiguous()
                is_fp64, acc_dtype, tl_acc = _ac_acc_cfg(x_c.dtype)

                dx = torch.empty_like(x_c)
                q_work = torch.empty((B, ctx.seg_len, Dh), device=x_c.device, dtype=acc_dtype)
                p_work = torch.empty((B, ctx.seg_len, Dh), device=x_c.device, dtype=acc_dtype)
                d_om_p = torch.empty((B, Dh), device=x_c.device, dtype=acc_dtype)
                d_ga_p = torch.empty((B, Dh), device=x_c.device, dtype=acc_dtype)
                d_dt_p = torch.empty((B, Dh), device=x_c.device, dtype=acc_dtype)
                d_et_p = torch.empty((B, Dh), device=x_c.device, dtype=acc_dtype)
                d_la_p = torch.empty((B, Dh), device=x_c.device, dtype=acc_dtype)
                d_ka_p = torch.empty((B, Dh), device=x_c.device, dtype=acc_dtype)

                block_dh = min(128, max(16, triton.next_power_of_2(Dh)))
                grid = (B, triton.cdiv(Dh, block_dh))
                checkpointed_adaptive_verlet_adjoint_bwd_kernel[grid](
                    x_c, x_c[:, :, Dh:],
                    q_ckpt, p_ckpt,
                    q_work, p_work,
                    dy_c, dy_c[:, :, Dh:],
                    om_c, ga_c, dt_c, et_c, la_c, ka_c,
                    dx, dx[:, :, Dh:],
                    d_om_p, d_ga_p, d_dt_p, d_et_p, d_la_p, d_ka_p,
                    x_c.stride(0), x_c.stride(1), x_c.stride(2),
                    q_ckpt.stride(0), q_ckpt.stride(1), q_ckpt.stride(2),
                    q_work.stride(0), q_work.stride(1), q_work.stride(2),
                    L, ctx.seg_len, ctx.num_segs, Dh,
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
                    d_et_p.sum(dim=0).to(et_c.dtype),
                    d_la_p.sum(dim=0).to(la_c.dtype),
                    d_ka_p.sum(dim=0).to(ka_c.dtype),
                    None,
                    None,
                )

            dx_np, d_om, d_ga, d_dt, d_et, d_la, d_ka = checkpointed_adaptive_verlet_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            pd = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_om).to(device=dev, dtype=pd[0]),
                torch.from_numpy(d_ga).to(device=dev, dtype=pd[1]),
                torch.from_numpy(d_dt).to(device=dev, dtype=pd[2]),
                torch.from_numpy(d_et).to(device=dev, dtype=pd[3]),
                torch.from_numpy(d_la).to(device=dev, dtype=pd[4]),
                torch.from_numpy(d_ka).to(device=dev, dtype=pd[5]),
                None,
                None,
            )


    class AdaptiveCrankNicolsonIMEX2DAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            du_raw: torch.Tensor,
            dv_raw: torch.Tensor,
            dt_raw: torch.Tensor,
            mu_imp_raw: torch.Tensor,
            eta_stiff_raw: torch.Tensor,
            eps_raw: torch.Tensor,
            b_raw: torch.Tensor,
            kappa_raw: torch.Tensor,
            eps_zpe: float = EPS_ZPE,
            grid_shape: Optional[Tuple[int, int]] = None,
        ) -> torch.Tensor:
            B, L, D = x.shape
            if D % 2 != 0:
                raise ValueError(f"Channel dimension D={D} must be even.")
            Dr = D // 2
            _validate_param_widths(
                Dr,
                du_raw=du_raw,
                dv_raw=dv_raw,
                dt_raw=dt_raw,
                mu_imp_raw=mu_imp_raw,
                eta_stiff_raw=eta_stiff_raw,
                eps_raw=eps_raw,
                b_raw=b_raw,
                kappa_raw=kappa_raw,
            )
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
                mu_c = mu_imp_raw.contiguous()
                et_c = eta_stiff_raw.contiguous()
                ep_c = eps_raw.contiguous()
                b_c = b_raw.contiguous()
                ka_c = kappa_raw.contiguous()
                is_fp64, _, tl_acc = _ac_acc_cfg(x_c.dtype)

                n_pix = B * Hs * Ws
                num_ctas = min(128, n_pix)
                block_dr = min(128, max(16, triton.next_power_of_2(Dr)))
                grid = (num_ctas, triton.cdiv(Dr, block_dr))
                adaptive_crank_nicolson_2d_fwd_kernel[grid](
                    x4, x4[:, :, :, Dr:],
                    du_c, dv_c, dt_c, mu_c, et_c, ep_c, b_c, ka_c,
                    y4, y4[:, :, :, Dr:],
                    x4.stride(0), x4.stride(1), x4.stride(2), x4.stride(3),
                    n_pix, Hs, Ws, Dr, num_ctas,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_DR=block_dr,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(x_c, du_c, dv_c, dt_c, mu_c, et_c, ep_c, b_c, ka_c)
                ctx.used_triton = True
                return y

            y_np, cache = adaptive_crank_nicolson_2d_forward_numpy(
                _numpy_input(x),
                _numpy_input(du_raw),
                _numpy_input(dv_raw),
                _numpy_input(dt_raw),
                _numpy_input(mu_imp_raw),
                _numpy_input(eta_stiff_raw),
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
            ctx.param_dtypes = (du_raw.dtype, dv_raw.dtype, dt_raw.dtype, mu_imp_raw.dtype, eta_stiff_raw.dtype, eps_raw.dtype, b_raw.dtype, kappa_raw.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_c, du_c, dv_c, dt_c, mu_c, et_c, ep_c, b_c, ka_c = ctx.saved_tensors
                B, L, D = x_c.shape
                Dr = D // 2
                Hs, Ws = ctx.Hs, ctx.Ws
                x4 = x_c.view(B, Hs, Ws, D)
                dy_c = dy.to(x_c.dtype).contiguous()
                dy4 = dy_c.view(B, Hs, Ws, D)
                dx = torch.empty_like(x_c)
                dx4 = dx.view(B, Hs, Ws, D)
                is_fp64, acc_dtype, tl_acc = _ac_acc_cfg(x_c.dtype)

                n_pix = B * Hs * Ws
                num_ctas = min(64, n_pix)
                block_dr = min(128, max(16, triton.next_power_of_2(Dr)))
                d_du_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_dv_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_dt_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_mu_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_et_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_ep_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_b_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)
                d_ka_p = torch.empty((num_ctas, Dr), device=x_c.device, dtype=acc_dtype)

                grid = (num_ctas, triton.cdiv(Dr, block_dr))
                adaptive_crank_nicolson_2d_bwd_kernel[grid](
                    x4, x4[:, :, :, Dr:],
                    dy4, dy4[:, :, :, Dr:],
                    du_c, dv_c, dt_c, mu_c, et_c, ep_c, b_c, ka_c,
                    dx4, dx4[:, :, :, Dr:],
                    d_du_p, d_dv_p, d_dt_p, d_mu_p, d_et_p, d_ep_p, d_b_p, d_ka_p,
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
                    d_mu_p.sum(dim=0).to(mu_c.dtype),
                    d_et_p.sum(dim=0).to(et_c.dtype),
                    d_ep_p.sum(dim=0).to(ep_c.dtype),
                    d_b_p.sum(dim=0).to(b_c.dtype),
                    d_ka_p.sum(dim=0).to(ka_c.dtype),
                    None,
                    None,
                )

            dx_np, d_du, d_dv, d_dt, d_mu, d_et, d_ep, d_b, d_ka = adaptive_crank_nicolson_2d_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            pd = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_du).to(device=dev, dtype=pd[0]),
                torch.from_numpy(d_dv).to(device=dev, dtype=pd[1]),
                torch.from_numpy(d_dt).to(device=dev, dtype=pd[2]),
                torch.from_numpy(d_mu).to(device=dev, dtype=pd[3]),
                torch.from_numpy(d_et).to(device=dev, dtype=pd[4]),
                torch.from_numpy(d_ep).to(device=dev, dtype=pd[5]),
                torch.from_numpy(d_b).to(device=dev, dtype=pd[6]),
                torch.from_numpy(d_ka).to(device=dev, dtype=pd[7]),
                None,
                None,
            )


    class AdaptiveEmbeddedRK21ZPEWaveAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            omega_raw: torch.Tensor,
            m_gap_raw: torch.Tensor,
            alpha_raw: torch.Tensor,
            h_rk_raw: torch.Tensor,
            beta_tol_raw: torch.Tensor,
            eps_zpe: float = EPS_ZPE,
        ) -> torch.Tensor:
            ctx.eps_zpe = float(eps_zpe)
            D = x.shape[-1]
            _validate_param_widths(
                D,
                omega_raw=omega_raw,
                m_gap_raw=m_gap_raw,
                alpha_raw=alpha_raw,
                h_rk_raw=h_rk_raw,
                beta_tol_raw=beta_tol_raw,
            )
            n_tokens = x.numel() // D if D > 0 else 0
            if x.is_cuda and HAS_TRITON and n_tokens > 0:
                x_c = x.contiguous()
                om_c = omega_raw.contiguous()
                mg_c = m_gap_raw.contiguous()
                al_c = alpha_raw.contiguous()
                hr_c = h_rk_raw.contiguous()
                bt_c = beta_tol_raw.contiguous()
                y = torch.empty_like(x_c)
                is_fp64, _, tl_acc = _ac_acc_cfg(x_c.dtype)
                block_d = min(128, max(16, triton.next_power_of_2(D)))
                block_m = 16 if is_fp64 else 32
                grid = (triton.cdiv(n_tokens, block_m), triton.cdiv(D, block_d))
                adaptive_rk21_zpe_wave_fwd_kernel[grid](
                    x_c, om_c, mg_c, al_c, hr_c, bt_c, y,
                    n_tokens, D, D, 1,
                    EPS_VAL=ctx.eps_zpe,
                    BLOCK_M=block_m,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(x_c, om_c, mg_c, al_c, hr_c, bt_c)
                ctx.used_triton = True
                return y

            y_np, cache = adaptive_rk21_zpe_wave_forward_numpy(
                _numpy_input(x),
                _numpy_input(omega_raw),
                _numpy_input(m_gap_raw),
                _numpy_input(alpha_raw),
                _numpy_input(h_rk_raw),
                _numpy_input(beta_tol_raw),
                eps_zpe=ctx.eps_zpe,
            )
            ctx.cache = cache
            ctx.used_triton = False
            ctx.device = x.device
            ctx.dtype = x.dtype
            ctx.param_dtypes = (omega_raw.dtype, m_gap_raw.dtype, alpha_raw.dtype, h_rk_raw.dtype, beta_tol_raw.dtype)
            return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_c, om_c, mg_c, al_c, hr_c, bt_c = ctx.saved_tensors
                D = x_c.shape[-1]
                n_tokens = x_c.numel() // D
                dy_c = dy.to(x_c.dtype).contiguous()
                is_fp64, acc_dtype, tl_acc = _ac_acc_cfg(x_c.dtype)
                block_d = min(128, max(16, triton.next_power_of_2(D)))
                block_m = 16 if is_fp64 else 32
                num_ctas = min(64, triton.cdiv(n_tokens, block_m))

                dx = torch.empty_like(x_c)
                d_om_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                d_mg_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                d_al_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                d_hr_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                d_bt_p = torch.empty((num_ctas, D), device=x_c.device, dtype=acc_dtype)
                grid = (num_ctas, triton.cdiv(D, block_d))
                adaptive_rk21_zpe_wave_bwd_kernel[grid](
                    x_c, dy_c, om_c, mg_c, al_c, hr_c, bt_c,
                    dx, d_om_p, d_mg_p, d_al_p, d_hr_p, d_bt_p,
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
                    d_hr_p.sum(dim=0).to(hr_c.dtype),
                    d_bt_p.sum(dim=0).to(bt_c.dtype),
                    None,
                )

            dx_np, d_om, d_mg, d_al, d_hr, d_bt = adaptive_rk21_zpe_wave_backward_numpy(
                _numpy_input(dy), ctx.cache
            )
            dev, dt = ctx.device, ctx.dtype
            pd = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_om).to(device=dev, dtype=pd[0]),
                torch.from_numpy(d_mg).to(device=dev, dtype=pd[1]),
                torch.from_numpy(d_al).to(device=dev, dtype=pd[2]),
                torch.from_numpy(d_hr).to(device=dev, dtype=pd[3]),
                torch.from_numpy(d_bt).to(device=dev, dtype=pd[4]),
                None,
            )


    class AdaptiveDBIGaugeMembraneAutogradFn(torch.autograd.Function):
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
                is_fp64, _, tl_acc = _ac_acc_cfg(x_c.dtype)

                block_dg = min(128, max(16, triton.next_power_of_2(Dg)))
                block_m = 16 if is_fp64 else 32
                grid = (triton.cdiv(n_tokens, block_m), triton.cdiv(Dg, block_dg))
                adaptive_dbi_gauge_membrane_fwd_kernel[grid](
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
                is_fp64, acc_dtype, tl_acc = _ac_acc_cfg(x_c.dtype)

                block_dg = min(128, max(16, triton.next_power_of_2(Dg)))
                block_m = 16 if is_fp64 else 32
                num_ctas = min(64, triton.cdiv(n_tokens, block_m))

                d_tau_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_bet_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_chi_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_mu_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)
                d_ag_p = torch.empty((num_ctas, Dg), device=x_c.device, dtype=acc_dtype)

                grid = (num_ctas, triton.cdiv(Dg, block_dg))
                adaptive_dbi_gauge_membrane_bwd_kernel[grid](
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
            pd = ctx.param_dtypes
            return (
                torch.from_numpy(dx_np).to(device=dev, dtype=dt),
                torch.from_numpy(d_tau).to(device=dev, dtype=pd[0]),
                torch.from_numpy(d_bet).to(device=dev, dtype=pd[1]),
                torch.from_numpy(d_chi).to(device=dev, dtype=pd[2]),
                torch.from_numpy(d_mu).to(device=dev, dtype=pd[3]),
                torch.from_numpy(d_ag).to(device=dev, dtype=pd[4]),
                None,
            )


    class CheckpointedAdaptiveStormerVerletModule(nn.Module):
        def __init__(self, d_model: int, eps_zpe: float = EPS_ZPE, seed: int = 101):
            super().__init__()
            self.d_model = d_model
            self.dh = d_model // 2
            self.eps_zpe = float(eps_zpe)
            rng = np.random.default_rng(seed)
            self.omega_raw = nn.Parameter(torch.from_numpy(rng.normal(0.35, 0.25, size=(self.dh,)).astype(np.float32)))
            self.gamma_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.3, 0.25, size=(self.dh,)).astype(np.float32)))
            self.dt_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.1, 0.25, size=(self.dh,)).astype(np.float32)))
            self.eta_err_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.2, 0.25, size=(self.dh,)).astype(np.float32)))
            self.lam_raw = nn.Parameter(torch.from_numpy(rng.normal(0.15, 0.25, size=(self.dh,)).astype(np.float32)))
            self.kappa_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.1, 0.25, size=(self.dh,)).astype(np.float32)))

        def forward(self, x: torch.Tensor, seg_len: Optional[int] = None) -> torch.Tensor:
            return CheckpointedAdaptiveStormerVerletAutogradFn.apply(
                x, self.omega_raw, self.gamma_raw, self.dt_raw, self.eta_err_raw, self.lam_raw, self.kappa_raw, seg_len, self.eps_zpe
            )


    class AdaptiveCrankNicolsonIMEX2DModule(nn.Module):
        def __init__(self, d_model: int, seed: int = 202):
            super().__init__()
            self.d_model = d_model
            self.dr = d_model // 2
            rng = np.random.default_rng(seed)
            self.du_raw = nn.Parameter(torch.from_numpy(rng.normal(0.45, 0.25, size=(self.dr,)).astype(np.float32)))
            self.dv_raw = nn.Parameter(torch.from_numpy(rng.normal(0.65, 0.25, size=(self.dr,)).astype(np.float32)))
            self.dt_raw = nn.Parameter(torch.from_numpy(rng.normal(0.95, 0.2, size=(self.dr,)).astype(np.float32)))
            self.mu_imp_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.30, 0.25, size=(self.dr,)).astype(np.float32)))
            self.eta_stiff_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.40, 0.25, size=(self.dr,)).astype(np.float32)))
            self.eps_raw = nn.Parameter(torch.from_numpy(rng.normal(0.65, 0.2, size=(self.dr,)).astype(np.float32)))
            self.b_raw = nn.Parameter(torch.from_numpy(rng.normal(0.40, 0.2, size=(self.dr,)).astype(np.float32)))
            self.kappa_raw = nn.Parameter(torch.from_numpy(rng.normal(0.05, 0.25, size=(self.dr,)).astype(np.float32)))

        def forward(
            self, x: torch.Tensor, grid_shape: Optional[Tuple[int, int]] = None
        ) -> torch.Tensor:
            return AdaptiveCrankNicolsonIMEX2DAutogradFn.apply(
                x, self.du_raw, self.dv_raw, self.dt_raw, self.mu_imp_raw, self.eta_stiff_raw, self.eps_raw, self.b_raw, self.kappa_raw, EPS_ZPE, grid_shape
            )


    class AdaptiveEmbeddedRK21ZPEWaveModule(nn.Module):
        def __init__(self, d_model: int, seed: int = 303):
            super().__init__()
            self.d_model = d_model
            rng = np.random.default_rng(seed)
            self.omega_raw = nn.Parameter(torch.from_numpy(rng.normal(0.25, 0.3, size=(d_model,)).astype(np.float32)))
            self.m_gap_raw = nn.Parameter(torch.from_numpy(rng.normal(-0.1, 0.3, size=(d_model,)).astype(np.float32)))
            self.alpha_raw = nn.Parameter(torch.from_numpy(rng.normal(0.2, 0.3, size=(d_model,)).astype(np.float32)))
            self.h_rk_raw = nn.Parameter(torch.from_numpy(rng.normal(0.35, 0.25, size=(d_model,)).astype(np.float32)))
            self.beta_tol_raw = nn.Parameter(torch.from_numpy(rng.normal(0.2, 0.25, size=(d_model,)).astype(np.float32)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return AdaptiveEmbeddedRK21ZPEWaveAutogradFn.apply(
                x, self.omega_raw, self.m_gap_raw, self.alpha_raw, self.h_rk_raw, self.beta_tol_raw, EPS_ZPE
            )


    class AdaptiveDBIGaugeMembraneModule(nn.Module):
        def __init__(self, d_model: int, seed: int = 404, eps_zpe: float = EPS_ZPE):
            super().__init__()
            self.eps_zpe = eps_zpe
            self.d_model = d_model
            self.dg = d_model // 2
            rng = np.random.default_rng(seed)
            self.tau_raw = nn.Parameter(torch.from_numpy(rng.normal(0.35, 0.25, size=(self.dg,)).astype(np.float32)))
            self.beta_raw = nn.Parameter(torch.from_numpy(rng.normal(0.25, 0.25, size=(self.dg,)).astype(np.float32)))
            self.chi_raw = nn.Parameter(torch.from_numpy(rng.normal(0.1, 0.25, size=(self.dg,)).astype(np.float32)))
            self.mu_mem = nn.Parameter(torch.from_numpy(rng.normal(0.2, 0.25, size=(self.dg,)).astype(np.float32)))
            self.a_gauge = nn.Parameter(torch.from_numpy(rng.normal(-0.25, 0.25, size=(self.dg,)).astype(np.float32)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return AdaptiveDBIGaugeMembraneAutogradFn.apply(
                x, self.tau_raw, self.beta_raw, self.chi_raw, self.mu_mem, self.a_gauge, self.eps_zpe
            )
else:
    class CheckpointedAdaptiveStormerVerletAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CheckpointedAdaptiveStormerVerletAutogradFn.")

    class AdaptiveCrankNicolsonIMEX2DAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate AdaptiveCrankNicolsonIMEX2DAutogradFn.")

    class AdaptiveEmbeddedRK21ZPEWaveAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate AdaptiveEmbeddedRK21ZPEWaveAutogradFn.")

    class AdaptiveDBIGaugeMembraneAutogradFn:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate AdaptiveDBIGaugeMembraneAutogradFn.")

    class CheckpointedAdaptiveStormerVerletModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CheckpointedAdaptiveStormerVerletModule.")

    class AdaptiveCrankNicolsonIMEX2DModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate AdaptiveCrankNicolsonIMEX2DModule.")

    class AdaptiveEmbeddedRK21ZPEWaveModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate AdaptiveEmbeddedRK21ZPEWaveModule.")

    class AdaptiveDBIGaugeMembraneModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate AdaptiveDBIGaugeMembraneModule.")


# ==============================================================================
# 6. Modular Operator Wrappers & Unified Layer
# ==============================================================================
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


def _snapshot_numpy_cache(cache: Dict[str, Any], share_input: bool = False) -> Dict[str, Any]:
    """Snapshot cache arrays; ``share_input`` keeps u/v storage shared with the caller."""
    return {
        k: (
            v
            if share_input and k in ("u", "v")
            else v.copy() if isinstance(v, np.ndarray) else v
        )
        for k, v in cache.items()
    }


class CheckpointedAdaptiveStormerVerletOp(_NumpyContexts):
    """O(sqrt(L) * D) Segment-Checkpointed & Step-Adaptive Störmer-Verlet Operator."""

    def __init__(self, d_model: int, seed: int = 101):
        self.d_model = d_model
        self.dh = d_model // 2
        rng = np.random.default_rng(seed)
        self.omega_raw = rng.normal(0.35, 0.25, size=(self.dh,)).astype(np.float64)
        self.gamma_raw = rng.normal(-0.3, 0.25, size=(self.dh,)).astype(np.float64)
        self.dt_raw = rng.normal(-0.1, 0.25, size=(self.dh,)).astype(np.float64)
        self.eta_err_raw = rng.normal(-0.2, 0.25, size=(self.dh,)).astype(np.float64)
        self.lam_raw = rng.normal(0.15, 0.25, size=(self.dh,)).astype(np.float64)
        self.kappa_raw = rng.normal(-0.1, 0.25, size=(self.dh,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "omega_raw": self.omega_raw,
            "gamma_raw": self.gamma_raw,
            "dt_raw": self.dt_raw,
            "eta_err_raw": self.eta_err_raw,
            "lam_raw": self.lam_raw,
            "kappa_raw": self.kappa_raw,
        }

    def to_torch(self, device: Optional[Any] = None, dtype: Optional[Any] = None) -> "CheckpointedAdaptiveStormerVerletModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = CheckpointedAdaptiveStormerVerletModule(self.d_model).to(dtype=dt)
        with torch.no_grad():
            mod.omega_raw.copy_(torch.from_numpy(self.omega_raw).to(dtype=dt))
            mod.gamma_raw.copy_(torch.from_numpy(self.gamma_raw).to(dtype=dt))
            mod.dt_raw.copy_(torch.from_numpy(self.dt_raw).to(dtype=dt))
            mod.eta_err_raw.copy_(torch.from_numpy(self.eta_err_raw).to(dtype=dt))
            mod.lam_raw.copy_(torch.from_numpy(self.lam_raw).to(dtype=dt))
            mod.kappa_raw.copy_(torch.from_numpy(self.kappa_raw).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(
        self,
        x: Any,
        seg_len: Optional[int] = None,
        share_input: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = checkpointed_adaptive_verlet_forward_numpy(
            x,
            self.omega_raw,
            self.gamma_raw,
            self.dt_raw,
            self.eta_err_raw,
            self.lam_raw,
            self.kappa_raw,
            seg_len=seg_len,
        )
        ctx = _snapshot_numpy_cache(cache, share_input=share_input)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any, seg_len: Optional[int] = None, share_input: bool = False) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            return CheckpointedAdaptiveStormerVerletAutogradFn.apply(
                x,
                torch.as_tensor(self.omega_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.gamma_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.dt_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.eta_err_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.lam_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.kappa_raw, device=x.device, dtype=x.dtype),
                seg_len,
                EPS_ZPE,
            )
        y, ctx = self.forward_with_context(x, seg_len=seg_len, share_input=share_input)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_om, d_gam, d_dt, d_eta, d_lam, d_kap = checkpointed_adaptive_verlet_backward_numpy(dy, cache)
        return dx, {
            "omega_raw": d_om,
            "gamma_raw": d_gam,
            "dt_raw": d_dt,
            "eta_err_raw": d_eta,
            "lam_raw": d_lam,
            "kappa_raw": d_kap,
        }


class AdaptiveCrankNicolsonIMEX2DOp(_NumpyContexts):
    """Stiffness-Adaptive Unconditionally A-Stable Crank-Nicolson 2D Operator."""

    def __init__(self, d_model: int, seed: int = 202):
        self.d_model = d_model
        self.dr = d_model // 2
        rng = np.random.default_rng(seed)
        self.du_raw = rng.normal(0.45, 0.25, size=(self.dr,)).astype(np.float64)
        self.dv_raw = rng.normal(0.65, 0.25, size=(self.dr,)).astype(np.float64)
        self.dt_raw = rng.normal(0.95, 0.2, size=(self.dr,)).astype(np.float64)
        self.mu_imp_raw = rng.normal(-0.30, 0.25, size=(self.dr,)).astype(np.float64)
        self.eta_stiff_raw = rng.normal(-0.40, 0.25, size=(self.dr,)).astype(np.float64)
        self.eps_raw = rng.normal(0.65, 0.2, size=(self.dr,)).astype(np.float64)
        self.b_raw = rng.normal(0.40, 0.2, size=(self.dr,)).astype(np.float64)
        self.kappa_raw = rng.normal(0.05, 0.25, size=(self.dr,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "du_raw": self.du_raw,
            "dv_raw": self.dv_raw,
            "dt_raw": self.dt_raw,
            "mu_imp_raw": self.mu_imp_raw,
            "eta_stiff_raw": self.eta_stiff_raw,
            "eps_raw": self.eps_raw,
            "b_raw": self.b_raw,
            "kappa_raw": self.kappa_raw,
        }

    def to_torch(self, device: Optional[Any] = None, dtype: Optional[Any] = None) -> "AdaptiveCrankNicolsonIMEX2DModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = AdaptiveCrankNicolsonIMEX2DModule(self.d_model).to(dtype=dt)
        with torch.no_grad():
            mod.du_raw.copy_(torch.from_numpy(self.du_raw).to(dtype=dt))
            mod.dv_raw.copy_(torch.from_numpy(self.dv_raw).to(dtype=dt))
            mod.dt_raw.copy_(torch.from_numpy(self.dt_raw).to(dtype=dt))
            mod.mu_imp_raw.copy_(torch.from_numpy(self.mu_imp_raw).to(dtype=dt))
            mod.eta_stiff_raw.copy_(torch.from_numpy(self.eta_stiff_raw).to(dtype=dt))
            mod.eps_raw.copy_(torch.from_numpy(self.eps_raw).to(dtype=dt))
            mod.b_raw.copy_(torch.from_numpy(self.b_raw).to(dtype=dt))
            mod.kappa_raw.copy_(torch.from_numpy(self.kappa_raw).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = adaptive_crank_nicolson_2d_forward_numpy(
            x,
            self.du_raw,
            self.dv_raw,
            self.dt_raw,
            self.mu_imp_raw,
            self.eta_stiff_raw,
            self.eps_raw,
            self.b_raw,
            self.kappa_raw,
        )
        ctx = _snapshot_numpy_cache(cache)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            return AdaptiveCrankNicolsonIMEX2DAutogradFn.apply(
                x,
                torch.as_tensor(self.du_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.dv_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.dt_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.mu_imp_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.eta_stiff_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.eps_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.b_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.kappa_raw, device=x.device, dtype=x.dtype),
                EPS_ZPE,
            )
        y, ctx = self.forward_with_context(x)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_du, d_dv, d_dt, d_mu, d_eta, d_eps, d_b, d_kap = adaptive_crank_nicolson_2d_backward_numpy(
            dy, cache
        )
        return dx, {
            "du_raw": d_du,
            "dv_raw": d_dv,
            "dt_raw": d_dt,
            "mu_imp_raw": d_mu,
            "eta_stiff_raw": d_eta,
            "eps_raw": d_eps,
            "b_raw": d_b,
            "kappa_raw": d_kap,
        }


class AdaptiveEmbeddedRK21ZPEWaveOp(_NumpyContexts):
    """Embedded RK2(1) Local Truncation Error Adaptive Quantum ZPE Wave-Packet Operator."""

    def __init__(self, d_model: int, seed: int = 303):
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        self.omega_raw = rng.normal(0.25, 0.3, size=(d_model,)).astype(np.float64)
        self.m_gap_raw = rng.normal(-0.1, 0.3, size=(d_model,)).astype(np.float64)
        self.alpha_raw = rng.normal(0.2, 0.3, size=(d_model,)).astype(np.float64)
        self.h_rk_raw = rng.normal(0.35, 0.25, size=(d_model,)).astype(np.float64)
        self.beta_tol_raw = rng.normal(0.2, 0.25, size=(d_model,)).astype(np.float64)
        super().__init__()

    def parameters(self) -> Dict[str, np.ndarray]:
        return {
            "omega_raw": self.omega_raw,
            "m_gap_raw": self.m_gap_raw,
            "alpha_raw": self.alpha_raw,
            "h_rk_raw": self.h_rk_raw,
            "beta_tol_raw": self.beta_tol_raw,
        }

    def to_torch(self, device: Optional[Any] = None, dtype: Optional[Any] = None) -> "AdaptiveEmbeddedRK21ZPEWaveModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = AdaptiveEmbeddedRK21ZPEWaveModule(self.d_model).to(dtype=dt)
        with torch.no_grad():
            mod.omega_raw.copy_(torch.from_numpy(self.omega_raw).to(dtype=dt))
            mod.m_gap_raw.copy_(torch.from_numpy(self.m_gap_raw).to(dtype=dt))
            mod.alpha_raw.copy_(torch.from_numpy(self.alpha_raw).to(dtype=dt))
            mod.h_rk_raw.copy_(torch.from_numpy(self.h_rk_raw).to(dtype=dt))
            mod.beta_tol_raw.copy_(torch.from_numpy(self.beta_tol_raw).to(dtype=dt))
        return mod.to(device=device, dtype=dt)

    def forward_with_context(self, x: Any) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            raise TypeError("forward_with_context() only supports NumPy inputs; PyTorch tensors carry autograd state.")
        y, cache = adaptive_rk21_zpe_wave_forward_numpy(
            x, self.omega_raw, self.m_gap_raw, self.alpha_raw, self.h_rk_raw, self.beta_tol_raw
        )
        ctx = _snapshot_numpy_cache(cache)
        ctx["output_shape"] = y.shape
        return y, ctx

    def forward(self, x: Any) -> Any:
        if HAS_TORCH and isinstance(x, torch.Tensor):
            return AdaptiveEmbeddedRK21ZPEWaveAutogradFn.apply(
                x,
                torch.as_tensor(self.omega_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.m_gap_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.alpha_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.h_rk_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.beta_tol_raw, device=x.device, dtype=x.dtype),
                EPS_ZPE,
            )
        y, ctx = self.forward_with_context(x)
        self._remember(ctx)
        return y

    def backward(
        self,
        dy: np.ndarray,
        ctx: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache = self._context(dy, ctx)
        dx, d_om, d_mg, d_al, d_hrk, d_btol = adaptive_rk21_zpe_wave_backward_numpy(dy, cache)
        return dx, {
            "omega_raw": d_om,
            "m_gap_raw": d_mg,
            "alpha_raw": d_al,
            "h_rk_raw": d_hrk,
            "beta_tol_raw": d_btol,
        }


class AdaptiveDBIGaugeMembraneOp(_NumpyContexts):
    """Dirac-Born-Infeld Relativistic Membrane Tension & Gauge Lorentz Flux Operator.

    Note: 独立单文件镜像实现（与 ``physical_wave_dynamics_operators.DBIGaugeMembraneDampingOp``
    及 ``high_order_pde_ode_megakernels.DBIRelativisticVerletGaugeOp`` 保持数值一致，
    遵循零兄弟依赖隔离约束；并发调用请使用 ``forward_with_context``）。
    """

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

    def to_torch(self, device: Optional[Any] = None, dtype: Optional[Any] = None) -> "AdaptiveDBIGaugeMembraneModule":
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch().")
        dt = dtype if dtype is not None else torch.float64
        mod = AdaptiveDBIGaugeMembraneModule(self.d_model, eps_zpe=self.eps_zpe).to(dtype=dt)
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
            return AdaptiveDBIGaugeMembraneAutogradFn.apply(
                x,
                torch.as_tensor(self.tau_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.beta_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.chi_raw, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.mu_mem, device=x.device, dtype=x.dtype),
                torch.as_tensor(self.a_gauge, device=x.device, dtype=x.dtype),
                self.eps_zpe,
            )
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


# ==============================================================================
# 7. Quantitative O(sqrt(L)*D) Checkpointing Memory Scaling Analyzer
# ==============================================================================
def analyze_checkpoint_memory_scaling(
    B: int = 16,
    D: int = 512,
    seq_lengths: Tuple[int, ...] = (256, 1024, 4096, 16384, 65536),
    bytes_per_elem: int = 4,
) -> List[Dict[str, Any]]:
    """
    Compares Backward Activation State HBM Memory across sequence lengths L.
    """
    Dh = D // 2
    results = []
    for L in seq_lengths:
        seg_len = int(math.ceil(math.sqrt(L)))
        num_segs = triton.cdiv(L, seg_len)

        bptt_bytes = 9 * B * L * Dh * bytes_per_elem
        unckpt_adj_bytes = 3 * B * L * Dh * bytes_per_elem
        ckpt_adj_bytes = 2 * B * num_segs * Dh * bytes_per_elem
        sram_tile_kb = (5 * seg_len * 32 * bytes_per_elem) / 1024.0

        results.append({
            "L": L,
            "seg_len": seg_len,
            "num_segs": num_segs,
            "bptt_mb": bptt_bytes / (1024.0 * 1024.0),
            "unckpt_adj_mb": unckpt_adj_bytes / (1024.0 * 1024.0),
            "ckpt_adj_mb": ckpt_adj_bytes / (1024.0 * 1024.0),
            "sram_tile_kb": sram_tile_kb,
            "compression_vs_bptt": bptt_bytes / ckpt_adj_bytes,
            "compression_vs_unckpt": unckpt_adj_bytes / ckpt_adj_bytes,
            "saved_pct_vs_bptt": (1.0 - ckpt_adj_bytes / bptt_bytes) * 100.0,
        })
    return results


# ==============================================================================
# 8. Verification Suite: Checkpointed vs Uncheckpointed Bit-Equivalence, Gradcheck & 5D Audit
# ==============================================================================
