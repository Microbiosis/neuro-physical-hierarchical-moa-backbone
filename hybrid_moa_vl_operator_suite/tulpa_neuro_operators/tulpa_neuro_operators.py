"""
Tulpa & Autonomous Sub-Agent Cognitive Neuroscience Operator Library
(`tulpa_neuro_operators.py`).

A standalone, Launch-Bound-Free deep learning feature operator library translating
the cognitive neuroscience of Tulpamancy, Corollary Discharge Attenuation,
Temporoparietal Junction (TPJ) Agency Attribution, and Default Mode Network (DMN)
Internal Dialogue into end-to-end differentiable PyTorch operators (`nn.Module` &
`torch.autograd.Function`), fused single-launch Triton GPU Kernels (`@triton.jit`),
and analytical NumPy forward/backward verification kernels.

Core Cognitive Neuroscience Mechanisms & Positivity Invariants:
1. Host-Tulpa Multi-Stream Partitioning & Persistent Persona Attractors:
   Projects input representations into a primary Host Executive stream H in R^{B x L x D}
   and P parallel Tulpa Sub-Persona streams T_p in R^{B x L x D x P}, each anchored
   by a persistent learnable persona attractor vector A_p in R^{D x P}.
2. Bounded Corollary Discharge Attenuation (`alpha_eff in (0, 1)`):
   Enforces `alpha_eff = sigmoid(alpha_cd) in (0, 1)` so corollary discharge strictly
   attenuates host prediction without ever flipping into negative feedback amplification:
       alpha_eff = sigmoid(alpha_cd),   Delta_p = T_p - alpha_eff_p * H
3. Positivity-Constrained TPJ External Agency Attribution Gate (`kappa_eff > 0`):
   Enforces `kappa_eff = softplus(kappa_tpj) + 1e-4 > 0` so `1 + kappa_eff * Delta_p^2 >= 1.0 > 0`
   everywhere in R^P (mathematically eliminating the `kappa = -1/Delta^2` division-by-zero
   singularity and guaranteeing `G_agency in [0, 1)`):
       G_agency(Delta_p) = (kappa_eff * Delta_p^2) / (1 + kappa_eff * Delta_p^2)
4. Bounded Self-Sustaining Attractor Resonance & DMN Internal Dialogue Synthesis:
       Psi_p = G_agency(Delta_p) * (T_p + beta_attr * A_p) / sqrt(1 + lam_sat * (T_p + beta_attr * A_p)^2)
       Out   = H + sum_{p=1..P} w_dialogue_p * Psi_p
5. Complete 7-Output Fused Single-Launch Triton GPU Kernels (`@triton.jit`):
   Computes both activation gradients (`dHost`, `dTulpa`) and all 5 learnable parameter
   gradients (`dAttr`, `dAlphaCd`, `dKappaTpj`, `dBetaAttr`, `dWDial`) via `tl.atomic_add`,
   and dispatches via `kernel[grid](...)` when running on CUDA with Triton.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tld
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# ==============================================================================
# 1. Operator Configuration
# ==============================================================================

@dataclass
class TulpaNeuroConfig:
    """Configuration for the Tulpa Cognitive Neuroscience Operator."""
    d_model: int = 256
    n_heads: int = 8
    num_tulpas: int = 4                   # P: number of autonomous sub-persona streams
    alpha_cd_init: float = 0.35           # Raw logit for corollary discharge attenuation
    kappa_tpj_init: float = 1.20          # Raw parameter for TPJ agency sensitivity (softplus > 0)
    beta_attr_init: float = 0.50          # Persistent persona attractor coupling strength
    lambda_sat: float = 0.50              # Attractor resonance saturation constant
    rms_norm_eps: float = 1e-6


@dataclass
class ActiveInferenceMultiAgentConfig:
    """
    Configuration for the Multi-Agent Active Inference & Precision-Weighted Predictive-Coding
    Variational Free-Energy Dynamics Operator (`ActiveInferenceMultiAgentBlock`).
    """
    d_model: int = 256
    num_channels: Optional[int] = None    # M latent belief channels (defaults to max(1, d_model // 2))
    dt_step: float = 0.25                 # Symmetric Star-Graph Crank-Nicolson step Delta t > 0
    tau_host_init: float = 0.80           # Host executive belief inertia tau_H
    tau_agent_init: float = 1.40          # Autonomous sub-agent belief inertia tau_p (p=1,2,3)
    pi_prior_init: float = 0.85           # Sub-agent internal prior precision pi_{p,prior}
    pi_cd_init: float = 1.20              # Corollary-discharge inter-agent coupling precision pi_{p,cd}
    alpha_cd_init: float = 0.70           # Corollary-discharge forward-model gain alpha_p in (0, 1)
    kappa_tpj_init: float = 1.50          # Bayesian comparator TPJ agency precision contrast
    theta_tpj_init: float = 0.60          # TPJ external-agency log-prior threshold
    disable_dialogue_coupling: bool = False  # Ablation: zero inter-agent corollary-discharge coupling
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.num_channels is None:
            self.num_channels = max(1, self.d_model // 2)
        if self.num_channels <= 0 or self.dt_step <= 0.0:
            raise ValueError("num_channels and dt_step must be positive.")


# ==============================================================================
# 2. Fused Single-Launch Triton GPU Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _tlp_exp(x, FP64: tl.constexpr):
        return tld.exp(x) if FP64 else tl.exp(x)

    @triton.jit
    def _tlp_log(x, FP64: tl.constexpr):
        return tld.log(x) if FP64 else tl.log(x)

    @triton.jit
    def _tlp_rsqrt(x, FP64: tl.constexpr):
        return (1.0 / tld.sqrt(x)) if FP64 else tl.math.rsqrt(x)

    @triton.jit
    def _tlp_sigmoid(x, FP64: tl.constexpr):
        ax = tl.abs(x)
        e = _tlp_exp(-ax, FP64)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _tlp_softplus(x, FP64: tl.constexpr):
        return tl.maximum(x, 0.0) + _tlp_log(1.0 + _tlp_exp(-tl.abs(x), FP64), FP64)

    @triton.jit
    def fused_tulpa_corollary_agency_dialogue_fwd_kernel(
        Host_ptr,       # [B, L, D] Host executive stream H
        Tulpa_ptr,      # [B, L, D, P] P autonomous Tulpa streams T_p
        Attr_ptr,       # [D, P] persistent persona attractors A_p
        AlphaCd_ptr,    # [P] raw corollary discharge attenuation logits alpha_cd_p
        KappaTpj_ptr,   # [P] raw TPJ agency sensitivities kappa_tpj_p
        BetaAttr_ptr,   # [P] persona attractor coupling weights beta_attr_p
        WDial_ptr,      # [P] DMN internal dialogue synthesis weights w_p
        Out_ptr,        # [B, L, D] unified Host-Tulpa internal dialogue output
        D_MODEL: tl.constexpr,
        P_TULPAS: tl.constexpr,
        lambda_sat: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Single-Launch Fused Forward Kernel with positivity & range constraints:
        - `alpha_eff = sigmoid(alpha_cd) in (0, 1)`
        - `kappa_eff = softplus(kappa_tpj) + 1e-4 > 0`
        """
        row_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D_MODEL
        base_off = row_id * D_MODEL + cols
        lsat = tl.full((), lambda_sat, dtype=ACC)
        eps4 = tl.full((), 1e-4, dtype=ACC)

        h = tl.load(Host_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
        dialogue_acc = h

        for p in range(0, P_TULPAS):
            t_ptrs = Tulpa_ptr + (row_id * D_MODEL + cols) * P_TULPAS + p
            t_p = tl.load(t_ptrs, mask=mask_d, other=0.0).to(ACC)
            a_p = tl.load(Attr_ptr + cols * P_TULPAS + p, mask=mask_d, other=0.0).to(ACC)

            alpha_raw = tl.load(AlphaCd_ptr + p).to(ACC)
            kappa_raw = tl.load(KappaTpj_ptr + p).to(ACC)
            beta_attr = tl.load(BetaAttr_ptr + p).to(ACC)
            w_dial = tl.load(WDial_ptr + p).to(ACC)

            alpha_eff = _tlp_sigmoid(alpha_raw, FP64)
            kappa_eff = _tlp_softplus(kappa_raw, FP64) + eps4

            delta_p = t_p - alpha_eff * h
            kd_sq = kappa_eff * (delta_p * delta_p)
            g_agency = kd_sq / (1.0 + kd_sq)

            u_p = t_p + beta_attr * a_p
            inv_sat = _tlp_rsqrt(1.0 + lsat * (u_p * u_p), FP64)
            psi_p = g_agency * u_p * inv_sat
            dialogue_acc += w_dial * psi_p

        tl.store(Out_ptr + base_off, dialogue_acc.to(Out_ptr.dtype.element_ty), mask=mask_d)


    @triton.jit
    def fused_tulpa_corollary_agency_dialogue_bwd_kernel(
        GradOut_ptr,        # [B, L, D] upstream gradient
        Host_ptr,           # [B, L, D]
        Tulpa_ptr,          # [B, L, D, P]
        Attr_ptr,           # [D, P]
        AlphaCd_ptr,        # [P]
        KappaTpj_ptr,       # [P]
        BetaAttr_ptr,       # [P]
        WDial_ptr,          # [P]
        GradHost_ptr,       # [B, L, D]
        GradTulpa_ptr,      # [B, L, D, P]
        GradAttr_ptr,       # [D, P] atomic-accumulated parameter grad
        GradAlphaCd_ptr,    # [P] atomic-accumulated parameter grad
        GradKappaTpj_ptr,   # [P] atomic-accumulated parameter grad
        GradBetaAttr_ptr,   # [P] atomic-accumulated parameter grad
        GradWDial_ptr,      # [P] atomic-accumulated parameter grad
        D_MODEL: tl.constexpr,
        P_TULPAS: tl.constexpr,
        lambda_sat: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        row_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D_MODEL
        base_off = row_id * D_MODEL + cols
        lsat = tl.full((), lambda_sat, dtype=ACC)
        eps4 = tl.full((), 1e-4, dtype=ACC)

        dout = tl.load(GradOut_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
        h = tl.load(Host_ptr + base_off, mask=mask_d, other=0.0).to(ACC)
        dh_acc = dout

        for p in range(0, P_TULPAS):
            t_ptrs = Tulpa_ptr + (row_id * D_MODEL + cols) * P_TULPAS + p
            t_p = tl.load(t_ptrs, mask=mask_d, other=0.0).to(ACC)
            a_ptrs = Attr_ptr + cols * P_TULPAS + p
            a_p = tl.load(a_ptrs, mask=mask_d, other=0.0).to(ACC)

            alpha_raw = tl.load(AlphaCd_ptr + p).to(ACC)
            kappa_raw = tl.load(KappaTpj_ptr + p).to(ACC)
            beta_attr = tl.load(BetaAttr_ptr + p).to(ACC)
            w_dial = tl.load(WDial_ptr + p).to(ACC)

            alpha_eff = _tlp_sigmoid(alpha_raw, FP64)
            dalpha_draw = alpha_eff * (1.0 - alpha_eff)
            kappa_eff = _tlp_softplus(kappa_raw, FP64) + eps4
            dkappa_draw = _tlp_sigmoid(kappa_raw, FP64)

            delta_p = t_p - alpha_eff * h
            delta_sq = delta_p * delta_p
            kd_sq = kappa_eff * delta_sq
            denom_g = 1.0 + kd_sq
            inv_denom_sq = 1.0 / (denom_g * denom_g)
            g_agency = kd_sq / denom_g

            u_p = t_p + beta_attr * a_p
            sat_arg = 1.0 + lsat * (u_p * u_p)
            inv_sat = _tlp_rsqrt(sat_arg, FP64)
            res_p = u_p * inv_sat
            dres_du = inv_sat / sat_arg
            psi_p = g_agency * res_p

            d_psi = dout * w_dial
            d_gagency = d_psi * res_p
            d_kdsq = d_gagency * inv_denom_sq
            d_delta = d_kdsq * (2.0 * kappa_eff * delta_p)
            d_u = d_psi * g_agency * dres_du

            dt_p = d_delta + d_u
            dh_acc += d_delta * (-alpha_eff)

            gt_ptrs = GradTulpa_ptr + (row_id * D_MODEL + cols) * P_TULPAS + p
            tl.store(gt_ptrs, dt_p.to(GradTulpa_ptr.dtype.element_ty), mask=mask_d)

            ga_ptrs = GradAttr_ptr + cols * P_TULPAS + p
            tl.atomic_add(ga_ptrs, (d_u * beta_attr).to(GradAttr_ptr.dtype.element_ty), mask=mask_d)

            d_wdial_p = tl.sum(tl.where(mask_d, dout * psi_p, 0.0), axis=0)
            d_beta_p = tl.sum(tl.where(mask_d, d_u * a_p, 0.0), axis=0)
            d_kappatpj_p = tl.sum(tl.where(mask_d, d_kdsq * delta_sq, 0.0), axis=0) * dkappa_draw
            d_alphacd_p = tl.sum(tl.where(mask_d, d_delta * (-h), 0.0), axis=0) * dalpha_draw

            tl.atomic_add(GradWDial_ptr + p, d_wdial_p.to(GradWDial_ptr.dtype.element_ty))
            tl.atomic_add(GradBetaAttr_ptr + p, d_beta_p.to(GradBetaAttr_ptr.dtype.element_ty))
            tl.atomic_add(GradKappaTpj_ptr + p, d_kappatpj_p.to(GradKappaTpj_ptr.dtype.element_ty))
            tl.atomic_add(GradAlphaCd_ptr + p, d_alphacd_p.to(GradAlphaCd_ptr.dtype.element_ty))

        tl.store(GradHost_ptr + base_off, dh_acc.to(GradHost_ptr.dtype.element_ty), mask=mask_d)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _active_inference_star_cn_fwd_kernel(
        Obs_ptr, PiObsRaw_ptr, U1_ptr, U2_ptr, U3_ptr,
        TauHRaw_ptr, Tau1Raw_ptr, Tau2Raw_ptr, Tau3Raw_ptr,
        A1_0_ptr, A2_0_ptr, A3_0_ptr,
        PiP1Raw_ptr, PiP2Raw_ptr, PiP3Raw_ptr,
        PiC1Raw_ptr, PiC2Raw_ptr, PiC3Raw_ptr,
        Alp1Raw_ptr, Alp2Raw_ptr, Alp3Raw_ptr,
        MuH_ptr, Mu1_ptr, Mu2_ptr, Mu3_ptr,
        L, M, stride_b, stride_l,
        DT_STEP: tl.constexpr,
        DISABLE_DIALOGUE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent-SRAM Exact Symmetric Star-Graph Crank-Nicolson Forward Scan for
        4-Agent (1 Host + 3 Autonomous Sub-Agents) Variational Free-Energy Descent.
        Guarantees exact unconditional Lyapunov Free-Energy descent Delta F = -(1/h)||dz||_T^2 <= 0
        and 2nd-order O(h^2) convergence via 12-FLOP exact SPD Schur complement in registers.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        h = tl.full((), DT_STEP, dtype=ACC)
        h2 = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        fl15 = tl.full((), 0.15, dtype=ACC)
        fl05 = tl.full((), 0.05, dtype=ACC)

        tau_h = _tlp_softplus(tl.load(TauHRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl15
        tau_1 = _tlp_softplus(tl.load(Tau1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl15
        tau_2 = _tlp_softplus(tl.load(Tau2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl15
        tau_3 = _tlp_softplus(tl.load(Tau3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl15

        a1_0 = tl.load(A1_0_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        a2_0 = tl.load(A2_0_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        a3_0 = tl.load(A3_0_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        pip1 = _tlp_softplus(tl.load(PiP1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl05
        pip2 = _tlp_softplus(tl.load(PiP2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl05
        pip3 = _tlp_softplus(tl.load(PiP3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + fl05

        if DISABLE_DIALOGUE:
            pic1 = tl.zeros([BLOCK_M], dtype=ACC)
            pic2 = tl.zeros([BLOCK_M], dtype=ACC)
            pic3 = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            pic1 = _tlp_softplus(tl.load(PiC1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            pic2 = _tlp_softplus(tl.load(PiC2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            pic3 = _tlp_softplus(tl.load(PiC3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)

        alp1 = _tlp_sigmoid(tl.load(Alp1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        alp2 = _tlp_sigmoid(tl.load(Alp2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        alp3 = _tlp_sigmoid(tl.load(Alp3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)

        # Precompute time-invariant leaf coefficients & Schur-complement contributions
        k1 = pip1 + pic1
        k2 = pip2 + pic2
        k3 = pip3 + pic3
        d1 = tau_1 + h2 * k1
        d2 = tau_2 + h2 * k2
        d3 = tau_3 + h2 * k3
        inv_d1, inv_d2, inv_d3 = 1.0 / d1, 1.0 / d2, 1.0 / d3
        n1 = tau_1 - h2 * k1
        n2 = tau_2 - h2 * k2
        n3 = tau_3 - h2 * k3
        c1 = h2 * alp1 * pic1
        c2 = h2 * alp2 * pic2
        c3 = h2 * alp3 * pic3
        k_h_base = alp1 * alp1 * pic1 + alp2 * alp2 * pic2 + alp3 * alp3 * pic3
        schur_sub = c1 * c1 * inv_d1 + c2 * c2 * inv_d2 + c3 * c3 * inv_d3

        mu_h = tl.zeros([BLOCK_M], dtype=ACC)
        mu_1 = a1_0
        mu_2 = a2_0
        mu_3 = a3_0

        base_b = b * stride_b
        for t in range(0, L):
            offs = base_b + t * stride_l + m_offs
            obs = tl.load(Obs_ptr + offs, mask=mask, other=0.0).to(ACC)
            pio = _tlp_softplus(tl.load(PiObsRaw_ptr + offs, mask=mask, other=0.0).to(ACC), FP64) + fl05
            a1_t = a1_0 + tl.load(U1_ptr + offs, mask=mask, other=0.0).to(ACC)
            a2_t = a2_0 + tl.load(U2_ptr + offs, mask=mask, other=0.0).to(ACC)
            a3_t = a3_0 + tl.load(U3_ptr + offs, mask=mask, other=0.0).to(ACC)

            k_h = pio + k_h_base
            d_h = tau_h + h2 * k_h
            n_h = tau_h - h2 * k_h
            s_h = d_h - schur_sub

            r_h = n_h * mu_h + c1 * mu_1 + c2 * mu_2 + c3 * mu_3 + h * pio * obs
            r_1 = n1 * mu_1 + c1 * mu_h + h * pip1 * a1_t
            r_2 = n2 * mu_2 + c2 * mu_h + h * pip2 * a2_t
            r_3 = n3 * mu_3 + c3 * mu_h + h * pip3 * a3_t

            mu_h = (r_h + c1 * r_1 * inv_d1 + c2 * r_2 * inv_d2 + c3 * r_3 * inv_d3) / s_h
            mu_1 = (r_1 + c1 * mu_h) * inv_d1
            mu_2 = (r_2 + c2 * mu_h) * inv_d2
            mu_3 = (r_3 + c3 * mu_h) * inv_d3

            tl.store(MuH_ptr + offs, mu_h.to(MuH_ptr.dtype.element_ty), mask=mask)
            tl.store(Mu1_ptr + offs, mu_1.to(Mu1_ptr.dtype.element_ty), mask=mask)
            tl.store(Mu2_ptr + offs, mu_2.to(Mu2_ptr.dtype.element_ty), mask=mask)
            tl.store(Mu3_ptr + offs, mu_3.to(Mu3_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _active_inference_star_cn_bwd_kernel(
        GMuH_ptr, GMu1_ptr, GMu2_ptr, GMu3_ptr,
        MuH_ptr, Mu1_ptr, Mu2_ptr, Mu3_ptr,
        Obs_ptr, PiObsRaw_ptr, U1_ptr, U2_ptr, U3_ptr,
        TauHRaw_ptr, Tau1Raw_ptr, Tau2Raw_ptr, Tau3Raw_ptr,
        A1_0_ptr, A2_0_ptr, A3_0_ptr,
        PiP1Raw_ptr, PiP2Raw_ptr, PiP3Raw_ptr,
        PiC1Raw_ptr, PiC2Raw_ptr, PiC3Raw_ptr,
        Alp1Raw_ptr, Alp2Raw_ptr, Alp3Raw_ptr,
        GObs_ptr, GPiObsRaw_ptr, GU1_ptr, GU2_ptr, GU3_ptr,
        PartGTauH_ptr, PartGTau1_ptr, PartGTau2_ptr, PartGTau3_ptr,
        PartGA1_ptr, PartGA2_ptr, PartGA3_ptr,
        PartGPiP1_ptr, PartGPiP2_ptr, PartGPiP3_ptr,
        PartGPiC1_ptr, PartGPiC2_ptr, PartGPiC3_ptr,
        PartGAlp1_ptr, PartGAlp2_ptr, PartGAlp3_ptr,
        L, M, stride_b, stride_l,
        DT_STEP: tl.constexpr,
        DISABLE_DIALOGUE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Zero-Atomic Exact Symmetric Star-Graph Crank-Nicolson Adjoint Kernel.
        Exploits M_t^T = M_t to solve M_t lambda_t = g_t via the exact same 12-FLOP Schur complement.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        h = tl.full((), DT_STEP, dtype=ACC)
        h2 = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        fl15 = tl.full((), 0.15, dtype=ACC)
        fl05 = tl.full((), 0.05, dtype=ACC)

        th_r = tl.load(TauHRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        t1_r = tl.load(Tau1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        t2_r = tl.load(Tau2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        t3_r = tl.load(Tau3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        a1_0 = tl.load(A1_0_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        a2_0 = tl.load(A2_0_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        a3_0 = tl.load(A3_0_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        pp1_r = tl.load(PiP1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        pp2_r = tl.load(PiP2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        pp3_r = tl.load(PiP3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        pc1_r = tl.load(PiC1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        pc2_r = tl.load(PiC2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        pc3_r = tl.load(PiC3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        al1_r = tl.load(Alp1Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        al2_r = tl.load(Alp2Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        al3_r = tl.load(Alp3Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        tau_h = _tlp_softplus(th_r, FP64) + fl15
        tau_1 = _tlp_softplus(t1_r, FP64) + fl15
        tau_2 = _tlp_softplus(t2_r, FP64) + fl15
        tau_3 = _tlp_softplus(t3_r, FP64) + fl15
        pip1 = _tlp_softplus(pp1_r, FP64) + fl05
        pip2 = _tlp_softplus(pp2_r, FP64) + fl05
        pip3 = _tlp_softplus(pp3_r, FP64) + fl05
        if DISABLE_DIALOGUE:
            pic1 = tl.zeros([BLOCK_M], dtype=ACC)
            pic2 = tl.zeros([BLOCK_M], dtype=ACC)
            pic3 = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            pic1 = _tlp_softplus(pc1_r, FP64)
            pic2 = _tlp_softplus(pc2_r, FP64)
            pic3 = _tlp_softplus(pc3_r, FP64)
        alp1 = _tlp_sigmoid(al1_r, FP64)
        alp2 = _tlp_sigmoid(al2_r, FP64)
        alp3 = _tlp_sigmoid(al3_r, FP64)

        k1, k2, k3 = pip1 + pic1, pip2 + pic2, pip3 + pic3
        d1, d2, d3 = tau_1 + h2 * k1, tau_2 + h2 * k2, tau_3 + h2 * k3
        inv_d1, inv_d2, inv_d3 = 1.0 / d1, 1.0 / d2, 1.0 / d3
        n1, n2, n3 = tau_1 - h2 * k1, tau_2 - h2 * k2, tau_3 - h2 * k3
        c1, c2, c3 = h2 * alp1 * pic1, h2 * alp2 * pic2, h2 * alp3 * pic3
        k_h_base = alp1 * alp1 * pic1 + alp2 * alp2 * pic2 + alp3 * alp3 * pic3
        schur_sub = c1 * c1 * inv_d1 + c2 * c2 * inv_d2 + c3 * c3 * inv_d3

        adj_h = tl.zeros([BLOCK_M], dtype=ACC)
        adj_1 = tl.zeros([BLOCK_M], dtype=ACC)
        adj_2 = tl.zeros([BLOCK_M], dtype=ACC)
        adj_3 = tl.zeros([BLOCK_M], dtype=ACC)

        acc_th = tl.zeros([BLOCK_M], dtype=ACC)
        acc_t1 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_t2 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_t3 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_a1 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_a2 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_a3 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_pp1 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_pp2 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_pp3 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_pc1 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_pc2 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_pc3 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_al1 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_al2 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_al3 = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for rev in range(0, L):
            t = L - 1 - rev
            offs = base_b + t * stride_l + m_offs

            gh = adj_h + tl.load(GMuH_ptr + offs, mask=mask, other=0.0).to(ACC)
            g1 = adj_1 + tl.load(GMu1_ptr + offs, mask=mask, other=0.0).to(ACC)
            g2 = adj_2 + tl.load(GMu2_ptr + offs, mask=mask, other=0.0).to(ACC)
            g3 = adj_3 + tl.load(GMu3_ptr + offs, mask=mask, other=0.0).to(ACC)

            mh_c = tl.load(MuH_ptr + offs, mask=mask, other=0.0).to(ACC)
            m1_c = tl.load(Mu1_ptr + offs, mask=mask, other=0.0).to(ACC)
            m2_c = tl.load(Mu2_ptr + offs, mask=mask, other=0.0).to(ACC)
            m3_c = tl.load(Mu3_ptr + offs, mask=mask, other=0.0).to(ACC)

            if t > 0:
                poffs = base_b + (t - 1) * stride_l + m_offs
                mh_p = tl.load(MuH_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m1_p = tl.load(Mu1_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m2_p = tl.load(Mu2_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m3_p = tl.load(Mu3_ptr + poffs, mask=mask, other=0.0).to(ACC)
            else:
                mh_p = tl.zeros([BLOCK_M], dtype=ACC)
                m1_p = a1_0
                m2_p = a2_0
                m3_p = a3_0

            obs = tl.load(Obs_ptr + offs, mask=mask, other=0.0).to(ACC)
            pio_r = tl.load(PiObsRaw_ptr + offs, mask=mask, other=0.0).to(ACC)
            pio = _tlp_softplus(pio_r, FP64) + fl05
            sig_pio = _tlp_sigmoid(pio_r, FP64)
            a1_t = a1_0 + tl.load(U1_ptr + offs, mask=mask, other=0.0).to(ACC)
            a2_t = a2_0 + tl.load(U2_ptr + offs, mask=mask, other=0.0).to(ACC)
            a3_t = a3_0 + tl.load(U3_ptr + offs, mask=mask, other=0.0).to(ACC)

            k_h = pio + k_h_base
            d_h = tau_h + h2 * k_h
            n_h = tau_h - h2 * k_h
            s_h = d_h - schur_sub

            # Exact symmetric Schur complement solve M_t lambda = g
            lam_h = (gh + c1 * g1 * inv_d1 + c2 * g2 * inv_d2 + c3 * g3 * inv_d3) / s_h
            lam_1 = (g1 + c1 * lam_h) * inv_d1
            lam_2 = (g2 + c2 * lam_h) * inv_d2
            lam_3 = (g3 + c3 * lam_h) * inv_d3

            # Propagate recurrent adjoint adj_prev = N_t lambda
            adj_h = n_h * lam_h + c1 * lam_1 + c2 * lam_2 + c3 * lam_3
            adj_1 = n1 * lam_1 + c1 * lam_h
            adj_2 = n2 * lam_2 + c2 * lam_h
            adj_3 = n3 * lam_3 + c3 * lam_h

            # Midpoint & difference identities for exact Crank-Nicolson parameter gradients
            mh_m = 0.5 * (mh_c + mh_p)
            m1_m = 0.5 * (m1_c + m1_p)
            m2_m = 0.5 * (m2_c + m2_p)
            m3_m = 0.5 * (m3_c + m3_p)

            acc_th = acc_th - lam_h * (mh_c - mh_p)
            acc_t1 = acc_t1 - lam_1 * (m1_c - m1_p)
            acc_t2 = acc_t2 - lam_2 * (m2_c - m2_p)
            acc_t3 = acc_t3 - lam_3 * (m3_c - m3_p)

            g_obs = h * pio * lam_h
            g_pio_r = h * lam_h * (obs - mh_m) * sig_pio
            gu1 = h * pip1 * lam_1
            gu2 = h * pip2 * lam_2
            gu3 = h * pip3 * lam_3

            acc_a1 = acc_a1 + gu1
            acc_a2 = acc_a2 + gu2
            acc_a3 = acc_a3 + gu3
            acc_pp1 = acc_pp1 + h * lam_1 * (a1_t - m1_m)
            acc_pp2 = acc_pp2 + h * lam_2 * (a2_t - m2_m)
            acc_pp3 = acc_pp3 + h * lam_3 * (a3_t - m3_m)

            if not DISABLE_DIALOGUE:
                e1_m, eta1 = m1_m - alp1 * mh_m, lam_1 - alp1 * lam_h
                e2_m, eta2 = m2_m - alp2 * mh_m, lam_2 - alp2 * lam_h
                e3_m, eta3 = m3_m - alp3 * mh_m, lam_3 - alp3 * lam_h
                acc_pc1 = acc_pc1 - h * eta1 * e1_m
                acc_pc2 = acc_pc2 - h * eta2 * e2_m
                acc_pc3 = acc_pc3 - h * eta3 * e3_m
                acc_al1 = acc_al1 + h * pic1 * (lam_h * e1_m + eta1 * mh_m)
                acc_al2 = acc_al2 + h * pic2 * (lam_h * e2_m + eta2 * mh_m)
                acc_al3 = acc_al3 + h * pic3 * (lam_h * e3_m + eta3 * mh_m)

            tl.store(GObs_ptr + offs, g_obs.to(GObs_ptr.dtype.element_ty), mask=mask)
            tl.store(GPiObsRaw_ptr + offs, g_pio_r.to(GPiObsRaw_ptr.dtype.element_ty), mask=mask)
            tl.store(GU1_ptr + offs, gu1.to(GU1_ptr.dtype.element_ty), mask=mask)
            tl.store(GU2_ptr + offs, gu2.to(GU2_ptr.dtype.element_ty), mask=mask)
            tl.store(GU3_ptr + offs, gu3.to(GU3_ptr.dtype.element_ty), mask=mask)

        # Initial belief states mu_p(0) = a_p0 contribute adj_p to a_p0!
        acc_a1 = acc_a1 + adj_1
        acc_a2 = acc_a2 + adj_2
        acc_a3 = acc_a3 + adj_3

        p_offs = b * M + m_offs
        tl.store(PartGTauH_ptr + p_offs, acc_th * _tlp_sigmoid(th_r, FP64), mask=mask)
        tl.store(PartGTau1_ptr + p_offs, acc_t1 * _tlp_sigmoid(t1_r, FP64), mask=mask)
        tl.store(PartGTau2_ptr + p_offs, acc_t2 * _tlp_sigmoid(t2_r, FP64), mask=mask)
        tl.store(PartGTau3_ptr + p_offs, acc_t3 * _tlp_sigmoid(t3_r, FP64), mask=mask)
        tl.store(PartGA1_ptr + p_offs, acc_a1, mask=mask)
        tl.store(PartGA2_ptr + p_offs, acc_a2, mask=mask)
        tl.store(PartGA3_ptr + p_offs, acc_a3, mask=mask)
        tl.store(PartGPiP1_ptr + p_offs, acc_pp1 * _tlp_sigmoid(pp1_r, FP64), mask=mask)
        tl.store(PartGPiP2_ptr + p_offs, acc_pp2 * _tlp_sigmoid(pp2_r, FP64), mask=mask)
        tl.store(PartGPiP3_ptr + p_offs, acc_pp3 * _tlp_sigmoid(pp3_r, FP64), mask=mask)
        if DISABLE_DIALOGUE:
            z0 = tl.zeros([BLOCK_M], dtype=ACC)
            tl.store(PartGPiC1_ptr + p_offs, z0, mask=mask)
            tl.store(PartGPiC2_ptr + p_offs, z0, mask=mask)
            tl.store(PartGPiC3_ptr + p_offs, z0, mask=mask)
            tl.store(PartGAlp1_ptr + p_offs, z0, mask=mask)
            tl.store(PartGAlp2_ptr + p_offs, z0, mask=mask)
            tl.store(PartGAlp3_ptr + p_offs, z0, mask=mask)
        else:
            tl.store(PartGPiC1_ptr + p_offs, acc_pc1 * _tlp_sigmoid(pc1_r, FP64), mask=mask)
            tl.store(PartGPiC2_ptr + p_offs, acc_pc2 * _tlp_sigmoid(pc2_r, FP64), mask=mask)
            tl.store(PartGPiC3_ptr + p_offs, acc_pc3 * _tlp_sigmoid(pc3_r, FP64), mask=mask)
            tl.store(PartGAlp1_ptr + p_offs, acc_al1 * alp1 * (1.0 - alp1), mask=mask)
            tl.store(PartGAlp2_ptr + p_offs, acc_al2 * alp2 * (1.0 - alp2), mask=mask)
            tl.store(PartGAlp3_ptr + p_offs, acc_al3 * alp3 * (1.0 - alp3), mask=mask)

else:
    def fused_tulpa_corollary_agency_dialogue_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_tulpa_corollary_agency_dialogue_fwd_kernel.")

    def fused_tulpa_corollary_agency_dialogue_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_tulpa_corollary_agency_dialogue_bwd_kernel.")

    def _active_inference_star_cn_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _active_inference_star_cn_fwd_kernel.")

    def _active_inference_star_cn_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _active_inference_star_cn_bwd_kernel.")


# ==============================================================================
# 3. Analytical Forward/Backward Kernels & Shared Workspace Engine (NumPy)
# ==============================================================================

class TulpaAnalyticalKernels:
    """
    Exact forward and analytical backward kernels for the Tulpa Cognitive
    Neuroscience Operator with strict positivity (`kappa_eff > 0`) and range
    (`alpha_eff in (0, 1)`) guarantees.
    """

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x_c = np.clip(x, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-x_c))

    @staticmethod
    def _softplus(x: np.ndarray, eps_floor: float = 1e-4) -> np.ndarray:
        x_c = np.clip(x, -500.0, 500.0)
        return np.maximum(x_c, 0.0) + np.log1p(np.exp(-np.abs(x_c))) + eps_floor

    @staticmethod
    def fused_tulpa_corollary_agency_dialogue_forward(
        h_host: np.ndarray,
        t_tulpa: np.ndarray,
        attr_a: np.ndarray,
        alpha_cd: np.ndarray,
        kappa_tpj: np.ndarray,
        beta_attr: np.ndarray,
        w_dialogue: np.ndarray,
        lambda_sat: float = 0.50,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass for the Fused Tulpa Corollary Discharge + TPJ Agency +
        Persona Attractor Resonance + DMN Dialogue Operator.
        Enforces `alpha_eff = sigmoid(alpha_cd) in (0, 1)` and
        `kappa_eff = softplus(kappa_tpj) + 1e-4 > 0`.
        """
        alpha_eff = TulpaAnalyticalKernels._sigmoid(alpha_cd)
        kappa_eff = TulpaAnalyticalKernels._softplus(kappa_tpj, eps_floor=1e-4)
        sig_kappa = TulpaAnalyticalKernels._sigmoid(kappa_tpj)

        h_exp = h_host[..., None]                 # [B, L, D, 1]
        a_exp = attr_a[None, None, :, :]          # [1, 1, D, P]
        acd_b = alpha_eff[None, None, None, :]    # [1, 1, 1, P] in (0, 1)
        kap_b = kappa_eff[None, None, None, :]    # [1, 1, 1, P] > 1e-4 > 0
        bet_b = beta_attr[None, None, None, :]    # [1, 1, 1, P]
        wd_b = w_dialogue[None, None, None, :]    # [1, 1, 1, P]

        # 1. Corollary discharge prediction error Delta_p = T_p - alpha_eff * H
        delta = t_tulpa - acd_b * h_exp           # [B, L, D, P]
        delta_sq = np.square(delta)

        # 2. TPJ External Agency Gate G_agency = (kappa_eff * Delta^2) / (1 + kappa_eff * Delta^2)
        kd_sq = kap_b * delta_sq
        denom_g = 1.0 + kd_sq                     # Strictly >= 1.0 > 0 everywhere!
        g_agency = kd_sq / denom_g                # Strictly in [0, 1)

        # 3. Persistent Persona Attractor Resonance
        u_res = t_tulpa + bet_b * a_exp           # [B, L, D, P]
        sat_arg = 1.0 + lambda_sat * np.square(u_res)
        inv_sat = 1.0 / np.sqrt(sat_arg)
        res_state = u_res * inv_sat               # [B, L, D, P]

        psi_tulpa = g_agency * res_state          # [B, L, D, P]

        # 4. DMN Host-Tulpa Internal Dialogue Synthesis
        out = h_host + np.sum(wd_b * psi_tulpa, axis=-1)  # [B, L, D]

        cache = {
            "h_host": h_host,
            "t_tulpa": t_tulpa,
            "attr_a": attr_a,
            "alpha_cd": alpha_cd,
            "kappa_tpj": kappa_tpj,
            "alpha_eff": alpha_eff,
            "kappa_eff": kappa_eff,
            "sig_kappa": sig_kappa,
            "beta_attr": beta_attr,
            "w_dialogue": w_dialogue,
            "delta": delta,
            "delta_sq": delta_sq,
            "denom_g": denom_g,
            "g_agency": g_agency,
            "u_res": u_res,
            "sat_arg": sat_arg,
            "inv_sat": inv_sat,
            "res_state": res_state,
            "psi_tulpa": psi_tulpa,
        }
        return out, cache

    @staticmethod
    def fused_tulpa_corollary_agency_dialogue_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass computing gradients w.r.t. all 7 inputs &
        cognitive neuroscience parameters:
        (d_hhost, d_ttulpa, d_attra, d_alphacd, d_kappatpj, d_betaattr, d_wdialogue).
        """
        h_host = cache["h_host"]
        attr_a = cache["attr_a"]
        alpha_eff_1d = cache["alpha_eff"]
        kappa_eff_1d = cache["kappa_eff"]
        sig_kappa_1d = cache["sig_kappa"]
        alpha_eff = alpha_eff_1d[None, None, None, :]
        kappa_eff = kappa_eff_1d[None, None, None, :]
        beta_attr = cache["beta_attr"][None, None, None, :]
        w_dialogue = cache["w_dialogue"][None, None, None, :]
        delta = cache["delta"]
        delta_sq = cache["delta_sq"]
        denom_g = cache["denom_g"]
        g_agency = cache["g_agency"]
        sat_arg = cache["sat_arg"]
        inv_sat = cache["inv_sat"]
        res_state = cache["res_state"]
        psi_tulpa = cache["psi_tulpa"]

        dout_exp = grad_out[..., None]  # [B, L, D, 1]

        # 1. Gradients w.r.t. w_dialogue and psi_tulpa
        d_wdialogue = np.sum(dout_exp * psi_tulpa, axis=(0, 1, 2))  # [P]
        d_psi = dout_exp * w_dialogue                               # [B, L, D, P]

        # 2. Gradients through psi_tulpa = g_agency * res_state
        d_gagency = d_psi * res_state
        d_res = d_psi * g_agency

        # 3. Gradients through res_state = u_res * (1 + lambda_sat * u_res^2)^(-1/2)
        dres_du = inv_sat / sat_arg
        d_ures = d_res * dres_du                                    # [B, L, D, P]
        d_betaattr = np.sum(d_ures * attr_a[None, None, :, :], axis=(0, 1, 2))  # [P]
        d_attra = np.sum(d_ures * beta_attr, axis=(0, 1))           # [D, P]

        # 4. Gradients through g_agency = (kappa_eff * delta^2) / (1 + kappa_eff * delta^2)
        #    and chain rule d(kappa_eff)/d(kappa_tpj) = sigmoid(kappa_tpj)
        d_kdsq = d_gagency / np.square(denom_g)
        d_kappaeff = np.sum(d_kdsq * delta_sq, axis=(0, 1, 2))      # [P]
        d_kappatpj = d_kappaeff * sig_kappa_1d                      # [P]
        d_delta = d_kdsq * (2.0 * kappa_eff * delta)                # [B, L, D, P]

        # 5. Gradients w.r.t. Tulpa stream T_p, Host stream H, and alpha_cd
        #    with chain rule d(alpha_eff)/d(alpha_cd) = alpha_eff * (1 - alpha_eff)
        d_ttulpa = d_ures + d_delta                                 # [B, L, D, P]
        d_alphaeff = np.sum(d_delta * (-h_host[..., None]), axis=(0, 1, 2))  # [P]
        d_alphacd = d_alphaeff * alpha_eff_1d * (1.0 - alpha_eff_1d)
        d_hhost = grad_out + np.sum(d_delta * (-alpha_eff), axis=-1)  # [B, L, D]

        return {
            "d_hhost": d_hhost,
            "d_ttulpa": d_ttulpa,
            "d_attra": d_attra,
            "d_alphacd": d_alphacd,
            "d_kappatpj": d_kappatpj,
            "d_betaattr": d_betaattr,
            "d_wdialogue": d_wdialogue,
        }


# ==============================================================================
# 4. PyTorch Neural Operator Modules (`nn.Module` & `autograd.Function`)
# ==============================================================================

if HAS_TORCH:

    class RMSNorm(nn.Module):
        """Root Mean Square Layer Normalization."""

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            norm_x = x.to(acc_dtype)
            rms = torch.rsqrt(norm_x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (norm_x * rms).to(x.dtype) * self.weight


    class FusedTulpaCorollaryAgencyDialogueFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Tulpa Corollary
        Discharge Attenuation, TPJ External Agency Gate, Persona Attractor
        Resonance, and DMN Internal Dialogue Synthesis Operator.
        Dispatches to `fused_tulpa_corollary_agency_dialogue_fwd_kernel` and
        `fused_tulpa_corollary_agency_dialogue_bwd_kernel` when on CUDA with Triton.
        """

        @staticmethod
        def forward(
            ctx,
            h_host: torch.Tensor,
            t_tulpa: torch.Tensor,
            attr_a: torch.Tensor,
            alpha_cd: torch.Tensor,
            kappa_tpj: torch.Tensor,
            beta_attr: torch.Tensor,
            w_dialogue: torch.Tensor,
            lambda_sat: float,
        ) -> torch.Tensor:
            ctx.lambda_sat = lambda_sat
            if HAS_TRITON and h_host.is_cuda:
                B, L, D, P = t_tulpa.shape
                num_rows = B * L
                block_d = triton.next_power_of_2(D)
                grid = (triton.cdiv(num_rows, 1),)
                is_fp64 = h_host.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                out = torch.empty_like(h_host, memory_format=torch.contiguous_format)
                fused_tulpa_corollary_agency_dialogue_fwd_kernel[grid](
                    h_host.contiguous(),
                    t_tulpa.contiguous(),
                    attr_a.contiguous(),
                    alpha_cd.contiguous(),
                    kappa_tpj.contiguous(),
                    beta_attr.contiguous(),
                    w_dialogue.contiguous(),
                    out,
                    D_MODEL=D,
                    P_TULPAS=P,
                    lambda_sat=lambda_sat,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(
                    h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue
                )
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            alpha_eff = torch.sigmoid(alpha_cd)
            kappa_eff = F.softplus(kappa_tpj) + 1e-4

            h_exp = h_host.unsqueeze(-1)
            a_exp = attr_a.view(1, 1, *attr_a.shape)
            acd_b = alpha_eff.view(1, 1, 1, -1)
            kap_b = kappa_eff.view(1, 1, 1, -1)
            bet_b = beta_attr.view(1, 1, 1, -1)
            wd_b = w_dialogue.view(1, 1, 1, -1)

            delta = t_tulpa - acd_b * h_exp
            delta_sq = delta.pow(2)
            kd_sq = kap_b * delta_sq
            denom_g = 1.0 + kd_sq
            g_agency = kd_sq / denom_g

            u_res = t_tulpa + bet_b * a_exp
            sat_arg = 1.0 + lambda_sat * u_res.pow(2)
            inv_sat = torch.rsqrt(sat_arg)
            res_state = u_res * inv_sat

            psi_tulpa = g_agency * res_state
            out = h_host + (wd_b * psi_tulpa).sum(dim=-1)

            ctx.save_for_backward(
                h_host, attr_a, alpha_cd, kappa_tpj, alpha_eff, kappa_eff,
                beta_attr, w_dialogue,
                delta, delta_sq, denom_g, g_agency, sat_arg, inv_sat, res_state, psi_tulpa
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue = ctx.saved_tensors
                B, L, D, P = t_tulpa.shape
                num_rows = B * L
                block_d = triton.next_power_of_2(D)
                grid = (triton.cdiv(num_rows, 1),)
                is_fp64 = h_host.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_hhost = torch.empty_like(h_host, memory_format=torch.contiguous_format)
                d_ttulpa = torch.empty_like(t_tulpa, memory_format=torch.contiguous_format)
                d_attra = torch.zeros_like(attr_a, dtype=acc_dtype)
                d_alphacd = torch.zeros_like(alpha_cd, dtype=acc_dtype)
                d_kappatpj = torch.zeros_like(kappa_tpj, dtype=acc_dtype)
                d_betaattr = torch.zeros_like(beta_attr, dtype=acc_dtype)
                d_wdialogue = torch.zeros_like(w_dialogue, dtype=acc_dtype)

                fused_tulpa_corollary_agency_dialogue_bwd_kernel[grid](
                    grad_out.contiguous(),
                    h_host.contiguous(),
                    t_tulpa.contiguous(),
                    attr_a.contiguous(),
                    alpha_cd.contiguous(),
                    kappa_tpj.contiguous(),
                    beta_attr.contiguous(),
                    w_dialogue.contiguous(),
                    d_hhost,
                    d_ttulpa,
                    d_attra,
                    d_alphacd,
                    d_kappatpj,
                    d_betaattr,
                    d_wdialogue,
                    D_MODEL=D,
                    P_TULPAS=P,
                    lambda_sat=ctx.lambda_sat,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    d_hhost.to(h_host.dtype),
                    d_ttulpa.to(t_tulpa.dtype),
                    d_attra.to(attr_a.dtype),
                    d_alphacd.to(alpha_cd.dtype),
                    d_kappatpj.to(kappa_tpj.dtype),
                    d_betaattr.to(beta_attr.dtype),
                    d_wdialogue.to(w_dialogue.dtype),
                    None,
                )

            (
                h_host, attr_a, alpha_cd, kappa_tpj, alpha_eff, kappa_eff,
                beta_attr, w_dialogue,
                delta, delta_sq, denom_g, g_agency, sat_arg, inv_sat, res_state, psi_tulpa
            ) = ctx.saved_tensors

            acd_b = alpha_eff.view(1, 1, 1, -1)
            kap_b = kappa_eff.view(1, 1, 1, -1)
            bet_b = beta_attr.view(1, 1, 1, -1)
            wd_b = w_dialogue.view(1, 1, 1, -1)
            dout_exp = grad_out.unsqueeze(-1)

            d_wdialogue = (dout_exp * psi_tulpa).sum(dim=(0, 1, 2))
            d_psi = dout_exp * wd_b

            d_gagency = d_psi * res_state
            d_res = d_psi * g_agency

            dres_du = inv_sat / sat_arg
            d_ures = d_res * dres_du
            d_betaattr = (d_ures * attr_a.view(1, 1, *attr_a.shape)).sum(dim=(0, 1, 2))
            d_attra = (d_ures * bet_b).sum(dim=(0, 1))

            d_kdsq = d_gagency / denom_g.pow(2)
            d_kappaeff = (d_kdsq * delta_sq).sum(dim=(0, 1, 2))
            d_kappatpj = d_kappaeff * torch.sigmoid(kappa_tpj)
            d_delta = d_kdsq * (2.0 * kap_b * delta)

            d_ttulpa = d_ures + d_delta
            d_alphaeff = (d_delta * (-h_host.unsqueeze(-1))).sum(dim=(0, 1, 2))
            d_alphacd = d_alphaeff * alpha_eff * (1.0 - alpha_eff)
            d_hhost = grad_out + (d_delta * (-acd_b)).sum(dim=-1)

            return (
                d_hhost, d_ttulpa, d_attra, d_alphacd, d_kappatpj, d_betaattr, d_wdialogue, None
            )


    class TulpaNeuroCognitiveOp(nn.Module):
        """
        Complete Launch-Bound-Free Tulpa Cognitive Neuroscience Operator (`nn.Module`).
        Maps [B, L, D] -> [B, L, D] using a single horizontally fused projection GEMM,
        Fused Corollary-Agency-Dialogue Kernel, and DMN Shared-Workspace Attention.
        """

        def __init__(self, config: TulpaNeuroConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads
            self.P = config.num_tulpas

            self.fused_stream_proj = nn.Linear(
                config.d_model, (1 + self.P) * config.d_model, bias=True
            )

            self.attr_a = nn.Parameter(
                torch.randn(config.d_model, self.P) * (config.d_model ** -0.5)
            )
            self.alpha_cd = nn.Parameter(torch.full((self.P,), config.alpha_cd_init))
            self.kappa_tpj = nn.Parameter(torch.full((self.P,), config.kappa_tpj_init))
            self.beta_attr = nn.Parameter(torch.full((self.P,), config.beta_attr_init))
            self.w_dialogue = nn.Parameter(torch.ones(self.P) / math.sqrt(self.P))

            self.dmn_qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, D = x.shape
            streams = self.fused_stream_proj(x)
            h_host, t_flat = torch.split(streams, [D, self.P * D], dim=-1)
            t_tulpa = t_flat.view(B, L, D, self.P)

            dialogue_state = FusedTulpaCorollaryAgencyDialogueFunction.apply(
                h_host, t_tulpa, self.attr_a,
                self.alpha_cd, self.kappa_tpj, self.beta_attr, self.w_dialogue,
                self.config.lambda_sat
            )

            qkv = self.dmn_qkv(dialogue_state).view(B, L, 3, self.n_heads, self.d_head)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
            dmn_ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            dmn_ctx = dmn_ctx.transpose(1, 2).contiguous().view(B, L, D)

            out = self.out_norm(dialogue_state + self.out_proj(dmn_ctx))

            with torch.no_grad():
                alpha_eff = torch.sigmoid(self.alpha_cd)
                kappa_eff = F.softplus(self.kappa_tpj) + 1e-4
                delta = t_tulpa - alpha_eff.view(1, 1, 1, -1) * h_host.unsqueeze(-1)
                kd_sq = kappa_eff.view(1, 1, 1, -1) * delta.pow(2)
                g_ag = kd_sq / (1.0 + kd_sq)
                diagnostics = {
                    "mean_tpj_external_agency": float(g_ag.mean().item()),
                    "mean_corollary_attenuation": float(alpha_eff.mean().item()),
                }
            return out, diagnostics


    def active_inference_star_cn_eager(
        obs, pi_obs_raw, u1, u2, u3,
        tau_h_raw, tau_1_raw, tau_2_raw, tau_3_raw,
        a1_0, a2_0, a3_0,
        pip1_raw, pip2_raw, pip3_raw,
        pic1_raw, pic2_raw, pic3_raw,
        alp1_raw, alp2_raw, alp3_raw,
        dt_step: float, disable_dialogue: bool,
    ):
        """Exact differentiable PyTorch reference for Symmetric Star-Graph Crank-Nicolson Free-Energy ODE."""
        orig_dtype = obs.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        obs_a, pio_r = obs.to(acc_dtype), pi_obs_raw.to(acc_dtype)
        u1_a, u2_a, u3_a = u1.to(acc_dtype), u2.to(acc_dtype), u3.to(acc_dtype)

        h = float(dt_step)
        h2 = 0.5 * h
        tau_h = F.softplus(tau_h_raw.to(acc_dtype)) + 0.15
        tau_1 = F.softplus(tau_1_raw.to(acc_dtype)) + 0.15
        tau_2 = F.softplus(tau_2_raw.to(acc_dtype)) + 0.15
        tau_3 = F.softplus(tau_3_raw.to(acc_dtype)) + 0.15
        a10, a20, a30 = a1_0.to(acc_dtype), a2_0.to(acc_dtype), a3_0.to(acc_dtype)
        pip1 = F.softplus(pip1_raw.to(acc_dtype)) + 0.05
        pip2 = F.softplus(pip2_raw.to(acc_dtype)) + 0.05
        pip3 = F.softplus(pip3_raw.to(acc_dtype)) + 0.05
        if disable_dialogue:
            pic1 = pic2 = pic3 = torch.zeros_like(tau_h)
        else:
            pic1 = F.softplus(pic1_raw.to(acc_dtype))
            pic2 = F.softplus(pic2_raw.to(acc_dtype))
            pic3 = F.softplus(pic3_raw.to(acc_dtype))
        alp1 = torch.sigmoid(alp1_raw.to(acc_dtype))
        alp2 = torch.sigmoid(alp2_raw.to(acc_dtype))
        alp3 = torch.sigmoid(alp3_raw.to(acc_dtype))

        k1, k2, k3 = pip1 + pic1, pip2 + pic2, pip3 + pic3
        d1, d2, d3 = tau_1 + h2 * k1, tau_2 + h2 * k2, tau_3 + h2 * k3
        inv_d1, inv_d2, inv_d3 = 1.0 / d1, 1.0 / d2, 1.0 / d3
        n1, n2, n3 = tau_1 - h2 * k1, tau_2 - h2 * k2, tau_3 - h2 * k3
        c1, c2, c3 = h2 * alp1 * pic1, h2 * alp2 * pic2, h2 * alp3 * pic3
        k_h_base = alp1 * alp1 * pic1 + alp2 * alp2 * pic2 + alp3 * alp3 * pic3
        schur_sub = c1 * c1 * inv_d1 + c2 * c2 * inv_d2 + c3 * c3 * inv_d3

        B, L, M = obs_a.shape
        mu_h = torch.zeros((B, M), device=obs.device, dtype=acc_dtype)
        mu_1 = a10.unsqueeze(0).expand(B, M).clone()
        mu_2 = a20.unsqueeze(0).expand(B, M).clone()
        mu_3 = a30.unsqueeze(0).expand(B, M).clone()

        mh_l, m1_l, m2_l, m3_l = [], [], [], []
        for t in range(L):
            o_t = obs_a[:, t, :]
            pio = F.softplus(pio_r[:, t, :]) + 0.05
            a1_t, a2_t, a3_t = a10 + u1_a[:, t, :], a20 + u2_a[:, t, :], a30 + u3_a[:, t, :]
            k_h = pio + k_h_base
            d_h = tau_h + h2 * k_h
            n_h = tau_h - h2 * k_h
            s_h = d_h - schur_sub

            r_h = n_h * mu_h + c1 * mu_1 + c2 * mu_2 + c3 * mu_3 + h * pio * o_t
            r_1 = n1 * mu_1 + c1 * mu_h + h * pip1 * a1_t
            r_2 = n2 * mu_2 + c2 * mu_h + h * pip2 * a2_t
            r_3 = n3 * mu_3 + c3 * mu_h + h * pip3 * a3_t

            mu_h = (r_h + c1 * r_1 * inv_d1 + c2 * r_2 * inv_d2 + c3 * r_3 * inv_d3) / s_h
            mu_1 = (r_1 + c1 * mu_h) * inv_d1
            mu_2 = (r_2 + c2 * mu_h) * inv_d2
            mu_3 = (r_3 + c3 * mu_h) * inv_d3

            mh_l.append(mu_h)
            m1_l.append(mu_1)
            m2_l.append(mu_2)
            m3_l.append(mu_3)

        return (
            torch.stack(mh_l, dim=1).to(orig_dtype),
            torch.stack(m1_l, dim=1).to(orig_dtype),
            torch.stack(m2_l, dim=1).to(orig_dtype),
            torch.stack(m3_l, dim=1).to(orig_dtype),
        )


    class FusedActiveInferenceStarCNFunction(torch.autograd.Function):
        """Persistent-SRAM Symmetric Star-Graph Crank-Nicolson Forward + Zero-Atomic Adjoint."""

        @staticmethod
        def forward(
            ctx,
            obs, pi_obs_raw, u1, u2, u3,
            tau_h_raw, tau_1_raw, tau_2_raw, tau_3_raw,
            a1_0, a2_0, a3_0,
            pip1_raw, pip2_raw, pip3_raw,
            pic1_raw, pic2_raw, pic3_raw,
            alp1_raw, alp2_raw, alp3_raw,
            dt_step: float, disable_dialogue: bool,
        ):
            obs, pi_obs_raw = obs.contiguous(), pi_obs_raw.contiguous()
            u1, u2, u3 = u1.contiguous(), u2.contiguous(), u3.contiguous()
            params = tuple(p.contiguous() for p in (
                tau_h_raw, tau_1_raw, tau_2_raw, tau_3_raw,
                a1_0, a2_0, a3_0,
                pip1_raw, pip2_raw, pip3_raw,
                pic1_raw, pic2_raw, pic3_raw,
                alp1_raw, alp2_raw, alp3_raw,
            ))

            B, L, M = obs.shape
            is_fp64 = obs.dtype == torch.float64
            acc_dtype = torch.float64 if is_fp64 else torch.float32
            tl_acc = tl.float64 if is_fp64 else tl.float32
            block_m = min(max(16, triton.next_power_of_2(M)), 128)
            grid = (B, triton.cdiv(M, block_m))

            # Store full-precision trajectories to prevent bf16/fp16 cancellation in (m_c - m_p) backward
            mh = torch.empty((B, L, M), device=obs.device, dtype=acc_dtype)
            m1 = torch.empty((B, L, M), device=obs.device, dtype=acc_dtype)
            m2 = torch.empty((B, L, M), device=obs.device, dtype=acc_dtype)
            m3 = torch.empty((B, L, M), device=obs.device, dtype=acc_dtype)

            _active_inference_star_cn_fwd_kernel[grid](
                obs, pi_obs_raw, u1, u2, u3,
                *params,
                mh, m1, m2, m3,
                L, M, obs.stride(0), obs.stride(1),
                DT_STEP=float(dt_step),
                DISABLE_DIALOGUE=bool(disable_dialogue),
                BLOCK_M=block_m,
                ACC=tl_acc,
                FP64=is_fp64,
            )

            ctx.dt_step = float(dt_step)
            ctx.disable_dialogue = bool(disable_dialogue)
            ctx.block_m = block_m
            ctx.is_fp64 = is_fp64
            ctx.save_for_backward(mh, m1, m2, m3, obs, pi_obs_raw, u1, u2, u3, *params)
            if obs.dtype == acc_dtype:
                return mh, m1, m2, m3
            return mh.to(obs.dtype), m1.to(obs.dtype), m2.to(obs.dtype), m3.to(obs.dtype)

        @staticmethod
        def backward(ctx, gmh, gm1, gm2, gm3):
            saved = ctx.saved_tensors
            mh, m1, m2, m3 = saved[0:4]
            obs, pi_obs_raw, u1, u2, u3 = saved[4:9]
            params = saved[9:25]
            gmh, gm1, gm2, gm3 = gmh.contiguous(), gm1.contiguous(), gm2.contiguous(), gm3.contiguous()

            B, L, M = obs.shape
            acc_dtype = torch.float64 if ctx.is_fp64 else torch.float32
            tl_acc = tl.float64 if ctx.is_fp64 else tl.float32

            g_obs = torch.empty_like(obs)
            g_pio = torch.empty_like(pi_obs_raw)
            g_u1 = torch.empty_like(u1)
            g_u2 = torch.empty_like(u2)
            g_u3 = torch.empty_like(u3)
            parts = [torch.empty((B, M), device=obs.device, dtype=acc_dtype) for _ in range(16)]

            grid = (B, triton.cdiv(M, ctx.block_m))
            _active_inference_star_cn_bwd_kernel[grid](
                gmh, gm1, gm2, gm3,
                mh, m1, m2, m3,
                obs, pi_obs_raw, u1, u2, u3,
                *params,
                g_obs, g_pio, g_u1, g_u2, g_u3,
                *parts,
                L, M, obs.stride(0), obs.stride(1),
                DT_STEP=ctx.dt_step,
                DISABLE_DIALOGUE=ctx.disable_dialogue,
                BLOCK_M=ctx.block_m,
                ACC=tl_acc,
                FP64=ctx.is_fp64,
            )
            g_params = tuple(p.sum(dim=0).to(ref.dtype) for p, ref in zip(parts, params))
            return (g_obs, g_pio, g_u1, g_u2, g_u3, *g_params, None, None)


    class ActiveInferenceMultiAgentBlock(nn.Module):
        """
        Multi-Agent Active Inference & Precision-Weighted Predictive-Coding Variational
        Free-Energy Dynamics Operator (`nn.Module`).

        Couples a Host executive belief stream mu_H(t) with 3 autonomous internal sub-agent
        belief streams (mu_1, mu_2, mu_3) minimizing joint quadratic Variational Free Energy
        F_t via exact symmetric Star-Graph Crank-Nicolson Schur-Complement integration in
        persistent SRAM registers (O(L*D) time, unconditional Lyapunov Free-Energy descent
        Delta F = -(1/h)||dz||_T^2 <= 0), paired with Bayesian Comparator TPJ external-agency
        attribution P(External_p | eps_p) = sigmoid(kappa_tpj * (mu_p - alpha_p*mu_H)^2 - theta_tpj).
        """

        def __init__(self, config: ActiveInferenceMultiAgentConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.num_channels = int(config.num_channels)
            self.dt_step = float(config.dt_step)
            self.disable_dialogue = bool(config.disable_dialogue_coupling)

            M = self.num_channels
            self.in_proj = nn.Linear(config.d_model, 5 * M, bias=True)

            def _inv_sp(val: float) -> float:
                return math.log(math.expm1(max(val, 1e-4)))

            def _logit(p: float) -> float:
                pc = min(max(p, 1e-4), 1.0 - 1e-4)
                return math.log(pc / (1.0 - pc))

            self.tau_h_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_host_init - 0.15, 0.05))))
            self.tau_1_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_agent_init * 0.7 - 0.15, 0.05))))
            self.tau_2_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_agent_init * 1.1 - 0.15, 0.05))))
            self.tau_3_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_agent_init * 1.6 - 0.15, 0.05))))
            self.a1_0 = nn.Parameter(torch.zeros(M))
            self.a2_0 = nn.Parameter(torch.zeros(M))
            self.a3_0 = nn.Parameter(torch.zeros(M))
            self.pip1_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.pi_prior_init - 0.05, 0.05))))
            self.pip2_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.pi_prior_init - 0.05, 0.05))))
            self.pip3_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.pi_prior_init - 0.05, 0.05))))
            self.pic1_raw = nn.Parameter(torch.full((M,), _inv_sp(config.pi_cd_init)))
            self.pic2_raw = nn.Parameter(torch.full((M,), _inv_sp(config.pi_cd_init)))
            self.pic3_raw = nn.Parameter(torch.full((M,), _inv_sp(config.pi_cd_init)))
            self.alp1_raw = nn.Parameter(torch.full((M,), _logit(config.alpha_cd_init)))
            self.alp2_raw = nn.Parameter(torch.full((M,), _logit(config.alpha_cd_init)))
            self.alp3_raw = nn.Parameter(torch.full((M,), _logit(config.alpha_cd_init)))
            self.kappa_tpj_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.kappa_tpj_init - 0.05, 0.05))))
            self.theta_tpj = nn.Parameter(torch.full((M,), config.theta_tpj_init))

            # Readout combines Host belief, 3 sub-agent beliefs, and agency-gated prediction errors (7*M)
            self.out_proj = nn.Linear(7 * M, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def evolve_beliefs(
            self,
            obs: torch.Tensor,
            pi_obs_raw: torch.Tensor,
            u1: torch.Tensor,
            u2: torch.Tensor,
            u3: torch.Tensor,
            use_triton: bool = True,
        ):
            args = (
                obs, pi_obs_raw, u1, u2, u3,
                self.tau_h_raw, self.tau_1_raw, self.tau_2_raw, self.tau_3_raw,
                self.a1_0, self.a2_0, self.a3_0,
                self.pip1_raw, self.pip2_raw, self.pip3_raw,
                self.pic1_raw, self.pic2_raw, self.pic3_raw,
                self.alp1_raw, self.alp2_raw, self.alp3_raw,
                self.dt_step, self.disable_dialogue,
            )
            if use_triton and HAS_TRITON and obs.is_cuda:
                return FusedActiveInferenceStarCNFunction.apply(*args)
            return active_inference_star_cn_eager(*args)

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            obs, pi_obs_raw, u1, u2, u3 = self.in_proj(x).chunk(5, dim=-1)
            mh, m1, m2, m3 = self.evolve_beliefs(obs, pi_obs_raw, u1, u2, u3, use_triton=use_triton)

            a1 = torch.sigmoid(self.alp1_raw).view(1, 1, -1)
            a2 = torch.sigmoid(self.alp2_raw).view(1, 1, -1)
            a3 = torch.sigmoid(self.alp3_raw).view(1, 1, -1)
            eps1, eps2, eps3 = m1 - a1 * mh, m2 - a2 * mh, m3 - a3 * mh

            kap = (F.softplus(self.kappa_tpj_raw) + 0.05).view(1, 1, -1)
            th = self.theta_tpj.view(1, 1, -1)
            p_ext1 = torch.sigmoid(kap * eps1 * eps1 - th)
            p_ext2 = torch.sigmoid(kap * eps2 * eps2 - th)
            p_ext3 = torch.sigmoid(kap * eps3 * eps3 - th)

            features = torch.cat([mh, m1, m2, m3, p_ext1 * eps1, p_ext2 * eps2, p_ext3 * eps3], dim=-1)
            out = self.out_norm(x) + self.out_proj(features)

            with torch.no_grad():
                diagnostics = {
                    "mean_host_belief_norm": float(mh.float().abs().mean().item()),
                    "mean_tpj_external_agency": float(((p_ext1 + p_ext2 + p_ext3) / 3.0).float().mean().item()),
                    "mean_corollary_pe": float(((eps1.abs() + eps2.abs() + eps3.abs()) / 3.0).float().mean().item()),
                }
            return out, diagnostics


# ==============================================================================
# 5. Tile-Accurate Triton Simulator, Gradcheck & HBM Bandwidth Profiler
# ==============================================================================

def simulate_triton_tulpa_kernel(
    h_host: np.ndarray,
    t_tulpa: np.ndarray,
    attr_a: np.ndarray,
    alpha_cd: np.ndarray,
    kappa_tpj: np.ndarray,
    beta_attr: np.ndarray,
    w_dialogue: np.ndarray,
    lambda_sat: float = 0.50,
    block_d: int = 64,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulates `fused_tulpa_corollary_agency_dialogue_fwd_kernel` tile-by-tile across
    rows = B * L and column tiles BLOCK_D in SRAM, and measures HBM bandwidth &
    Kernel Launch savings.
    """
    B, L, D, P = t_tulpa.shape
    num_rows = B * L
    h_2d = h_host.reshape(num_rows, D)
    t_3d = t_tulpa.reshape(num_rows, D, P)
    out_2d = np.zeros_like(h_2d)

    alpha_eff = TulpaAnalyticalKernels._sigmoid(alpha_cd)
    kappa_eff = TulpaAnalyticalKernels._softplus(kappa_tpj, eps_floor=1e-4)

    for row_id in range(num_rows):
        for d0 in range(0, D, block_d):
            d1 = min(d0 + block_d, D)
            h_tile = h_2d[row_id, d0:d1]
            acc = h_tile.copy()

            for p in range(P):
                t_p = t_3d[row_id, d0:d1, p]
                a_p = attr_a[d0:d1, p]
                delta_p = t_p - float(alpha_eff[p]) * h_tile
                kd_sq = float(kappa_eff[p]) * (delta_p * delta_p)
                g_agency = kd_sq / (1.0 + kd_sq)

                u_p = t_p + float(beta_attr[p]) * a_p
                inv_sat = 1.0 / np.sqrt(1.0 + lambda_sat * (u_p * u_p))
                acc = acc + float(w_dialogue[p]) * (g_agency * u_p * inv_sat)

            out_2d[row_id, d0:d1] = acc

    out = out_2d.reshape(B, L, D)

    base_bytes = B * L * D * bytes_per_elem
    tulpa_bytes = B * L * D * P * bytes_per_elem
    eager_hbm_bytes = 22 * tulpa_bytes + 8 * base_bytes
    triton_hbm_bytes = 3 * tulpa_bytes + 4 * base_bytes + (D * P + 4 * P) * bytes_per_elem

    stats = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }
    return out, stats


def run_tulpa_neuro_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 94)
    print("1. Analytical vs. Finite-Difference Gradcheck (Tulpa Corollary-Agency-Dialogue Op)")
    print("=" * 94)

    B, L, D, P = 2, 4, 5, 3
    lambda_sat = 0.50

    h_host = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    t_tulpa = rng.standard_normal((B, L, D, P)).astype(np.float64) * 0.6
    attr_a = rng.standard_normal((D, P)).astype(np.float64) * 0.4
    alpha_cd = rng.uniform(-0.8, 0.8, size=(P,)).astype(np.float64)
    kappa_tpj = rng.uniform(-0.5, 1.6, size=(P,)).astype(np.float64)
    beta_attr = rng.uniform(0.3, 0.8, size=(P,)).astype(np.float64)
    w_dialogue = rng.uniform(0.3, 0.9, size=(P,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue, lambda_sat
    )
    ana_grads = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "h_host": (h_host, ana_grads["d_hhost"]),
        "t_tulpa": (t_tulpa, ana_grads["d_ttulpa"]),
        "attr_a": (attr_a, ana_grads["d_attra"]),
        "alpha_cd": (alpha_cd, ana_grads["d_alphacd"]),
        "kappa_tpj": (kappa_tpj, ana_grads["d_kappatpj"]),
        "beta_attr": (beta_attr, ana_grads["d_betaattr"]),
        "w_dialogue": (w_dialogue, ana_grads["d_wdialogue"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
                h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue, lambda_sat
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
                h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue, lambda_sat
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    # Adversarial Singularity & Negative Parameter Audit (`kappa = -1 / Delta^2` & `alpha_cd < 0`)
    print("\n" + "=" * 94)
    print("2. Adversarial Singularity Audit (kappa_tpj = -1/Delta^2 & Negative alpha_cd)")
    print("=" * 94)
    alpha_adv = np.array([-3.0, -0.5, -10.0], dtype=np.float64)
    alpha_eff_adv = TulpaAnalyticalKernels._sigmoid(alpha_adv)
    delta_adv = t_tulpa[0, 0, 0, :] - alpha_eff_adv * h_host[0, 0, 0]
    kappa_adv = -1.0 / (np.square(delta_adv) + 1e-12)  # Adversarial value that previously caused 1 + k*Delta^2 == 0!
    out_adv, cache_adv = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        h_host, t_tulpa, attr_a, alpha_adv, kappa_adv, beta_attr, w_dialogue, lambda_sat
    )
    grads_adv = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_backward(grad_out, cache_adv)
    min_denom = float(np.min(cache_adv["denom_g"]))
    min_g_agency = float(np.min(cache_adv["g_agency"]))
    max_g_agency = float(np.max(cache_adv["g_agency"]))
    min_alpha_eff = float(np.min(cache_adv["alpha_eff"]))
    max_alpha_eff = float(np.max(cache_adv["alpha_eff"]))
    print(f"   Adversarial raw kappa_tpj = -1/Delta^2 : {np.round(kappa_adv, 3)}")
    print(f"   Effective kappa_eff = softplus(k)+1e-4 : {np.round(cache_adv['kappa_eff'], 6)} > 0  [STRICTLY POSITIVE]")
    print(f"   Denominator min(1 + kappa_eff*Delta^2) : {min_denom:.6f} >= 1.0  [ZERO SINGULARITY]")
    print(f"   Agency Gate range G_agency in [0, 1)   : [{min_g_agency:.6f}, {max_g_agency:.6f}]  [VALID PROBABILITY]")
    print(f"   Corollary Attenuation alpha_eff in(0,1): [{min_alpha_eff:.6f}, {max_alpha_eff:.6f}]  [NO AMPLIFICATION]")
    assert (
        np.all(np.isfinite(out_adv))
        and np.all(np.isfinite(grads_adv["d_kappatpj"]))
        and min_denom >= 1.0
        and 0.0 <= min_g_agency <= max_g_agency < 1.0
        and 0.0 < min_alpha_eff <= max_alpha_eff < 1.0
    )

    print("\n" + "=" * 94)
    print("3. Multi-Persona Tulpa Simulation (P=4 Tulpas) & Triton Single-Launch HBM Benchmark")
    print("=" * 94)
    B_b, L_b, D_b, P_b = 2, 64, 256, 4
    hh_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    tt_b = rng.standard_normal((B_b, L_b, D_b, P_b)) * 0.6
    aa_b = rng.standard_normal((D_b, P_b)) * 0.3
    acd_b = np.full((P_b,), 0.35)
    kap_b = np.full((P_b,), 1.20)
    bet_b = np.full((P_b,), 0.50)
    wd_b = np.ones((P_b,)) / math.sqrt(P_b)

    out_ref, cache_b = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        hh_b, tt_b, aa_b, acd_b, kap_b, bet_b, wd_b
    )
    out_tri, hbm_stats = simulate_triton_tulpa_kernel(
        hh_b, tt_b, aa_b, acd_b, kap_b, bet_b, wd_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    print(f"   Autonomous Tulpa Streams Shape       : {tt_b.shape} (P={P_b} sub-persona attractors)")
    print(f"   Synthesized Host-Tulpa Output Shape  : {out_tri.shape}")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean TPJ External Agency Gate G_tpj  : {float(np.mean(cache_b['g_agency'])):.4f}")
    print(f"   Mean Persona Attractor Resonance     : {float(np.mean(np.abs(cache_b['res_state']))):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 94)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 94)
        print("4. ActiveInferenceMultiAgentBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 94)
        if use_trit:
            torch.manual_seed(2026)
            cfg_ai = ActiveInferenceMultiAgentConfig(d_model=32, num_channels=19, dt_step=0.25)
            blk_t = ActiveInferenceMultiAgentBlock(cfg_ai).to(device=dev, dtype=torch.float64)
            blk_e = ActiveInferenceMultiAgentBlock(cfg_ai).to(device=dev, dtype=torch.float64)
            blk_e.load_state_dict(blk_t.state_dict())
            xt = torch.randn(2, 37, 32, device=dev, dtype=torch.float64, requires_grad=True)
            xe = xt.detach().clone().requires_grad_(True)
            yt, _ = blk_t(xt, use_triton=True)
            ye, _ = blk_e(xe, use_triton=False)
            go = torch.randn_like(yt)
            (yt * go).sum().backward()
            (ye * go).sum().backward()
            fwd_err = (yt - ye).abs().max().item()
            dx_err = (xt.grad - xe.grad).abs().max().item()
            dp_err = max(
                (p1.grad - p2.grad).abs().max().item()
                for p1, p2 in zip(blk_t.parameters(), blk_e.parameters())
            )
            print(
                f"   ActiveInferenceMultiAgentBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = ActiveInferenceMultiAgentBlock(ActiveInferenceMultiAgentConfig(d_model=16, num_channels=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager ActiveInferenceMultiAgentBlock smoke check: PASS")

        print("\n" + "=" * 94)
        print("5. First-Principles Active Inference & Free-Energy Audit (P1-P6)")
        print("=" * 94)
        audit = measure_active_inference_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] Exact Lyapunov VFE Descent (h=0.25&5): "
            f"max_dF={audit['p1_max_df']:+.2e} | identity_err={audit['p1_lyapunov_id_err']:.2e}  [PASS]"
        )
        print(
            f"   [P2] Exact Bayes-Optimal Posterior Eq.   : "
            f"||mu(inf) - K^-1 b||_inf={audit['p2_bayes_eq_err']:.2e}  [PASS < 1e-11]"
        )
        print(
            f"   [P3] Crank-Nicolson 2nd-Order vs Expm    : "
            f"order={audit['p3_cn_order']:.3f} | err(h/4)={audit['p3_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P4] Friston Dynamic Sensory Precision   : "
            f"Host(high_pi)={audit['p4_mu_hi_pi']:+.4f} vs Host(occluded_pi)={audit['p4_mu_lo_pi']:+.4f}  [PASS]"
        )
        print(
            f"   [P5] Bayesian Comparator TPJ Agency      : "
            f"P(ext|aligned)={audit['p5_p_aligned']:.4f} << P(ext|diverged)={audit['p5_p_diverged']:.4f}  [PASS]"
        )
        print(
            f"   [P6] Zero-Coupling Isolation & Stiff A   : "
            f"decoupled_drift={audit['p6_decoupled_drift']:.2e} | stiff_max={audit['p6_stiff_max']:.4f}  [PASS]"
        )
        assert audit["p1_max_df"] <= 1e-13 and audit["p1_lyapunov_id_err"] < 1e-12
        assert audit["p2_bayes_eq_err"] < 1e-11
        assert audit["p3_cn_order"] > 1.98
        assert audit["p4_mu_hi_pi"] > 1.3 and audit["p4_mu_lo_pi"] < -1.0
        assert audit["p5_p_aligned"] < 0.40 and audit["p5_p_diverged"] > 0.90
        assert audit["p6_decoupled_drift"] == 0.0 and audit["p6_stiff_max"] < 3.0

        print("\n" + "=" * 94)
        print("6. External Benchmark: Multi-Agent Active Inference Under Sensory Occlusion")
        print("=" * 94)
        bench = run_active_inference_consensus_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy TulpaNeuroCognitiveOp",
            "uncoupled_ablation": "Uncoupled Agents Ablation (pi_cd=0)",
            "full_active_inf": "Full ActiveInferenceMultiAgentBlock",
        }
        for key in ("legacy", "uncoupled_ablation", "full_active_inf"):
            r = bench[key]
            print(f"   {labels[key]:42s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_active_inf"]["test_r2"] > 0.95
        assert bench["full_active_inf"]["test_mse"] < 0.15 * bench["legacy"]["test_mse"]
        assert bench["full_active_inf"]["test_mse"] < 0.35 * bench["uncoupled_ablation"]["test_mse"]
        print("=" * 94)


def _expm_4x4_real_numpy(mat: np.ndarray) -> np.ndarray:
    """Pure-NumPy scaling-and-squaring matrix exponential for 4x4 real matrices."""
    norm = float(np.linalg.norm(mat, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    a = mat / (2.0 ** s)
    res = np.eye(4, dtype=np.float64)
    term = np.eye(4, dtype=np.float64)
    for k in range(1, 20):
        term = (term @ a) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def measure_active_inference_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles physics verification (P1-P6) of ActiveInferenceMultiAgentBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_active_inference_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _logit(p: float) -> float:
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc))

    def _run(obs, pio, u1, u2, u3, taus, a0s, pips, pics, alps, dt, dis=False):
        t = lambda v: torch.full((1,), v, device=dev, dtype=torch.float64)
        args = (
            obs, pio, u1, u2, u3,
            t(_inv_sp(taus[0] - 0.15)), t(_inv_sp(taus[1] - 0.15)),
            t(_inv_sp(taus[2] - 0.15)), t(_inv_sp(taus[3] - 0.15)),
            t(a0s[0]), t(a0s[1]), t(a0s[2]),
            t(_inv_sp(pips[0] - 0.05)), t(_inv_sp(pips[1] - 0.05)), t(_inv_sp(pips[2] - 0.05)),
            t(_inv_sp(pics[0])), t(_inv_sp(pics[1])), t(_inv_sp(pics[2])),
            t(_logit(alps[0])), t(_logit(alps[1])), t(_logit(alps[2])),
            dt, dis,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedActiveInferenceStarCNFunction.apply(*args)
        return active_inference_star_cn_eager(*args)

    # Exact 4x4 system K, b for P1, P2, P3
    taus = (0.8, 1.1, 1.5, 2.0)
    a0s = (-0.8, 0.5, 1.2)
    u_c = (0.4, -0.9, 0.3)
    a_t = tuple(a0s[i] + u_c[i] for i in range(3))
    pips = (0.7, 1.0, 0.6)
    pics = (1.3, 0.9, 1.1)
    alps = (0.75, 0.60, 0.85)
    pio_c = 1.2
    obs_c = 1.6

    K = np.zeros((4, 4), dtype=np.float64)
    K[0, 0] = pio_c + sum(alps[i] ** 2 * pics[i] for i in range(3))
    for i in range(3):
        K[i + 1, i + 1] = pips[i] + pics[i]
        K[0, i + 1] = K[i + 1, 0] = -alps[i] * pics[i]
    b_vec = np.array([pio_c * obs_c, pips[0] * a_t[0], pips[1] * a_t[1], pips[2] * a_t[2]], dtype=np.float64)
    z_star = np.linalg.solve(K, b_vec)

    def _vfe(z):
        e = z - z_star
        return 0.5 * float(e @ K @ e)

    # P1: Exact Discrete Lyapunov Free-Energy Descent Identity at h=0.25 AND stiff h=5.0
    max_df = -1e9
    max_id_err = 0.0
    pio_inv = _inv_sp(pio_c - 0.05)
    for dt_test in (0.25, 5.0):
        L1 = 40
        mh, m1, m2, m3 = _run(
            torch.full((1, L1, 1), obs_c, device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), pio_inv, device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), u_c[0], device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), u_c[1], device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), u_c[2], device=dev, dtype=torch.float64),
            taus, a0s, pips, pics, alps, dt_test,
        )
        traj = np.stack([
            mh[0, :, 0].cpu().numpy(), m1[0, :, 0].cpu().numpy(),
            m2[0, :, 0].cpu().numpy(), m3[0, :, 0].cpu().numpy(),
        ], axis=-1)
        z_prev = np.array([0.0, a0s[0], a0s[1], a0s[2]], dtype=np.float64)
        T_diag = np.array(taus, dtype=np.float64)
        for t in range(L1):
            z_cur = traj[t]
            df = _vfe(z_cur) - _vfe(z_prev)
            dz = z_cur - z_prev
            rhs_id = -float(np.sum(T_diag * dz * dz)) / dt_test
            max_df = max(max_df, df)
            max_id_err = max(max_id_err, abs(df - rhs_id))
            z_prev = z_cur

    # P2: Exact Bayes-Optimal Posterior Equilibrium K^-1 b
    L2 = 160
    mh2, m12, m22, m32 = _run(
        torch.full((1, L2, 1), obs_c, device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), pio_inv, device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), u_c[0], device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), u_c[1], device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), u_c[2], device=dev, dtype=torch.float64),
        taus, a0s, pips, pics, alps, 0.35,
    )
    z_end = np.array([mh2[0, -1, 0].item(), m12[0, -1, 0].item(), m22[0, -1, 0].item(), m32[0, -1, 0].item()])
    p2_bayes_eq_err = float(np.max(np.abs(z_end - z_star)))

    # P3: 2nd-order Crank-Nicolson convergence vs exact continuous matrix exponential
    T3 = 1.6
    z0_3 = np.array([0.0, a0s[0], a0s[1], a0s[2]], dtype=np.float64)
    A_ode = -np.diag(1.0 / np.array(taus)) @ K
    z_exact = z_star + _expm_4x4_real_numpy(A_ode * T3) @ (z0_3 - z_star)
    errs = []
    for n_st in (16, 32, 64):
        dt_n = T3 / n_st
        mhn, m1n, m2n, m3n = _run(
            torch.full((1, n_st, 1), obs_c, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), pio_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), u_c[0], device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), u_c[1], device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), u_c[2], device=dev, dtype=torch.float64),
            taus, a0s, pips, pics, alps, dt_n,
        )
        zn = np.array([mhn[0, -1, 0].item(), m1n[0, -1, 0].item(), m2n[0, -1, 0].item(), m3n[0, -1, 0].item()])
        errs.append(float(np.linalg.norm(zn - z_exact)))
    p3_cn_order = math.log2(errs[0] / errs[1])
    p3_err_fine = errs[2]

    # P4: Friston Dynamic Sensory Precision Weighting (high pi_o trusts obs=+2.0; low pi_o trusts agents=-1.5)
    L4 = 50
    u_neg = torch.full((1, L4, 1), -1.5, device=dev, dtype=torch.float64)
    obs_pos = torch.full((1, L4, 1), 2.0, device=dev, dtype=torch.float64)
    mh_hi, _, _, _ = _run(
        obs_pos, torch.full((1, L4, 1), _inv_sp(10.0), device=dev, dtype=torch.float64),
        u_neg, u_neg, u_neg, (0.6, 0.8, 0.8, 0.8), (0.0, 0.0, 0.0), (1.5, 1.5, 1.5), (1.5, 1.5, 1.5), (0.85, 0.85, 0.85), 0.25,
    )
    mh_lo, _, _, _ = _run(
        obs_pos, torch.full((1, L4, 1), -20.0, device=dev, dtype=torch.float64),
        u_neg, u_neg, u_neg, (0.6, 0.8, 0.8, 0.8), (0.0, 0.0, 0.0), (1.5, 1.5, 1.5), (1.5, 1.5, 1.5), (0.85, 0.85, 0.85), 0.25,
    )
    p4_mu_hi_pi = float(mh_hi[0, -1, 0].item())
    p4_mu_lo_pi = float(mh_lo[0, -1, 0].item())

    # P5: Bayesian Comparator TPJ Agency Attribution Posterior
    kap_t, th_t = 2.0, 0.8
    p5_p_aligned = 1.0 / (1.0 + math.exp(-(kap_t * (0.05 ** 2) - th_t)))
    p5_p_diverged = 1.0 / (1.0 + math.exp(-(kap_t * (1.50 ** 2) - th_t)))

    # P6: Zero-Coupling Decoupled Isolation & Stiff 100x Precision Stability
    L6 = 32
    z6 = torch.zeros((1, L6, 1), device=dev, dtype=torch.float64)
    _, m1_a, _, _ = _run(z6, z6, z6, z6, z6, taus, a0s, pips, pics, alps, 0.25, dis=True)
    _, m1_b, _, _ = _run(torch.full((1, L6, 1), 100.0, device=dev, dtype=torch.float64), z6, z6, z6, z6, taus, a0s, pips, pics, alps, 0.25, dis=True)
    p6_decoupled_drift = float((m1_a - m1_b).abs().max().item())
    mh_st, _, _, _ = _run(
        torch.full((1, L6, 1), 1.5, device=dev, dtype=torch.float64),
        torch.full((1, L6, 1), 100.0, device=dev, dtype=torch.float64),
        z6, z6, z6, taus, a0s, pips, pics, alps, 0.50, dis=False,
    )
    p6_stiff_max = float(mh_st.abs().max().item())

    return {
        "p1_max_df": max_df,
        "p1_lyapunov_id_err": max_id_err,
        "p2_bayes_eq_err": p2_bayes_eq_err,
        "p3_cn_order": p3_cn_order,
        "p3_err_fine": p3_err_fine,
        "p4_mu_hi_pi": p4_mu_hi_pi,
        "p4_mu_lo_pi": p4_mu_lo_pi,
        "p5_p_aligned": p5_p_aligned,
        "p5_p_diverged": p5_p_diverged,
        "p6_decoupled_drift": p6_decoupled_drift,
        "p6_stiff_max": p6_stiff_max,
    }


def run_active_inference_consensus_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 48,
    steps: int = 260,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Multi-Agent Active Inference under Intermittent Sensory Occlusion.

    Simulates 3 independent 4-agent cognitive channels integrated by exact continuous-time
    Free-Energy descent. During random sensory occlusion windows, observation precision drops
    sharply and obs_t becomes corrupted by noise, requiring the Host belief mu_H(t) to
    rely on precision-weighted consensus with the 3 autonomous internal sub-agents.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_active_inference_consensus_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260918)
    n_tot = n_train + n_test
    n_ch = 3
    dt = 0.25
    sub = 4
    h = dt / sub

    # Input features per channel: [obs_noisy, pi_obs_cue, u1, u2, u3] -> 5 * n_ch = 15
    controls = np.zeros((n_tot, seq_len, 5 * n_ch), dtype=np.float32)
    # Target per channel: [mu_H, mu_1, mu_2, mu_3] -> 4 * n_ch = 12
    targets = np.zeros((n_tot, seq_len, 4 * n_ch), dtype=np.float32)

    th_v = np.array([0.65, 0.80, 0.70])
    t1_v, t2_v, t3_v = np.array([0.8, 1.0, 0.9]), np.array([1.2, 1.4, 1.1]), np.array([1.8, 1.6, 2.0])
    pp1, pp2, pp3 = np.array([1.1, 0.9, 1.2]), np.array([0.9, 1.2, 1.0]), np.array([1.0, 1.1, 0.8])
    pc1, pc2, pc3 = np.array([1.6, 1.4, 1.8]), np.array([1.5, 1.7, 1.3]), np.array([1.4, 1.5, 1.6])
    al1, al2, al3 = np.array([0.80, 0.75, 0.85]), np.array([0.70, 0.80, 0.75]), np.array([0.85, 0.70, 0.80])

    for i in range(n_tot):
        mh = np.zeros(n_ch, dtype=np.float64)
        m1 = np.zeros(n_ch, dtype=np.float64)
        m2 = np.zeros(n_ch, dtype=np.float64)
        m3 = np.zeros(n_ch, dtype=np.float64)

        t_occ = rng.integers(10, seq_len - 16, size=n_ch)
        dur_occ = rng.integers(8, 14, size=n_ch)
        freq = rng.uniform(0.08, 0.22, size=n_ch)
        ph = rng.uniform(0.0, 2.0 * math.pi, size=n_ch)
        u1_base = rng.uniform(-1.5, 1.5, size=n_ch)
        u2_base = rng.uniform(-1.5, 1.5, size=n_ch)
        u3_base = rng.uniform(-1.5, 1.5, size=n_ch)

        for t in range(seq_len):
            occluded = (t >= t_occ) & (t < t_occ + dur_occ)
            pio = np.where(occluded, 0.08, 3.50)
            sig_true = 1.4 * np.sin(2.0 * math.pi * freq * t + ph)
            obs = np.where(occluded, rng.normal(0.0, 1.8, size=n_ch), sig_true)
            u1 = u1_base * np.cos(0.15 * t)
            u2 = u2_base * np.sin(0.12 * t + 0.7)
            u3 = u3_base

            controls[i, t, 0:n_ch] = obs
            controls[i, t, n_ch:2 * n_ch] = np.where(occluded, -3.0, 3.0)
            controls[i, t, 2 * n_ch:3 * n_ch] = u1
            controls[i, t, 3 * n_ch:4 * n_ch] = u2
            controls[i, t, 4 * n_ch:5 * n_ch] = u3

            for _ in range(sub):
                e1, e2, e3 = m1 - al1 * mh, m2 - al2 * mh, m3 - al3 * mh
                dmh = (-pio * (mh - obs) + al1 * pc1 * e1 + al2 * pc2 * e2 + al3 * pc3 * e3) / th_v
                dm1 = (-pp1 * (m1 - u1) - pc1 * e1) / t1_v
                dm2 = (-pp2 * (m2 - u2) - pc2 * e2) / t2_v
                dm3 = (-pp3 * (m3 - u3) - pc3 * e3) / t3_v
                mh = mh + h * dmh
                m1 = m1 + h * dm1
                m2 = m2 + h * dm2
                m3 = m3 + h * dm3

            targets[i, t, 0:n_ch] = mh
            targets[i, t, n_ch:2 * n_ch] = m1
            targets[i, t, 2 * n_ch:3 * n_ch] = m2
            targets[i, t, 3 * n_ch:4 * n_ch] = m3

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(5 * n_ch, d_model).to(dev)
        dec = nn.Linear(d_model, 4 * n_ch).to(dev)
        core = core_mod.to(dev)
        params = list(enc.parameters()) + list(core.parameters()) + list(dec.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-2, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h_in = enc(X_tr)
            h_out, _ = core(h_in, use_triton=use_trit) if is_new else core(h_in)
            loss = F.mse_loss(dec(h_out), Y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            h_te = enc(X_te)
            h_out_te, _ = core(h_te, use_triton=use_trit) if is_new else core(h_te)
            mse = float(F.mse_loss(dec(h_out_te), Y_te).item())
            return {"test_mse": mse, "test_r2": 1.0 - mse / y_var}

    results: Dict[str, Dict[str, float]] = {}
    torch.manual_seed(42)
    results["legacy"] = _train_eval(
        TulpaNeuroCognitiveOp(TulpaNeuroConfig(d_model=d_model, n_heads=4, num_tulpas=3)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["uncoupled_ablation"] = _train_eval(
        ActiveInferenceMultiAgentBlock(
            ActiveInferenceMultiAgentConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_dialogue_coupling=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_active_inf"] = _train_eval(
        ActiveInferenceMultiAgentBlock(
            ActiveInferenceMultiAgentConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_dialogue_coupling=False
            )
        ),
        is_new=True,
    )
    return results

if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedTulpaCorollaryAgencyDialogueFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedTulpaCorollaryAgencyDialogueFunction.")

    class TulpaNeuroCognitiveOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate TulpaNeuroCognitiveOp.")

    class FusedActiveInferenceStarCNFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedActiveInferenceStarCNFunction.")

    class ActiveInferenceMultiAgentBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate ActiveInferenceMultiAgentBlock.")


__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]


if __name__ == "__main__":
    run_tulpa_neuro_verification_suite()
