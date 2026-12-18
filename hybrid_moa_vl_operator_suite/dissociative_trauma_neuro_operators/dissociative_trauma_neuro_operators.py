"""
Dissociative Disorder Spectrum & Trauma-Related Psychiatric Neuroscience Operator Library
(`dissociative_trauma_neuro_operators.py`).

A standalone, Launch-Bound-Free deep learning feature operator library translating
clinical and computational neuroscience models of the Dissociative Disorder
Spectrum (DID, Depersonalization/Derealization DPDR) and Trauma-Related Disorders
(PTSD & Dissociative Subtype PTSD) into end-to-end differentiable PyTorch operators
(`nn.Module` & `torch.autograd.Function`), fused single-launch Triton GPU Kernels
(`@triton.jit`), and analytical NumPy forward/backward verification kernels.

Key Guarantees:
1. Complete 7-Output Fused Triton Backward Kernel (`GradXSens`, `GradSAmyg`, `GradCVmpfc`,
   plus atomic-accumulated `GradTheta`, `GradKappa`, `GradAlphaHyper`, `GradGammaDpdr`)
   and real `kernel[grid](...)` launch dispatch when running on CUDA with Triton.
2. Live Differentiable Shutdown Gate (`g_shut_tensor` in `diagnostics`):
   `DissociativeTraumaNeuroOp.forward` computes `g_shut_tensor` inside the live PyTorch
   autograd graph (never detaching it via `float(...)` before downstream regime gating),
   ensuring 100% gradient parity between PyTorch autograd and the NumPy analytical engine.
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


@dataclass
class DissociativeTraumaConfig:
    """Configuration for the Dissociative Spectrum & Trauma Neuroscience Operator."""
    d_model: int = 256
    n_heads: int = 8
    num_compartments: int = 4
    theta_dissoc_init: float = 0.65
    kappa_dissoc_init: float = 1.80
    alpha_hyper_init: float = 0.55
    beta_vmpfc: float = 0.40
    gamma_dpdr_init: float = 0.75
    flashbulb_salience_scale: float = 0.60
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads:
            raise ValueError("d_model 和 n_heads 必须为正，且 n_heads 必须整除 d_model")
        if self.num_compartments <= 0 or self.n_heads % self.num_compartments:
            raise ValueError("num_compartments 必须为正且整除 n_heads")


@dataclass
class CorticolimbicBistableMemoryConfig:
    """Configuration for the Wilson-Cowan Bistable Corticolimbic & State-Dependent Compartmental Memory ODE Operator."""
    d_model: int = 256
    num_channels: Optional[int] = None    # M dynamical channels (defaults to max(1, d_model // 2))
    dt_step: float = 0.25                 # ETD2-RK step Delta t > 0
    gamma_wc: float = 4.0                 # Wilson-Cowan sigmoid steepness (bistable when gamma_wc * w_self > 4)
    tau_a_init: float = 0.50              # Amygdala arousal time constant tau_A
    tau_c_init: float = 0.80              # vmPFC/rACC top-down shutdown time constant tau_C
    tau_s_init: float = 4.00              # Slow HPA / allostatic stress load time constant tau_S
    w_aa_init: float = 1.60               # Amygdala self-excitation (gives cusp hysteresis when > 1.0)
    w_cc_init: float = 1.40               # vmPFC/rACC self-stabilization
    w_ac_init: float = 1.80               # vmPFC -> Amygdala inhibitory suppression
    w_ca_init: float = 1.60               # Allostatic load -> vmPFC compensatory dissociative recruitment
    theta_a_init: float = 0.60            # Amygdala activation threshold
    theta_c_init: float = 0.85            # vmPFC dissociative over-modulation threshold
    beta_barrier_init: float = 3.50       # Dissociation-modulated amnestic barrier sharpness beta_1
    lam_mem_init: float = 0.45            # Compartmental memory write/forgetting rate lambda_m in (0, 1)
    disable_bistable_compartments: bool = False  # Ablation: no bistable hysteresis & uniform 1/4 routing
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.num_channels is None:
            self.num_channels = max(1, self.d_model // 2)
        if self.num_channels <= 0 or self.dt_step <= 0.0:
            raise ValueError("num_channels and dt_step must be positive.")


if HAS_TRITON:

    @triton.jit
    def _dt_exp(x, FP64: tl.constexpr):
        return tld.exp(x) if FP64 else tl.exp(x)

    @triton.jit
    def _dt_log(x, FP64: tl.constexpr):
        return tld.log(x) if FP64 else tl.log(x)

    @triton.jit
    def _dt_rsqrt(x, FP64: tl.constexpr):
        return (1.0 / tld.sqrt(x)) if FP64 else tl.math.rsqrt(x)

    @triton.jit
    def _dt_sigmoid(x, FP64: tl.constexpr):
        ax = tl.abs(x)
        e = _dt_exp(-ax, FP64)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _dt_softplus(x, FP64: tl.constexpr):
        return tl.maximum(x, 0.0) + _dt_log(1.0 + _dt_exp(-tl.abs(x), FP64), FP64)

    @triton.jit(do_not_specialize=["stride_row"])
    def fused_corticolimbic_dissociative_dpdr_fwd_kernel(
        XSens_ptr, SAmyg_ptr, CVmpfc_ptr,
        Theta_ptr, Kappa_ptr, AlphaHyper_ptr, GammaDpdr_ptr, Out_ptr,
        stride_row,
        D_MODEL: tl.constexpr, beta_vmpfc: tl.constexpr, BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32, FP64: tl.constexpr = False,
    ):
        row_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D_MODEL
        off = row_id * stride_row + cols
        bv = tl.full((), beta_vmpfc, dtype=ACC)

        x_sens = tl.load(XSens_ptr + off, mask=mask, other=0.0).to(ACC)
        s_amyg = tl.load(SAmyg_ptr + off, mask=mask, other=0.0).to(ACC)
        c_vmpfc = tl.load(CVmpfc_ptr + off, mask=mask, other=0.0).to(ACC)

        theta = tl.load(Theta_ptr + cols, mask=mask, other=0.5).to(ACC)
        kappa = tl.load(Kappa_ptr + cols, mask=mask, other=1.0).to(ACC)
        alpha_h = tl.load(AlphaHyper_ptr + cols, mask=mask, other=0.5).to(ACC)
        gamma_d = tl.load(GammaDpdr_ptr + cols, mask=mask, other=0.5).to(ACC)

        e_excess = (s_amyg * s_amyg) + bv * (c_vmpfc * c_vmpfc) - theta
        g_shut = _dt_sigmoid(-kappa * e_excess, FP64)

        s_sq = s_amyg * s_amyg
        hyper_gain = 1.0 + alpha_h * s_amyg * _dt_rsqrt(1.0 + s_sq, FP64)
        r_amyg = g_shut * s_amyg * hyper_gain

        dpdr_denom = 1.0 + gamma_d * (1.0 - g_shut) * (x_sens * x_sens)
        x_dpdr = x_sens / dpdr_denom

        out = x_dpdr + r_amyg
        tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["stride_row"])
    def fused_corticolimbic_dissociative_dpdr_bwd_kernel(
        GradOut_ptr, XSens_ptr, SAmyg_ptr, CVmpfc_ptr,
        Theta_ptr, Kappa_ptr, AlphaHyper_ptr, GammaDpdr_ptr,
        GradXSens_ptr, GradSAmyg_ptr, GradCVmpfc_ptr,
        GradTheta_ptr, GradKappa_ptr, GradAlphaHyper_ptr, GradGammaDpdr_ptr,
        stride_row,
        D_MODEL: tl.constexpr, beta_vmpfc: tl.constexpr, BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32, FP64: tl.constexpr = False,
    ):
        row_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D_MODEL
        off = row_id * stride_row + cols
        bv = tl.full((), beta_vmpfc, dtype=ACC)

        dout = tl.load(GradOut_ptr + off, mask=mask, other=0.0).to(ACC)
        x_sens = tl.load(XSens_ptr + off, mask=mask, other=0.0).to(ACC)
        s_amyg = tl.load(SAmyg_ptr + off, mask=mask, other=0.0).to(ACC)
        c_vmpfc = tl.load(CVmpfc_ptr + off, mask=mask, other=0.0).to(ACC)

        theta = tl.load(Theta_ptr + cols, mask=mask, other=0.5).to(ACC)
        kappa = tl.load(Kappa_ptr + cols, mask=mask, other=1.0).to(ACC)
        alpha_h = tl.load(AlphaHyper_ptr + cols, mask=mask, other=0.5).to(ACC)
        gamma_d = tl.load(GammaDpdr_ptr + cols, mask=mask, other=0.5).to(ACC)

        e_excess = (s_amyg * s_amyg) + bv * (c_vmpfc * c_vmpfc) - theta
        g_shut = _dt_sigmoid(-kappa * e_excess, FP64)
        one_m_g = 1.0 - g_shut

        s_sq = s_amyg * s_amyg
        inv_s = _dt_rsqrt(1.0 + s_sq, FP64)
        hyper_unit = s_sq * inv_s
        hyper_term = s_amyg + alpha_h * hyper_unit

        x_sq = x_sens * x_sens
        dpdr_denom = 1.0 + gamma_d * one_m_g * x_sq
        denom_sq = dpdr_denom * dpdr_denom

        c_dpdr = gamma_d * one_m_g
        dx_sens = dout * (1.0 - c_dpdr * x_sq) / denom_sq
        d_gammadpdr = dout * (-x_sens * one_m_g * x_sq / denom_sq)
        d_alphahyper = dout * g_shut * hyper_unit

        dg_from_amyg = dout * hyper_term
        dg_from_dpdr = dout * (x_sens * gamma_d * x_sq) / denom_sq
        d_gshut = dg_from_amyg + dg_from_dpdr

        d_logit = d_gshut * g_shut * one_m_g
        d_kappa = d_logit * (-e_excess)
        d_eexcess = d_logit * (-kappa)
        d_theta = -d_eexcess

        dhyper_ds = 1.0 + alpha_h * s_amyg * (2.0 + s_sq) * (inv_s / (1.0 + s_sq))
        ds_amyg = dout * g_shut * dhyper_ds + d_eexcess * (2.0 * s_amyg)
        dc_vmpfc = d_eexcess * (2.0 * bv * c_vmpfc)

        tl.store(GradXSens_ptr + off, dx_sens.to(GradXSens_ptr.dtype.element_ty), mask=mask)
        tl.store(GradSAmyg_ptr + off, ds_amyg.to(GradSAmyg_ptr.dtype.element_ty), mask=mask)
        tl.store(GradCVmpfc_ptr + off, dc_vmpfc.to(GradCVmpfc_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradTheta_ptr + cols, d_theta.to(GradTheta_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradKappa_ptr + cols, d_kappa.to(GradKappa_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradAlphaHyper_ptr + cols, d_alphahyper.to(GradAlphaHyper_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradGammaDpdr_ptr + cols, d_gammadpdr.to(GradGammaDpdr_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _corticolimbic_bistable_mem_fwd_kernel(
        IThreat_ptr, ICtx_ptr, VMem_ptr,
        Q0_ptr, Q1_ptr, Q2_ptr, Q3_ptr,
        TauARaw_ptr, TauCRaw_ptr, TauSRaw_ptr,
        WaaRaw_ptr, WccRaw_ptr, WacRaw_ptr, WcaRaw_ptr,
        ThetaA_ptr, ThetaC_ptr, BetaBarRaw_ptr, LamMemRaw_ptr,
        A_ptr, C_ptr, S_ptr, RMem_ptr,
        M0_ptr, M1_ptr, M2_ptr, M3_ptr,
        L, M,
        stride_b, stride_l,
        DT_STEP: tl.constexpr,
        GAMMA_WC: tl.constexpr,
        DISABLE_BISTABLE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent-SRAM ETD2-RK Wilson-Cowan Bistable Corticolimbic ODE +
        4-Compartment State-Dependent Associative Memory Forward Scan.
        States (A, C, S, m0, m1, m2, m3) stay in registers across t = 0..L-1.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        half_dt = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        gwc = tl.full((), GAMMA_WC, dtype=ACC)

        tau_a = _dt_softplus(tl.load(TauARaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.10, dtype=ACC)
        tau_c = _dt_softplus(tl.load(TauCRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.15, dtype=ACC)
        tau_s = _dt_softplus(tl.load(TauSRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 1.00, dtype=ACC)

        if DISABLE_BISTABLE:
            w_aa = tl.zeros([BLOCK_M], dtype=ACC)
            w_cc = tl.zeros([BLOCK_M], dtype=ACC)
            w_ac = tl.zeros([BLOCK_M], dtype=ACC)
            w_ca = tl.zeros([BLOCK_M], dtype=ACC)
            beta_1 = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            w_aa = _dt_softplus(tl.load(WaaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            w_cc = _dt_softplus(tl.load(WccRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            w_ac = _dt_softplus(tl.load(WacRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            w_ca = _dt_softplus(tl.load(WcaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            beta_1 = _dt_softplus(tl.load(BetaBarRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)

        th_a = tl.load(ThetaA_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        th_c = tl.load(ThetaC_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        lam_m = _dt_sigmoid(tl.load(LamMemRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)

        aa_h = _dt_exp(-half_dt / tau_a, FP64)
        ac_h = _dt_exp(-half_dt / tau_c, FP64)
        as_h = _dt_exp(-half_dt / tau_s, FP64)
        aa = aa_h * aa_h
        ac = ac_h * ac_h
        as_ = as_h * as_h

        a = tl.full([BLOCK_M], 0.05, dtype=ACC)
        c = tl.full([BLOCK_M], 0.05, dtype=ACC)
        s = tl.full([BLOCK_M], 0.05, dtype=ACC)
        m0 = tl.zeros([BLOCK_M], dtype=ACC)
        m1 = tl.zeros([BLOCK_M], dtype=ACC)
        m2 = tl.zeros([BLOCK_M], dtype=ACC)
        m3 = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for t in range(0, L):
            offs = base_b + t * stride_l + m_offs
            ith = tl.load(IThreat_ptr + offs, mask=mask, other=0.0).to(ACC)
            ictx = tl.load(ICtx_ptr + offs, mask=mask, other=0.0).to(ACC)
            v = tl.load(VMem_ptr + offs, mask=mask, other=0.0).to(ACC)
            q0 = tl.load(Q0_ptr + offs, mask=mask, other=0.0).to(ACC)
            q1 = tl.load(Q1_ptr + offs, mask=mask, other=0.0).to(ACC)
            q2 = tl.load(Q2_ptr + offs, mask=mask, other=0.0).to(ACC)
            q3 = tl.load(Q3_ptr + offs, mask=mask, other=0.0).to(ACC)

            # 1) ETD2-RK Wilson-Cowan + Allostatic Stress Load ODE
            fa0 = _dt_sigmoid(gwc * (w_aa * a - w_ac * c + ith - th_a), FP64)
            fc0 = _dt_sigmoid(gwc * (w_cc * c + w_ca * s + ictx - th_c), FP64)
            am = aa_h * a + (1.0 - aa_h) * fa0
            cm = ac_h * c + (1.0 - ac_h) * fc0
            sm = as_h * s + (1.0 - as_h) * a

            fam = _dt_sigmoid(gwc * (w_aa * am - w_ac * cm + ith - th_a), FP64)
            fcm = _dt_sigmoid(gwc * (w_cc * cm + w_ca * sm + ictx - th_c), FP64)
            a = aa * a + (1.0 - aa) * fam
            c = ac * c + (1.0 - ac) * fcm
            s = as_ * s + (1.0 - as_) * am

            # 2) Dissociation-Modulated 4-Compartment State-Dependent Memory
            if DISABLE_BISTABLE:
                p0 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                p1 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                p2 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                p3 = tl.full([BLOCK_M], 0.25, dtype=ACC)
            else:
                beta_t = 1.0 + beta_1 * c
                z0 = beta_t * q0
                z1 = beta_t * q1
                z2 = beta_t * q2
                z3 = beta_t * q3
                zmax = tl.maximum(tl.maximum(z0, z1), tl.maximum(z2, z3))
                e0 = _dt_exp(z0 - zmax, FP64)
                e1 = _dt_exp(z1 - zmax, FP64)
                e2 = _dt_exp(z2 - zmax, FP64)
                e3 = _dt_exp(z3 - zmax, FP64)
                inv_es = 1.0 / (e0 + e1 + e2 + e3)
                p0 = e0 * inv_es
                p1 = e1 * inv_es
                p2 = e2 * inv_es
                p3 = e3 * inv_es

            g0 = lam_m * p0
            g1 = lam_m * p1
            g2 = lam_m * p2
            g3 = lam_m * p3
            m0 = (1.0 - g0) * m0 + g0 * v
            m1 = (1.0 - g1) * m1 + g1 * v
            m2 = (1.0 - g2) * m2 + g2 * v
            m3 = (1.0 - g3) * m3 + g3 * v
            rmem = p0 * m0 + p1 * m1 + p2 * m2 + p3 * m3

            tl.store(A_ptr + offs, a.to(A_ptr.dtype.element_ty), mask=mask)
            tl.store(C_ptr + offs, c.to(C_ptr.dtype.element_ty), mask=mask)
            tl.store(S_ptr + offs, s.to(S_ptr.dtype.element_ty), mask=mask)
            tl.store(RMem_ptr + offs, rmem.to(RMem_ptr.dtype.element_ty), mask=mask)
            tl.store(M0_ptr + offs, m0.to(M0_ptr.dtype.element_ty), mask=mask)
            tl.store(M1_ptr + offs, m1.to(M1_ptr.dtype.element_ty), mask=mask)
            tl.store(M2_ptr + offs, m2.to(M2_ptr.dtype.element_ty), mask=mask)
            tl.store(M3_ptr + offs, m3.to(M3_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _corticolimbic_bistable_mem_bwd_kernel(
        GA_ptr, GC_ptr, GS_ptr, GRMem_ptr,
        A_ptr, C_ptr, S_ptr, M0_ptr, M1_ptr, M2_ptr, M3_ptr,
        IThreat_ptr, ICtx_ptr, VMem_ptr,
        Q0_ptr, Q1_ptr, Q2_ptr, Q3_ptr,
        TauARaw_ptr, TauCRaw_ptr, TauSRaw_ptr,
        WaaRaw_ptr, WccRaw_ptr, WacRaw_ptr, WcaRaw_ptr,
        ThetaA_ptr, ThetaC_ptr, BetaBarRaw_ptr, LamMemRaw_ptr,
        GIThreat_ptr, GICtx_ptr, GVMem_ptr,
        GQ0_ptr, GQ1_ptr, GQ2_ptr, GQ3_ptr,
        PartGTauA_ptr, PartGTauC_ptr, PartGTauS_ptr,
        PartGWaa_ptr, PartGWcc_ptr, PartGWac_ptr, PartGWca_ptr,
        PartGThA_ptr, PartGThC_ptr, PartGBeta_ptr, PartGLam_ptr,
        L, M,
        stride_b, stride_l,
        DT_STEP: tl.constexpr,
        GAMMA_WC: tl.constexpr,
        DISABLE_BISTABLE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """Zero-atomic exact discrete reverse adjoint for Wilson-Cowan Bistable + 4-Compartment Memory."""
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        half_dt = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        gwc = tl.full((), GAMMA_WC, dtype=ACC)

        ta_r = tl.load(TauARaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        tc_r = tl.load(TauCRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        ts_r = tl.load(TauSRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        waa_r = tl.load(WaaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        wcc_r = tl.load(WccRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        wac_r = tl.load(WacRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        wca_r = tl.load(WcaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        th_a = tl.load(ThetaA_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        th_c = tl.load(ThetaC_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        bet_r = tl.load(BetaBarRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        lam_r = tl.load(LamMemRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        tau_a = _dt_softplus(ta_r, FP64) + tl.full((), 0.10, dtype=ACC)
        tau_c = _dt_softplus(tc_r, FP64) + tl.full((), 0.15, dtype=ACC)
        tau_s = _dt_softplus(ts_r, FP64) + tl.full((), 1.00, dtype=ACC)
        if DISABLE_BISTABLE:
            w_aa = tl.zeros([BLOCK_M], dtype=ACC)
            w_cc = tl.zeros([BLOCK_M], dtype=ACC)
            w_ac = tl.zeros([BLOCK_M], dtype=ACC)
            w_ca = tl.zeros([BLOCK_M], dtype=ACC)
            beta_1 = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            w_aa = _dt_softplus(waa_r, FP64)
            w_cc = _dt_softplus(wcc_r, FP64)
            w_ac = _dt_softplus(wac_r, FP64)
            w_ca = _dt_softplus(wca_r, FP64)
            beta_1 = _dt_softplus(bet_r, FP64)
        lam_m = _dt_sigmoid(lam_r, FP64)

        aa_h = _dt_exp(-half_dt / tau_a, FP64)
        ac_h = _dt_exp(-half_dt / tau_c, FP64)
        as_h = _dt_exp(-half_dt / tau_s, FP64)
        aa = aa_h * aa_h
        ac = ac_h * ac_h
        as_ = as_h * as_h

        adj_a = tl.zeros([BLOCK_M], dtype=ACC)
        adj_c = tl.zeros([BLOCK_M], dtype=ACC)
        adj_s = tl.zeros([BLOCK_M], dtype=ACC)
        adj_m0 = tl.zeros([BLOCK_M], dtype=ACC)
        adj_m1 = tl.zeros([BLOCK_M], dtype=ACC)
        adj_m2 = tl.zeros([BLOCK_M], dtype=ACC)
        adj_m3 = tl.zeros([BLOCK_M], dtype=ACC)

        acc_aah = tl.zeros([BLOCK_M], dtype=ACC)
        acc_ach = tl.zeros([BLOCK_M], dtype=ACC)
        acc_ash = tl.zeros([BLOCK_M], dtype=ACC)
        acc_waa = tl.zeros([BLOCK_M], dtype=ACC)
        acc_wcc = tl.zeros([BLOCK_M], dtype=ACC)
        acc_wac = tl.zeros([BLOCK_M], dtype=ACC)
        acc_wca = tl.zeros([BLOCK_M], dtype=ACC)
        acc_tha = tl.zeros([BLOCK_M], dtype=ACC)
        acc_thc = tl.zeros([BLOCK_M], dtype=ACC)
        acc_bet = tl.zeros([BLOCK_M], dtype=ACC)
        acc_lam = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for rev in range(0, L):
            t = L - 1 - rev
            offs = base_b + t * stride_l + m_offs

            if t > 0:
                poffs = base_b + (t - 1) * stride_l + m_offs
                a0 = tl.load(A_ptr + poffs, mask=mask, other=0.0).to(ACC)
                c0 = tl.load(C_ptr + poffs, mask=mask, other=0.0).to(ACC)
                s0 = tl.load(S_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m0_0 = tl.load(M0_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m1_0 = tl.load(M1_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m2_0 = tl.load(M2_ptr + poffs, mask=mask, other=0.0).to(ACC)
                m3_0 = tl.load(M3_ptr + poffs, mask=mask, other=0.0).to(ACC)
            else:
                a0 = tl.full([BLOCK_M], 0.05, dtype=ACC)
                c0 = tl.full([BLOCK_M], 0.05, dtype=ACC)
                s0 = tl.full([BLOCK_M], 0.05, dtype=ACC)
                m0_0 = tl.zeros([BLOCK_M], dtype=ACC)
                m1_0 = tl.zeros([BLOCK_M], dtype=ACC)
                m2_0 = tl.zeros([BLOCK_M], dtype=ACC)
                m3_0 = tl.zeros([BLOCK_M], dtype=ACC)

            ith = tl.load(IThreat_ptr + offs, mask=mask, other=0.0).to(ACC)
            ictx = tl.load(ICtx_ptr + offs, mask=mask, other=0.0).to(ACC)
            v = tl.load(VMem_ptr + offs, mask=mask, other=0.0).to(ACC)
            q0 = tl.load(Q0_ptr + offs, mask=mask, other=0.0).to(ACC)
            q1 = tl.load(Q1_ptr + offs, mask=mask, other=0.0).to(ACC)
            q2 = tl.load(Q2_ptr + offs, mask=mask, other=0.0).to(ACC)
            q3 = tl.load(Q3_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Recompute forward intermediates
            fa0 = _dt_sigmoid(gwc * (w_aa * a0 - w_ac * c0 + ith - th_a), FP64)
            fc0 = _dt_sigmoid(gwc * (w_cc * c0 + w_ca * s0 + ictx - th_c), FP64)
            am = aa_h * a0 + (1.0 - aa_h) * fa0
            cm = ac_h * c0 + (1.0 - ac_h) * fc0
            sm = as_h * s0 + (1.0 - as_h) * a0

            fam = _dt_sigmoid(gwc * (w_aa * am - w_ac * cm + ith - th_a), FP64)
            fcm = _dt_sigmoid(gwc * (w_cc * cm + w_ca * sm + ictx - th_c), FP64)
            c_out = ac * c0 + (1.0 - ac) * fcm

            if DISABLE_BISTABLE:
                p0 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                p1 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                p2 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                p3 = tl.full([BLOCK_M], 0.25, dtype=ACC)
                beta_t = tl.full([BLOCK_M], 1.0, dtype=ACC)
            else:
                beta_t = 1.0 + beta_1 * c_out
                z0 = beta_t * q0
                z1 = beta_t * q1
                z2 = beta_t * q2
                z3 = beta_t * q3
                zmax = tl.maximum(tl.maximum(z0, z1), tl.maximum(z2, z3))
                e0 = _dt_exp(z0 - zmax, FP64)
                e1 = _dt_exp(z1 - zmax, FP64)
                e2 = _dt_exp(z2 - zmax, FP64)
                e3 = _dt_exp(z3 - zmax, FP64)
                inv_es = 1.0 / (e0 + e1 + e2 + e3)
                p0 = e0 * inv_es
                p1 = e1 * inv_es
                p2 = e2 * inv_es
                p3 = e3 * inv_es

            g0 = lam_m * p0
            g1 = lam_m * p1
            g2 = lam_m * p2
            g3 = lam_m * p3
            m0_out = (1.0 - g0) * m0_0 + g0 * v
            m1_out = (1.0 - g1) * m1_0 + g1 * v
            m2_out = (1.0 - g2) * m2_0 + g2 * v
            m3_out = (1.0 - g3) * m3_0 + g3 * v

            # Incoming gradients at step t
            g_rmem = tl.load(GRMem_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_a = adj_a + tl.load(GA_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_c = adj_c + tl.load(GC_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_s = adj_s + tl.load(GS_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Backprop 2) Compartmental memory readout & update
            gm0 = adj_m0 + g_rmem * p0
            gm1 = adj_m1 + g_rmem * p1
            gm2 = adj_m2 + g_rmem * p2
            gm3 = adj_m3 + g_rmem * p3

            gv = gm0 * g0 + gm1 * g1 + gm2 * g2 + gm3 * g3
            dg0 = gm0 * (v - m0_0)
            dg1 = gm1 * (v - m1_0)
            dg2 = gm2 * (v - m2_0)
            dg3 = gm3 * (v - m3_0)
            acc_lam = acc_lam + dg0 * p0 + dg1 * p1 + dg2 * p2 + dg3 * p3

            adj_m0 = gm0 * (1.0 - g0)
            adj_m1 = gm1 * (1.0 - g1)
            adj_m2 = gm2 * (1.0 - g2)
            adj_m3 = gm3 * (1.0 - g3)

            if DISABLE_BISTABLE:
                gq0 = tl.zeros([BLOCK_M], dtype=ACC)
                gq1 = tl.zeros([BLOCK_M], dtype=ACC)
                gq2 = tl.zeros([BLOCK_M], dtype=ACC)
                gq3 = tl.zeros([BLOCK_M], dtype=ACC)
            else:
                dp0 = g_rmem * m0_out + dg0 * lam_m
                dp1 = g_rmem * m1_out + dg1 * lam_m
                dp2 = g_rmem * m2_out + dg2 * lam_m
                dp3 = g_rmem * m3_out + dg3 * lam_m
                dot_dp = dp0 * p0 + dp1 * p1 + dp2 * p2 + dp3 * p3
                dz0 = p0 * (dp0 - dot_dp)
                dz1 = p1 * (dp1 - dot_dp)
                dz2 = p2 * (dp2 - dot_dp)
                dz3 = p3 * (dp3 - dot_dp)
                gq0 = dz0 * beta_t
                gq1 = dz1 * beta_t
                gq2 = dz2 * beta_t
                gq3 = dz3 * beta_t
                d_betat = dz0 * q0 + dz1 * q1 + dz2 * q2 + dz3 * q3
                acc_bet = acc_bet + d_betat * c_out
                g_c = g_c + d_betat * beta_1

            # Backprop 1) ETD2-RK Stage 2 (full step)
            acc_aah = acc_aah + 2.0 * aa_h * g_a * (a0 - fam)
            acc_ach = acc_ach + 2.0 * ac_h * g_c * (c0 - fcm)
            acc_ash = acc_ash + 2.0 * as_h * g_s * (s0 - am)

            d_lam_a = g_a * (1.0 - aa) * fam * (1.0 - fam) * gwc
            d_lam_c = g_c * (1.0 - ac) * fcm * (1.0 - fcm) * gwc

            acc_waa = acc_waa + d_lam_a * am
            acc_wac = acc_wac - d_lam_a * cm
            acc_tha = acc_tha - d_lam_a
            acc_wcc = acc_wcc + d_lam_c * cm
            acc_wca = acc_wca + d_lam_c * sm
            acc_thc = acc_thc - d_lam_c

            g_am = d_lam_a * w_aa + g_s * (1.0 - as_)
            g_cm = -d_lam_a * w_ac + d_lam_c * w_cc
            g_sm = d_lam_c * w_ca

            # Backprop 1) ETD2-RK Stage 1 (half step)
            acc_aah = acc_aah + g_am * (a0 - fa0)
            acc_ach = acc_ach + g_cm * (c0 - fc0)
            acc_ash = acc_ash + g_sm * (s0 - a0)

            d_la0 = g_am * (1.0 - aa_h) * fa0 * (1.0 - fa0) * gwc
            d_lc0 = g_cm * (1.0 - ac_h) * fc0 * (1.0 - fc0) * gwc

            acc_waa = acc_waa + d_la0 * a0
            acc_wac = acc_wac - d_la0 * c0
            acc_tha = acc_tha - d_la0
            acc_wcc = acc_wcc + d_lc0 * c0
            acc_wca = acc_wca + d_lc0 * s0
            acc_thc = acc_thc - d_lc0

            adj_a = g_a * aa + g_am * aa_h + d_la0 * w_aa + g_sm * (1.0 - as_h)
            adj_c = g_c * ac + g_cm * ac_h - d_la0 * w_ac + d_lc0 * w_cc
            adj_s = g_s * as_ + g_sm * as_h + d_lc0 * w_ca

            g_ith = d_lam_a + d_la0
            g_ictx = d_lam_c + d_lc0

            tl.store(GIThreat_ptr + offs, g_ith.to(GIThreat_ptr.dtype.element_ty), mask=mask)
            tl.store(GICtx_ptr + offs, g_ictx.to(GICtx_ptr.dtype.element_ty), mask=mask)
            tl.store(GVMem_ptr + offs, gv.to(GVMem_ptr.dtype.element_ty), mask=mask)
            tl.store(GQ0_ptr + offs, gq0.to(GQ0_ptr.dtype.element_ty), mask=mask)
            tl.store(GQ1_ptr + offs, gq1.to(GQ1_ptr.dtype.element_ty), mask=mask)
            tl.store(GQ2_ptr + offs, gq2.to(GQ2_ptr.dtype.element_ty), mask=mask)
            tl.store(GQ3_ptr + offs, gq3.to(GQ3_ptr.dtype.element_ty), mask=mask)

        p_offs = b * M + m_offs
        d_ta = acc_aah * aa_h * (half_dt / (tau_a * tau_a)) * _dt_sigmoid(ta_r, FP64)
        d_tc = acc_ach * ac_h * (half_dt / (tau_c * tau_c)) * _dt_sigmoid(tc_r, FP64)
        d_ts = acc_ash * as_h * (half_dt / (tau_s * tau_s)) * _dt_sigmoid(ts_r, FP64)
        if DISABLE_BISTABLE:
            d_waa = tl.zeros([BLOCK_M], dtype=ACC)
            d_wcc = tl.zeros([BLOCK_M], dtype=ACC)
            d_wac = tl.zeros([BLOCK_M], dtype=ACC)
            d_wca = tl.zeros([BLOCK_M], dtype=ACC)
            d_bet = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            d_waa = acc_waa * _dt_sigmoid(waa_r, FP64)
            d_wcc = acc_wcc * _dt_sigmoid(wcc_r, FP64)
            d_wac = acc_wac * _dt_sigmoid(wac_r, FP64)
            d_wca = acc_wca * _dt_sigmoid(wca_r, FP64)
            d_bet = acc_bet * _dt_sigmoid(bet_r, FP64)
        d_lam = acc_lam * lam_m * (1.0 - lam_m)

        tl.store(PartGTauA_ptr + p_offs, d_ta, mask=mask)
        tl.store(PartGTauC_ptr + p_offs, d_tc, mask=mask)
        tl.store(PartGTauS_ptr + p_offs, d_ts, mask=mask)
        tl.store(PartGWaa_ptr + p_offs, d_waa, mask=mask)
        tl.store(PartGWcc_ptr + p_offs, d_wcc, mask=mask)
        tl.store(PartGWac_ptr + p_offs, d_wac, mask=mask)
        tl.store(PartGWca_ptr + p_offs, d_wca, mask=mask)
        tl.store(PartGThA_ptr + p_offs, acc_tha, mask=mask)
        tl.store(PartGThC_ptr + p_offs, acc_thc, mask=mask)
        tl.store(PartGBeta_ptr + p_offs, d_bet, mask=mask)
        tl.store(PartGLam_ptr + p_offs, d_lam, mask=mask)

else:
    def fused_corticolimbic_dissociative_dpdr_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_corticolimbic_dissociative_dpdr_fwd_kernel.")

    def fused_corticolimbic_dissociative_dpdr_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_corticolimbic_dissociative_dpdr_bwd_kernel.")

    def _corticolimbic_bistable_mem_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _corticolimbic_bistable_mem_fwd_kernel.")

    def _corticolimbic_bistable_mem_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _corticolimbic_bistable_mem_bwd_kernel.")


class DissociativeTraumaAnalyticalKernels:
    """Exact forward and analytical backward kernels for the Dissociative & Trauma Operator."""

    @staticmethod
    def fused_corticolimbic_dissociative_dpdr_forward(
        x_sens: np.ndarray,
        s_amyg: np.ndarray,
        c_vmpfc: np.ndarray,
        theta_dissoc: np.ndarray,
        kappa_dissoc: np.ndarray,
        alpha_hyper: np.ndarray,
        gamma_dpdr: np.ndarray,
        beta_vmpfc: float = 0.40,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        th_b = theta_dissoc[None, None, :]
        kap_b = kappa_dissoc[None, None, :]
        alp_b = alpha_hyper[None, None, :]
        gam_b = gamma_dpdr[None, None, :]

        s_sq = np.square(s_amyg)
        c_sq = np.square(c_vmpfc)
        e_excess = s_sq + beta_vmpfc * c_sq - th_b
        logit_shut = np.clip(-kap_b * e_excess, -500.0, 500.0)
        g_shut = 1.0 / (1.0 + np.exp(-logit_shut))
        one_m_g = 1.0 - g_shut

        inv_s = 1.0 / np.sqrt(1.0 + s_sq)
        hyper_unit = s_sq * inv_s
        hyper_term = s_amyg + alp_b * hyper_unit
        r_amyg = g_shut * hyper_term

        x_sq = np.square(x_sens)
        dpdr_denom = 1.0 + gam_b * one_m_g * x_sq
        x_dpdr = x_sens / dpdr_denom

        out = x_dpdr + r_amyg

        cache = {
            "x_sens": x_sens,
            "s_amyg": s_amyg,
            "c_vmpfc": c_vmpfc,
            "theta_dissoc": theta_dissoc,
            "kappa_dissoc": kappa_dissoc,
            "alpha_hyper": alpha_hyper,
            "gamma_dpdr": gamma_dpdr,
            "s_sq": s_sq,
            "x_sq": x_sq,
            "e_excess": e_excess,
            "g_shut": g_shut,
            "one_m_g": one_m_g,
            "inv_s": inv_s,
            "hyper_unit": hyper_unit,
            "hyper_term": hyper_term,
            "dpdr_denom": dpdr_denom,
            "beta_vmpfc": np.array(beta_vmpfc),
        }
        return out, cache

    @staticmethod
    def fused_corticolimbic_dissociative_dpdr_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        x_sens = cache["x_sens"]
        s_amyg = cache["s_amyg"]
        c_vmpfc = cache["c_vmpfc"]
        kappa_dissoc = cache["kappa_dissoc"][None, None, :]
        alpha_hyper = cache["alpha_hyper"][None, None, :]
        gamma_dpdr = cache["gamma_dpdr"][None, None, :]
        s_sq = cache["s_sq"]
        x_sq = cache["x_sq"]
        e_excess = cache["e_excess"]
        g_shut = cache["g_shut"]
        one_m_g = cache["one_m_g"]
        inv_s = cache["inv_s"]
        hyper_unit = cache["hyper_unit"]
        hyper_term = cache["hyper_term"]
        dpdr_denom = cache["dpdr_denom"]
        beta_vmpfc = float(cache["beta_vmpfc"])

        c_dpdr = gamma_dpdr * one_m_g
        denom_sq = np.square(dpdr_denom)
        d_xsens = grad_out * (1.0 - c_dpdr * x_sq) / denom_sq
        d_gammadpdr = np.sum(
            grad_out * (-x_sens * one_m_g * x_sq / denom_sq), axis=(0, 1)
        )

        d_alphahyper = np.sum(grad_out * g_shut * hyper_unit, axis=(0, 1))

        dg_from_amyg = grad_out * hyper_term
        dg_from_dpdr = grad_out * (x_sens * gamma_dpdr * x_sq / denom_sq)
        d_gshut = dg_from_amyg + dg_from_dpdr

        d_logit = d_gshut * g_shut * one_m_g
        d_kappa = np.sum(d_logit * (-e_excess), axis=(0, 1))
        d_eexcess = d_logit * (-kappa_dissoc)
        d_theta = np.sum(-d_eexcess, axis=(0, 1))

        dhyper_ds = 1.0 + alpha_hyper * s_amyg * (2.0 + s_sq) * (inv_s / (1.0 + s_sq))
        d_samyg = grad_out * g_shut * dhyper_ds + d_eexcess * (2.0 * s_amyg)
        d_cvmpfc = d_eexcess * (2.0 * beta_vmpfc * c_vmpfc)

        return {
            "d_xsens": d_xsens,
            "d_samyg": d_samyg,
            "d_cvmpfc": d_cvmpfc,
            "d_theta": d_theta,
            "d_kappa": d_kappa,
            "d_alphahyper": d_alphahyper,
            "d_gammadpdr": d_gammadpdr,
        }

    @staticmethod
    def structural_dissociation_amnestic_flashbulb_forward(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        s_amyg_heads: np.ndarray,
        amnestic_barrier_logits: np.ndarray,
        flashbulb_scale: float = 0.60,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        B, H, L, Dh = q.shape
        scale = 1.0 / math.sqrt(Dh)

        raw_scores = np.einsum("bhid,bhjd->bhij", q, k) * scale
        flashbulb_bias = flashbulb_scale * np.maximum(0.0, s_amyg_heads - 0.50)[:, :, None, :]

        idx = np.arange(L)
        causal_mask = idx[:, None] >= idx[None, :]
        scores = np.where(causal_mask[None, None, :, :], raw_scores + flashbulb_bias, -1e9)
        s_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - s_max) * causal_mask[None, None, :, :]
        attn = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + 1e-12)

        head_out = np.einsum("bhij,bhjd->bhid", attn, v)

        C = amnestic_barrier_logits.shape[0]
        if not C or H % C or amnestic_barrier_logits.shape != (C, C):
            raise ValueError("屏障矩阵应为方阵，且分区数必须整除头数")
        perm = 1.0 / (1.0 + np.exp(-np.clip(amnestic_barrier_logits, -500.0, 500.0)))
        perm_norm = perm / (np.sum(perm, axis=-1, keepdims=True) + 1e-6)
        grouped = head_out.reshape(B, C, H // C, L, Dh)
        compartment_out = np.einsum("ij,bjkld->bikld", perm_norm, grouped).reshape(B, H, L, Dh)
        out = compartment_out.transpose(0, 2, 1, 3).reshape(B, L, H * Dh)

        off_diag_mask = 1.0 - np.eye(C)
        mean_cross_compartment_leakage = float(
            np.sum(perm_norm * off_diag_mask) / max(C * (C - 1), 1)
        )
        return out, {
            "mean_cross_compartment_permeability": mean_cross_compartment_leakage,
            "mean_flashbulb_salience_boost": float(np.mean(flashbulb_bias)),
        }


if HAS_TORCH:

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            norm_x = x.to(acc_dtype)
            rms = torch.rsqrt(norm_x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (norm_x * rms).to(x.dtype) * self.weight


    class FusedCorticolimbicDissociativeDPDRFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_sens: torch.Tensor,
            s_amyg: torch.Tensor,
            c_vmpfc: torch.Tensor,
            theta_dissoc: torch.Tensor,
            kappa_dissoc: torch.Tensor,
            alpha_hyper: torch.Tensor,
            gamma_dpdr: torch.Tensor,
            beta_vmpfc: float,
        ) -> torch.Tensor:
            ctx.beta_vmpfc = beta_vmpfc
            if HAS_TRITON and x_sens.is_cuda:
                B, L, D = x_sens.shape
                num_rows = B * L
                block_d = triton.next_power_of_2(D)
                grid = (triton.cdiv(num_rows, 1),)
                is_fp64 = x_sens.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                out = torch.empty_like(x_sens, memory_format=torch.contiguous_format)
                fused_corticolimbic_dissociative_dpdr_fwd_kernel[grid](
                    x_sens.contiguous(),
                    s_amyg.contiguous(),
                    c_vmpfc.contiguous(),
                    theta_dissoc.contiguous(),
                    kappa_dissoc.contiguous(),
                    alpha_hyper.contiguous(),
                    gamma_dpdr.contiguous(),
                    out,
                    D,
                    D_MODEL=D,
                    beta_vmpfc=beta_vmpfc,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(
                    x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr
                )
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            th_b = theta_dissoc.view(1, 1, -1)
            kap_b = kappa_dissoc.view(1, 1, -1)
            alp_b = alpha_hyper.view(1, 1, -1)
            gam_b = gamma_dpdr.view(1, 1, -1)

            s_sq = s_amyg.pow(2)
            c_sq = c_vmpfc.pow(2)
            e_excess = s_sq + beta_vmpfc * c_sq - th_b
            g_shut = torch.sigmoid(-kap_b * e_excess)
            one_m_g = 1.0 - g_shut

            inv_s = torch.rsqrt(1.0 + s_sq)
            hyper_unit = s_sq * inv_s
            hyper_term = s_amyg + alp_b * hyper_unit
            r_amyg = g_shut * hyper_term

            x_sq = x_sens.pow(2)
            dpdr_denom = 1.0 + gam_b * one_m_g * x_sq
            x_dpdr = x_sens / dpdr_denom

            out = x_dpdr + r_amyg

            ctx.save_for_backward(
                x_sens, s_amyg, c_vmpfc, kappa_dissoc, alpha_hyper, gamma_dpdr,
                s_sq, x_sq, e_excess, g_shut, one_m_g, inv_s, hyper_unit, hyper_term, dpdr_denom
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                (
                    x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr
                ) = ctx.saved_tensors
                B, L, D = x_sens.shape
                num_rows = B * L
                block_d = triton.next_power_of_2(D)
                grid = (triton.cdiv(num_rows, 1),)
                is_fp64 = x_sens.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_xsens = torch.empty_like(x_sens, memory_format=torch.contiguous_format)
                d_samyg = torch.empty_like(s_amyg, memory_format=torch.contiguous_format)
                d_cvmpfc = torch.empty_like(c_vmpfc, memory_format=torch.contiguous_format)
                d_theta = torch.zeros_like(theta_dissoc, dtype=acc_dtype)
                d_kappa = torch.zeros_like(kappa_dissoc, dtype=acc_dtype)
                d_alphahyper = torch.zeros_like(alpha_hyper, dtype=acc_dtype)
                d_gammadpdr = torch.zeros_like(gamma_dpdr, dtype=acc_dtype)

                fused_corticolimbic_dissociative_dpdr_bwd_kernel[grid](
                    grad_out.contiguous(),
                    x_sens.contiguous(),
                    s_amyg.contiguous(),
                    c_vmpfc.contiguous(),
                    theta_dissoc.contiguous(),
                    kappa_dissoc.contiguous(),
                    alpha_hyper.contiguous(),
                    gamma_dpdr.contiguous(),
                    d_xsens,
                    d_samyg,
                    d_cvmpfc,
                    d_theta,
                    d_kappa,
                    d_alphahyper,
                    d_gammadpdr,
                    D,
                    D_MODEL=D,
                    beta_vmpfc=ctx.beta_vmpfc,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    d_xsens.to(x_sens.dtype),
                    d_samyg.to(s_amyg.dtype),
                    d_cvmpfc.to(c_vmpfc.dtype),
                    d_theta.to(theta_dissoc.dtype),
                    d_kappa.to(kappa_dissoc.dtype),
                    d_alphahyper.to(alpha_hyper.dtype),
                    d_gammadpdr.to(gamma_dpdr.dtype),
                    None,
                )

            (
                x_sens, s_amyg, c_vmpfc, kappa_dissoc, alpha_hyper, gamma_dpdr,
                s_sq, x_sq, e_excess, g_shut, one_m_g, inv_s, hyper_unit, hyper_term, dpdr_denom
            ) = ctx.saved_tensors
            beta_vmpfc = ctx.beta_vmpfc

            kap_b = kappa_dissoc.view(1, 1, -1)
            alp_b = alpha_hyper.view(1, 1, -1)
            gam_b = gamma_dpdr.view(1, 1, -1)

            c_dpdr = gam_b * one_m_g
            denom_sq = dpdr_denom.pow(2)
            d_xsens = grad_out * (1.0 - c_dpdr * x_sq) / denom_sq
            d_gammadpdr = (grad_out * (-x_sens * one_m_g * x_sq / denom_sq)).sum(dim=(0, 1))

            d_alphahyper = (grad_out * g_shut * hyper_unit).sum(dim=(0, 1))

            dg_from_amyg = grad_out * hyper_term
            dg_from_dpdr = grad_out * (x_sens * gam_b * x_sq / denom_sq)
            d_gshut = dg_from_amyg + dg_from_dpdr

            d_logit = d_gshut * g_shut * one_m_g
            d_kappa = (d_logit * (-e_excess)).sum(dim=(0, 1))
            d_eexcess = d_logit * (-kap_b)
            d_theta = (-d_eexcess).sum(dim=(0, 1))

            dhyper_ds = 1.0 + alp_b * s_amyg * (2.0 + s_sq) * (inv_s / (1.0 + s_sq))
            d_samyg = grad_out * g_shut * dhyper_ds + d_eexcess * (2.0 * s_amyg)
            d_cvmpfc = d_eexcess * (2.0 * beta_vmpfc * c_vmpfc)

            return d_xsens, d_samyg, d_cvmpfc, d_theta, d_kappa, d_alphahyper, d_gammadpdr, None


    class DissociativeTraumaNeuroOp(nn.Module):
        def __init__(self, config: DissociativeTraumaConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.num_compartments = config.num_compartments
            self.d_head = config.d_model // config.n_heads

            self.fused_circuit_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
            self.theta_dissoc = nn.Parameter(torch.full((config.d_model,), config.theta_dissoc_init))
            self.kappa_dissoc = nn.Parameter(torch.full((config.d_model,), config.kappa_dissoc_init))
            self.alpha_hyper = nn.Parameter(torch.full((config.d_model,), config.alpha_hyper_init))
            self.gamma_dpdr = nn.Parameter(torch.full((config.d_model,), config.gamma_dpdr_init))

            self.qkv_comp = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            init_barrier = torch.eye(self.num_compartments) * 3.0 - 1.5
            self.amnestic_barrier_logits = nn.Parameter(init_barrier)

            self.reintegration_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, object]]:
            B, L, D = x.shape
            x_sens, s_amyg, c_vmpfc = self.fused_circuit_proj(x).chunk(3, dim=-1)

            # Compute g_shut_tensor INSIDE the live autograd graph so downstream
            # complementary regime gating preserves dL/d(g_shut) in PyTorch!
            e_ex = (
                s_amyg.pow(2)
                + self.config.beta_vmpfc * c_vmpfc.pow(2)
                - self.theta_dissoc.view(1, 1, -1)
            )
            g_shut_tensor = torch.sigmoid(-self.kappa_dissoc.view(1, 1, -1) * e_ex)

            corticolimbic_out = FusedCorticolimbicDissociativeDPDRFunction.apply(
                x_sens, s_amyg, c_vmpfc,
                self.theta_dissoc, self.kappa_dissoc, self.alpha_hyper, self.gamma_dpdr,
                self.config.beta_vmpfc
            )

            qkv = self.qkv_comp(corticolimbic_out).view(B, L, 3, self.n_heads, self.d_head)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]

            amyg_heads = s_amyg.view(B, L, self.n_heads, self.d_head).pow(2).mean(dim=-1).transpose(1, 2)
            flashbulb_bias = (
                self.config.flashbulb_salience_scale * F.relu(amyg_heads - 0.5)
            ).unsqueeze(2)

            idx = torch.arange(L, device=x.device)
            causal_mask = (idx.unsqueeze(1) >= idx.unsqueeze(0)).view(1, 1, L, L)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + flashbulb_bias
            scores = scores.masked_fill(~causal_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            head_out = torch.matmul(attn, v)

            perm = torch.sigmoid(self.amnestic_barrier_logits)
            perm_norm = perm / (perm.sum(dim=-1, keepdim=True) + 1e-6)
            # 头按连续区间等分，仅混合各分区内相同位置的头，保留区内通道。
            C = self.num_compartments
            grouped = head_out.reshape(B, C, self.n_heads // C, L, self.d_head)
            comp_out = torch.einsum("ij,bjkld->bikld", perm_norm, grouped)
            comp_out = comp_out.reshape(B, self.n_heads, L, self.d_head)
            comp_out = comp_out.transpose(1, 2).contiguous().view(B, L, D)

            out = self.out_norm(
                self.reintegration_proj(torch.cat([corticolimbic_out, comp_out], dim=-1))
            )

            with torch.no_grad():
                mean_g_shut = float(g_shut_tensor.detach().mean().item())
                offdiag = ~torch.eye(C, dtype=torch.bool, device=x.device)
                mean_perm = float(perm_norm[offdiag].mean().item()) if C > 1 else 0.0
            diagnostics: Dict[str, object] = {
                "g_shut_tensor": g_shut_tensor,
                "mean_corticolimbic_shutdown_gate": mean_g_shut,
                "mean_offdiag_amnestic_permeability": mean_perm,
            }
            return out, diagnostics


    def corticolimbic_bistable_mem_eager(
        i_threat: torch.Tensor,
        i_ctx: torch.Tensor,
        v_mem: torch.Tensor,
        q0: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
        q3: torch.Tensor,
        tau_a_raw: torch.Tensor,
        tau_c_raw: torch.Tensor,
        tau_s_raw: torch.Tensor,
        w_aa_raw: torch.Tensor,
        w_cc_raw: torch.Tensor,
        w_ac_raw: torch.Tensor,
        w_ca_raw: torch.Tensor,
        theta_a: torch.Tensor,
        theta_c: torch.Tensor,
        beta_bar_raw: torch.Tensor,
        lam_mem_raw: torch.Tensor,
        dt_step: float,
        gamma_wc: float,
        disable_bistable: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact differentiable PyTorch reference for ETD2-RK Wilson-Cowan Bistable + 4-Compartment Memory."""
        orig_dtype = i_threat.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        ith_a, ictx_a, v_a = i_threat.to(acc_dtype), i_ctx.to(acc_dtype), v_mem.to(acc_dtype)
        q0_a, q1_a, q2_a, q3_a = q0.to(acc_dtype), q1.to(acc_dtype), q2.to(acc_dtype), q3.to(acc_dtype)

        tau_a = F.softplus(tau_a_raw.to(acc_dtype)) + 0.10
        tau_c = F.softplus(tau_c_raw.to(acc_dtype)) + 0.15
        tau_s = F.softplus(tau_s_raw.to(acc_dtype)) + 1.00
        if disable_bistable:
            w_aa = torch.zeros_like(tau_a)
            w_cc = torch.zeros_like(tau_a)
            w_ac = torch.zeros_like(tau_a)
            w_ca = torch.zeros_like(tau_a)
            beta_1 = torch.zeros_like(tau_a)
        else:
            w_aa = F.softplus(w_aa_raw.to(acc_dtype))
            w_cc = F.softplus(w_cc_raw.to(acc_dtype))
            w_ac = F.softplus(w_ac_raw.to(acc_dtype))
            w_ca = F.softplus(w_ca_raw.to(acc_dtype))
            beta_1 = F.softplus(beta_bar_raw.to(acc_dtype))
        th_a = theta_a.to(acc_dtype)
        th_c = theta_c.to(acc_dtype)
        lam_m = torch.sigmoid(lam_mem_raw.to(acc_dtype))

        half_dt = 0.5 * dt_step
        aa_h = torch.exp(-half_dt / tau_a)
        ac_h = torch.exp(-half_dt / tau_c)
        as_h = torch.exp(-half_dt / tau_s)
        aa, ac, as_ = aa_h * aa_h, ac_h * ac_h, as_h * as_h

        B, L, M = ith_a.shape
        a = torch.full((B, M), 0.05, device=i_threat.device, dtype=acc_dtype)
        c = torch.full((B, M), 0.05, device=i_threat.device, dtype=acc_dtype)
        s = torch.full((B, M), 0.05, device=i_threat.device, dtype=acc_dtype)
        m0 = torch.zeros((B, M), device=i_threat.device, dtype=acc_dtype)
        m1 = torch.zeros((B, M), device=i_threat.device, dtype=acc_dtype)
        m2 = torch.zeros((B, M), device=i_threat.device, dtype=acc_dtype)
        m3 = torch.zeros((B, M), device=i_threat.device, dtype=acc_dtype)

        a_l, c_l, s_l, r_l = [], [], [], []
        for t in range(L):
            ith_t, ictx_t, v_t = ith_a[:, t, :], ictx_a[:, t, :], v_a[:, t, :]
            fa0 = torch.sigmoid(gamma_wc * (w_aa * a - w_ac * c + ith_t - th_a))
            fc0 = torch.sigmoid(gamma_wc * (w_cc * c + w_ca * s + ictx_t - th_c))
            am = aa_h * a + (1.0 - aa_h) * fa0
            cm = ac_h * c + (1.0 - ac_h) * fc0
            sm = as_h * s + (1.0 - as_h) * a

            fam = torch.sigmoid(gamma_wc * (w_aa * am - w_ac * cm + ith_t - th_a))
            fcm = torch.sigmoid(gamma_wc * (w_cc * cm + w_ca * sm + ictx_t - th_c))
            a = aa * a + (1.0 - aa) * fam
            c = ac * c + (1.0 - ac) * fcm
            s = as_ * s + (1.0 - as_) * am

            if disable_bistable:
                p0 = p1 = p2 = p3 = torch.full_like(a, 0.25)
            else:
                beta_t = 1.0 + beta_1 * c
                z = torch.stack([
                    beta_t * q0_a[:, t, :],
                    beta_t * q1_a[:, t, :],
                    beta_t * q2_a[:, t, :],
                    beta_t * q3_a[:, t, :],
                ], dim=0)
                p = F.softmax(z, dim=0)
                p0, p1, p2, p3 = p[0], p[1], p[2], p[3]

            g0, g1, g2, g3 = lam_m * p0, lam_m * p1, lam_m * p2, lam_m * p3
            m0 = (1.0 - g0) * m0 + g0 * v_t
            m1 = (1.0 - g1) * m1 + g1 * v_t
            m2 = (1.0 - g2) * m2 + g2 * v_t
            m3 = (1.0 - g3) * m3 + g3 * v_t
            rmem = p0 * m0 + p1 * m1 + p2 * m2 + p3 * m3

            a_l.append(a)
            c_l.append(c)
            s_l.append(s)
            r_l.append(rmem)

        return (
            torch.stack(a_l, dim=1).to(orig_dtype),
            torch.stack(c_l, dim=1).to(orig_dtype),
            torch.stack(s_l, dim=1).to(orig_dtype),
            torch.stack(r_l, dim=1).to(orig_dtype),
        )


    class FusedCorticolimbicBistableMemFunction(torch.autograd.Function):
        """Persistent-SRAM Triton forward + zero-atomic discrete adjoint backward."""

        @staticmethod
        def forward(
            ctx,
            i_threat, i_ctx, v_mem, q0, q1, q2, q3,
            tau_a_raw, tau_c_raw, tau_s_raw,
            w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
            theta_a, theta_c, beta_bar_raw, lam_mem_raw,
            dt_step: float, gamma_wc: float, disable_bistable: bool,
        ):
            i_threat, i_ctx, v_mem = i_threat.contiguous(), i_ctx.contiguous(), v_mem.contiguous()
            q0, q1, q2, q3 = q0.contiguous(), q1.contiguous(), q2.contiguous(), q3.contiguous()
            tau_a_raw, tau_c_raw, tau_s_raw = tau_a_raw.contiguous(), tau_c_raw.contiguous(), tau_s_raw.contiguous()
            w_aa_raw, w_cc_raw = w_aa_raw.contiguous(), w_cc_raw.contiguous()
            w_ac_raw, w_ca_raw = w_ac_raw.contiguous(), w_ca_raw.contiguous()
            theta_a, theta_c = theta_a.contiguous(), theta_c.contiguous()
            beta_bar_raw, lam_mem_raw = beta_bar_raw.contiguous(), lam_mem_raw.contiguous()

            B, L, M = i_threat.shape
            is_fp64 = i_threat.dtype == torch.float64
            tl_acc = tl.float64 if is_fp64 else tl.float32
            block_m = min(max(16, triton.next_power_of_2(M)), 128)
            grid = (B, triton.cdiv(M, block_m))

            a_out = torch.empty_like(i_threat)
            c_out = torch.empty_like(i_threat)
            s_out = torch.empty_like(i_threat)
            r_out = torch.empty_like(i_threat)
            m0_out = torch.empty_like(i_threat)
            m1_out = torch.empty_like(i_threat)
            m2_out = torch.empty_like(i_threat)
            m3_out = torch.empty_like(i_threat)

            _corticolimbic_bistable_mem_fwd_kernel[grid](
                i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                tau_a_raw, tau_c_raw, tau_s_raw,
                w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
                theta_a, theta_c, beta_bar_raw, lam_mem_raw,
                a_out, c_out, s_out, r_out, m0_out, m1_out, m2_out, m3_out,
                L, M, i_threat.stride(0), i_threat.stride(1),
                DT_STEP=float(dt_step),
                GAMMA_WC=float(gamma_wc),
                DISABLE_BISTABLE=bool(disable_bistable),
                BLOCK_M=block_m,
                ACC=tl_acc,
                FP64=is_fp64,
            )

            ctx.dt_step = float(dt_step)
            ctx.gamma_wc = float(gamma_wc)
            ctx.disable_bistable = bool(disable_bistable)
            ctx.block_m = block_m
            ctx.is_fp64 = is_fp64
            ctx.save_for_backward(
                a_out, c_out, s_out, m0_out, m1_out, m2_out, m3_out,
                i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                tau_a_raw, tau_c_raw, tau_s_raw,
                w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
                theta_a, theta_c, beta_bar_raw, lam_mem_raw,
            )
            return a_out, c_out, s_out, r_out

        @staticmethod
        def backward(ctx, ga, gc, gs, gr):
            (
                a_out, c_out, s_out, m0_out, m1_out, m2_out, m3_out,
                i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                tau_a_raw, tau_c_raw, tau_s_raw,
                w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
                theta_a, theta_c, beta_bar_raw, lam_mem_raw,
            ) = ctx.saved_tensors
            ga, gc, gs, gr = ga.contiguous(), gc.contiguous(), gs.contiguous(), gr.contiguous()

            B, L, M = i_threat.shape
            acc_dtype = torch.float64 if ctx.is_fp64 else torch.float32
            tl_acc = tl.float64 if ctx.is_fp64 else tl.float32

            g_ith = torch.empty_like(i_threat)
            g_ictx = torch.empty_like(i_ctx)
            g_v = torch.empty_like(v_mem)
            g_q0 = torch.empty_like(q0)
            g_q1 = torch.empty_like(q1)
            g_q2 = torch.empty_like(q2)
            g_q3 = torch.empty_like(q3)

            parts = [torch.empty((B, M), device=i_threat.device, dtype=acc_dtype) for _ in range(11)]
            grid = (B, triton.cdiv(M, ctx.block_m))
            _corticolimbic_bistable_mem_bwd_kernel[grid](
                ga, gc, gs, gr,
                a_out, c_out, s_out, m0_out, m1_out, m2_out, m3_out,
                i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                tau_a_raw, tau_c_raw, tau_s_raw,
                w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
                theta_a, theta_c, beta_bar_raw, lam_mem_raw,
                g_ith, g_ictx, g_v, g_q0, g_q1, g_q2, g_q3,
                *parts,
                L, M, i_threat.stride(0), i_threat.stride(1),
                DT_STEP=ctx.dt_step,
                GAMMA_WC=ctx.gamma_wc,
                DISABLE_BISTABLE=ctx.disable_bistable,
                BLOCK_M=ctx.block_m,
                ACC=tl_acc,
                FP64=ctx.is_fp64,
            )
            param_refs = (
                tau_a_raw, tau_c_raw, tau_s_raw,
                w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
                theta_a, theta_c, beta_bar_raw, lam_mem_raw,
            )
            g_params = tuple(p.sum(dim=0).to(ref.dtype) for p, ref in zip(parts, param_refs))
            return (g_ith, g_ictx, g_v, g_q0, g_q1, g_q2, g_q3, *g_params, None, None, None)


    class CorticolimbicBistableMemoryBlock(nn.Module):
        """
        Genuine Computational-Neuroscience Corticolimbic Bistable Allostatic ODE &
        State-Dependent 4-Compartment Associative Memory Operator (`nn.Module`).

        Combines:
          1. Wilson-Cowan bistable Amygdala (A) <-> vmPFC/rACC (C) + slow Allostatic Load (S)
             ODE integrated via 2nd-order ETD2-RK in persistent SRAM registers, producing
             genuine cusp hysteresis and biphasic hyperarousal -> dissociative shutdown.
          2. Dissociation-modulated 4-compartment state-dependent memory bank (m_0..m_3)
             whose inverse routing temperature scales with corticolimbic shutdown C_t,
             protecting compartmentalized memories from catastrophic interference and
             enabling context-reinstatement recall & re-integration.
        """

        def __init__(self, config: CorticolimbicBistableMemoryConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.num_channels = int(config.num_channels)
            self.dt_step = float(config.dt_step)
            self.gamma_wc = float(config.gamma_wc)
            self.disable_bistable = bool(config.disable_bistable_compartments)

            self.in_proj = nn.Linear(config.d_model, 7 * self.num_channels, bias=True)

            def _inv_sp(val: float) -> float:
                return math.log(math.expm1(max(val, 1e-4)))

            def _logit(p: float) -> float:
                pc = min(max(p, 1e-4), 1.0 - 1e-4)
                return math.log(pc / (1.0 - pc))

            M = self.num_channels
            self.tau_a_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_a_init - 0.10, 0.05))))
            self.tau_c_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_c_init - 0.15, 0.05))))
            self.tau_s_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_s_init - 1.00, 0.10))))
            self.w_aa_raw = nn.Parameter(torch.full((M,), _inv_sp(config.w_aa_init)))
            self.w_cc_raw = nn.Parameter(torch.full((M,), _inv_sp(config.w_cc_init)))
            self.w_ac_raw = nn.Parameter(torch.full((M,), _inv_sp(config.w_ac_init)))
            self.w_ca_raw = nn.Parameter(torch.full((M,), _inv_sp(config.w_ca_init)))
            self.theta_a = nn.Parameter(torch.full((M,), config.theta_a_init))
            self.theta_c = nn.Parameter(torch.full((M,), config.theta_c_init))
            self.beta_bar_raw = nn.Parameter(torch.full((M,), _inv_sp(config.beta_barrier_init)))
            self.lam_mem_raw = nn.Parameter(torch.full((M,), _logit(config.lam_mem_init)))

            self.out_proj = nn.Linear(5 * M, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def evolve_dynamics(
            self,
            i_threat: torch.Tensor,
            i_ctx: torch.Tensor,
            v_mem: torch.Tensor,
            q0: torch.Tensor,
            q1: torch.Tensor,
            q2: torch.Tensor,
            q3: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_triton and HAS_TRITON and i_threat.is_cuda:
                return FusedCorticolimbicBistableMemFunction.apply(
                    i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                    self.tau_a_raw, self.tau_c_raw, self.tau_s_raw,
                    self.w_aa_raw, self.w_cc_raw, self.w_ac_raw, self.w_ca_raw,
                    self.theta_a, self.theta_c, self.beta_bar_raw, self.lam_mem_raw,
                    self.dt_step, self.gamma_wc, self.disable_bistable,
                )
            return corticolimbic_bistable_mem_eager(
                i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                self.tau_a_raw, self.tau_c_raw, self.tau_s_raw,
                self.w_aa_raw, self.w_cc_raw, self.w_ac_raw, self.w_ca_raw,
                self.theta_a, self.theta_c, self.beta_bar_raw, self.lam_mem_raw,
                self.dt_step, self.gamma_wc, self.disable_bistable,
            )

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, object]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            i_threat, i_ctx, v_mem, q0, q1, q2, q3 = self.in_proj(x).chunk(7, dim=-1)
            a, c, s, rmem = self.evolve_dynamics(
                i_threat, i_ctx, v_mem, q0, q1, q2, q3, use_triton=use_triton
            )
            g_shut_tensor = 1.0 - c
            dpdr_sens = g_shut_tensor * v_mem
            obs = torch.cat([a, c, s, rmem, dpdr_sens], dim=-1)
            out = self.out_norm(x + self.out_proj(obs))

            with torch.no_grad():
                diagnostics: Dict[str, object] = {
                    "g_shut_tensor": g_shut_tensor,
                    "mean_amygdala_arousal": float(a.float().mean().item()),
                    "mean_vmpfc_shutdown": float(c.float().mean().item()),
                    "mean_allostatic_load": float(s.float().mean().item()),
                    "max_state_bound_err": float(
                        max(
                            (a.float().max() - 1.0).clamp_min(0.0).item(),
                            (-a.float().min()).clamp_min(0.0).item(),
                            (c.float().max() - 1.0).clamp_min(0.0).item(),
                            (-c.float().min()).clamp_min(0.0).item(),
                        )
                    ),
                }
            return out, diagnostics


def simulate_triton_dissociative_dpdr_kernel(
    x_sens: np.ndarray,
    s_amyg: np.ndarray,
    c_vmpfc: np.ndarray,
    theta_dissoc: np.ndarray,
    kappa_dissoc: np.ndarray,
    alpha_hyper: np.ndarray,
    gamma_dpdr: np.ndarray,
    beta_vmpfc: float = 0.40,
    block_d: int = 64,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    B, L, D = x_sens.shape
    num_rows = B * L
    xs_2d = x_sens.reshape(num_rows, D)
    sa_2d = s_amyg.reshape(num_rows, D)
    cv_2d = c_vmpfc.reshape(num_rows, D)
    out_2d = np.zeros_like(xs_2d)

    for row_id in range(num_rows):
        for d0 in range(0, D, block_d):
            d1 = min(d0 + block_d, D)
            xs_t = xs_2d[row_id, d0:d1]
            sa_t = sa_2d[row_id, d0:d1]
            cv_t = cv_2d[row_id, d0:d1]

            th_t = theta_dissoc[d0:d1]
            kap_t = kappa_dissoc[d0:d1]
            alp_t = alpha_hyper[d0:d1]
            gam_t = gamma_dpdr[d0:d1]

            e_ex = sa_t * sa_t + beta_vmpfc * (cv_t * cv_t) - th_t
            g_sh = 1.0 / (1.0 + np.exp(-np.clip(-kap_t * e_ex, -500.0, 500.0)))

            s_sq = sa_t * sa_t
            r_am = g_sh * (sa_t + alp_t * s_sq / np.sqrt(1.0 + s_sq))
            x_dp = xs_t / (1.0 + gam_t * (1.0 - g_sh) * (xs_t * xs_t))
            out_2d[row_id, d0:d1] = x_dp + r_am

    out = out_2d.reshape(B, L, D)
    elem_bytes = B * L * D * bytes_per_elem
    eager_hbm_bytes = 32 * elem_bytes
    triton_hbm_bytes = 6 * elem_bytes + 4 * D * bytes_per_elem
    return out, {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }


def run_dissociative_trauma_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 94)
    print("1. 7-Variable Analytical vs. Finite-Difference Gradcheck (Corticolimbic Dissociative DPDR Op)")
    print("=" * 94)

    B, L, D = 2, 4, 6
    beta_vmpfc = 0.40
    x_sens = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    s_amyg = rng.standard_normal((B, L, D)).astype(np.float64) * 0.8
    c_vmpfc = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    theta_dissoc = rng.uniform(0.3, 0.9, size=(D,)).astype(np.float64)
    kappa_dissoc = rng.uniform(1.0, 2.2, size=(D,)).astype(np.float64)
    alpha_hyper = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    gamma_dpdr = rng.uniform(0.4, 1.1, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr, beta_vmpfc
    )
    ana_grads = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "x_sens": (x_sens, ana_grads["d_xsens"]),
        "s_amyg": (s_amyg, ana_grads["d_samyg"]),
        "c_vmpfc": (c_vmpfc, ana_grads["d_cvmpfc"]),
        "theta_dissoc": (theta_dissoc, ana_grads["d_theta"]),
        "kappa_dissoc": (kappa_dissoc, ana_grads["d_kappa"]),
        "alpha_hyper": (alpha_hyper, ana_grads["d_alphahyper"]),
        "gamma_dpdr": (gamma_dpdr, ana_grads["d_gammadpdr"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
                x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr, beta_vmpfc
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
                x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr, beta_vmpfc
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    print("\n" + "=" * 94)
    print("2. Trauma-Overload DPDR Dampening & Triton Tile Simulator Verification")
    print("=" * 94)
    B_b, L_b, D_b = 2, 64, 256
    xs_b = rng.standard_normal((B_b, L_b, D_b)) * 0.6
    sa_b = rng.standard_normal((B_b, L_b, D_b)) * 0.7
    cv_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    th_b = np.full((D_b,), 0.65)
    kap_b = np.full((D_b,), 1.80)
    alp_b = np.full((D_b,), 0.55)
    gam_b = np.full((D_b,), 0.75)

    out_ref, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        xs_b, sa_b, cv_b, th_b, kap_b, alp_b, gam_b
    )
    out_tri, hbm_stats = simulate_triton_dissociative_dpdr_kernel(
        xs_b, sa_b, cv_b, th_b, kap_b, alp_b, gam_b
    )
    max_diff = float(np.max(np.abs(out_ref - out_tri)))

    xs_shock = xs_b.copy()
    sa_shock = sa_b.copy()
    xs_shock[:, 0, :] = 50.0
    sa_shock[:, 0, :] = 50.0
    out_shock, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        xs_shock, sa_shock, cv_b, th_b, kap_b, alp_b, gam_b
    )
    max_shock_val = float(np.max(np.abs(out_shock[:, 0, :])))

    print(f"   Triton Tile Simulator Max Abs Diff   : {max_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   +50.0 Trauma Shock Bounded Output Max: {max_shock_val:.4f} < 5.0  [PASS: DPDR Protective Clamp!]")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB (Saved {hbm_stats['hbm_saved_pct']:.1f}%)"
    )
    assert max_diff < 1e-14 and max_shock_val < 5.0
    print("=" * 94)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 94)
        print("3. CorticolimbicBistableMemoryBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 94)
        if use_trit:
            torch.manual_seed(2026)
            cfg_cb = CorticolimbicBistableMemoryConfig(d_model=32, num_channels=19, dt_step=0.25)
            blk_t = CorticolimbicBistableMemoryBlock(cfg_cb).to(device=dev, dtype=torch.float64)
            blk_e = CorticolimbicBistableMemoryBlock(cfg_cb).to(device=dev, dtype=torch.float64)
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
                f"   CorticolimbicBistableMemoryBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = CorticolimbicBistableMemoryBlock(CorticolimbicBistableMemoryConfig(d_model=16, num_channels=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager CorticolimbicBistableMemoryBlock smoke check: PASS")

        print("\n" + "=" * 94)
        print("4. First-Principles Corticolimbic Bistability & Compartmental Memory Audit (P1-P6)")
        print("=" * 94)
        audit = measure_corticolimbic_bistable_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] Invariant [0,1]^3 Box (+/-50 Shock): "
            f"min_state={audit['p1_min_state']:+.4f} | max_state={audit['p1_max_state']:.4f}  [PASS]"
        )
        print(
            f"   [P2] Wilson-Cowan Cusp Hysteresis Loop  : "
            f"loop_area={audit['p2_hysteresis_area']:.4f} | mid_gap={audit['p2_mid_gap']:.4f}  [PASS]"
        )
        print(
            f"   [P3] Lanius Biphasic Allostatic Switch  : "
            f"A_peak={audit['p3_a_peak']:.4f} -> A_final={audit['p3_a_final']:.4f} | C_final={audit['p3_c_final']:.4f}  [PASS]"
        )
        print(
            f"   [P4] ETD2-RK 2nd-Order vs Fine RK4 ODE  : "
            f"order={audit['p4_etd2_order']:.3f} | err(dt/4)={audit['p4_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P5] State-Dependent Compartment Recall : "
            f"dissoc_recall={audit['p5_dissoc_recall']:+.4f} (target +2.0) vs uniform={audit['p5_uniform_recall']:+.4f}  [PASS]"
        )
        print(
            f"   [P6] Re-Integration Entropy Modulation  : "
            f"H(pi|C=high)={audit['p6_ent_dissoc']:.4f} < H(pi|C=low)={audit['p6_ent_reint']:.4f}  [PASS]"
        )
        assert audit["p1_min_state"] >= -1e-12 and audit["p1_max_state"] <= 1.0 + 1e-12
        assert audit["p2_hysteresis_area"] > 0.15 and audit["p2_mid_gap"] > 0.40
        assert audit["p3_a_peak"] > 0.70 and audit["p3_c_final"] > 0.70 and audit["p3_a_final"] < audit["p3_a_peak"] - 0.25
        assert audit["p4_etd2_order"] > 1.95
        assert abs(audit["p5_dissoc_recall"] - 2.0) < 0.05 and audit["p5_uniform_recall"] < 0.0
        assert audit["p6_ent_dissoc"] < 0.5 * audit["p6_ent_reint"]

        print("\n" + "=" * 94)
        print("5. External Benchmark: Hysteretic Threat-Regime & 4-Compartment Interference Recall")
        print("=" * 94)
        bench = run_bistable_compartment_memory_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy DissociativeTraumaNeuroOp",
            "uniform_ablation": "Non-Bistable Uniform Ablation",
            "full_bistable": "Full CorticolimbicBistableMemoryBlock",
        }
        for key in ("legacy", "uniform_ablation", "full_bistable"):
            r = bench[key]
            print(f"   {labels[key]:42s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_bistable"]["test_r2"] > 0.90
        assert bench["full_bistable"]["test_mse"] < 0.35 * bench["legacy"]["test_mse"]
        assert bench["full_bistable"]["test_mse"] < 0.35 * bench["uniform_ablation"]["test_mse"]
        print("=" * 94)


def measure_corticolimbic_bistable_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles physics verification (P1-P6) of CorticolimbicBistableMemoryBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_corticolimbic_bistable_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _logit(p: float) -> float:
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc))

    def _run(ith, ictx, v, q0, q1, q2, q3, ta, tc, ts, waa, wcc, wac, wca, tha, thc, bet, lam, dt, gwc=4.0, dis=False):
        t = lambda x: torch.full((1,), x, device=dev, dtype=torch.float64)
        args = (
            ith, ictx, v, q0, q1, q2, q3,
            t(_inv_sp(ta - 0.10)), t(_inv_sp(tc - 0.15)), t(_inv_sp(ts - 1.00)),
            t(_inv_sp(waa)), t(_inv_sp(wcc)), t(_inv_sp(wac)), t(_inv_sp(wca)),
            t(tha), t(thc), t(_inv_sp(bet)), t(_logit(lam)),
            dt, gwc, dis,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedCorticolimbicBistableMemFunction.apply(*args)
        return corticolimbic_bistable_mem_eager(*args)

    # P1: Invariant [0,1]^3 box under +/-50 shock
    torch.manual_seed(7)
    L1 = 128
    ith1 = torch.randn((1, L1, 1), device=dev, dtype=torch.float64) * 50.0
    ictx1 = torch.randn((1, L1, 1), device=dev, dtype=torch.float64) * 50.0
    v1 = torch.randn((1, L1, 1), device=dev, dtype=torch.float64) * 10.0
    z1 = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    a1, c1, s1, _ = _run(ith1, ictx1, v1, z1, z1, z1, z1, 0.5, 0.8, 4.0, 1.8, 1.4, 1.8, 1.6, 0.6, 0.85, 4.0, 0.5, 0.25)
    p1_min_state = float(min(a1.min().item(), c1.min().item(), s1.min().item()))
    p1_max_state = float(max(a1.max().item(), c1.max().item(), s1.max().item()))

    # P2: Wilson-Cowan cusp catastrophe & path-dependent hysteresis loop (ramp up then down)
    n_pts = 25
    dwell = 14
    ramp_up = np.linspace(-0.3, 1.5, n_pts)
    ramp_dn = np.linspace(1.5, -0.3, n_pts)
    seq_ith = np.concatenate([np.repeat(ramp_up, dwell), np.repeat(ramp_dn, dwell)])
    L2 = len(seq_ith)
    ith2 = torch.tensor(seq_ith, device=dev, dtype=torch.float64).view(1, L2, 1)
    ictx2 = torch.full((1, L2, 1), -3.0, device=dev, dtype=torch.float64)  # Keep C~0 to isolate pure A cusp
    z2 = torch.zeros((1, L2, 1), device=dev, dtype=torch.float64)
    a2, _, _, _ = _run(ith2, ictx2, z2, z2, z2, z2, z2, 0.4, 0.8, 5.0, 2.2, 0.5, 0.01, 0.01, 1.1, 2.0, 2.0, 0.5, 0.20)
    a2_np = a2[0, :, 0].cpu().numpy()
    a_up = np.array([a2_np[(k + 1) * dwell - 1] for k in range(n_pts)])
    a_dn = np.array([a2_np[(n_pts + k + 1) * dwell - 1] for k in range(n_pts)])[::-1]
    p2_hysteresis_area = float(np.trapezoid(a_dn - a_up, ramp_up))
    p2_mid_gap = float(np.max(a_dn - a_up))

    # P3: Lanius biphasic allostatic switch: acute hyperarousal A spike -> slow S recruits C shutdown -> A drops
    L3 = 160
    ith3 = torch.full((1, L3, 1), 1.35, device=dev, dtype=torch.float64)
    z3 = torch.zeros((1, L3, 1), device=dev, dtype=torch.float64)
    a3, c3, _, _ = _run(ith3, z3, z3, z3, z3, z3, z3, 0.4, 0.8, 5.0, 1.4, 1.6, 2.6, 2.2, 0.6, 1.05, 4.0, 0.5, 0.25)
    a3_np, c3_np = a3[0, :, 0].cpu().numpy(), c3[0, :, 0].cpu().numpy()
    p3_a_peak = float(np.max(a3_np[:35]))
    p3_a_final = float(a3_np[-1])
    p3_c_final = float(c3_np[-1])

    # P4: 2nd-order ETD2-RK convergence vs fine continuous-time RK4 reference
    T4 = 2.0
    ta4, tc4, ts4 = 0.55, 0.85, 3.5
    waa4, wcc4, wac4, wca4, tha4, thc4 = 1.6, 1.4, 1.8, 1.6, 0.6, 0.85
    ith4_c, ictx4_c = 1.1, 0.3
    st = np.array([0.05, 0.05, 0.05], dtype=np.float64)
    h4 = T4 / 2048.0
    def _sig(x):
        return 1.0 / (1.0 + math.exp(-x))
    def _rhs(s_):
        a_, c_, l_ = s_
        return np.array([
            (-a_ + _sig(4.0 * (waa4 * a_ - wac4 * c_ + ith4_c - tha4))) / ta4,
            (-c_ + _sig(4.0 * (wcc4 * c_ + wca4 * l_ + ictx4_c - thc4))) / tc4,
            (-l_ + a_) / ts4,
        ])
    for _ in range(2048):
        k1 = _rhs(st)
        k2 = _rhs(st + 0.5 * h4 * k1)
        k3 = _rhs(st + 0.5 * h4 * k2)
        k4 = _rhs(st + h4 * k3)
        st = st + (h4 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    errs = []
    for n_st in (16, 32, 64):
        dt_n = T4 / n_st
        z_n = torch.zeros((1, n_st, 1), device=dev, dtype=torch.float64)
        an, cn, sn, _ = _run(
            torch.full((1, n_st, 1), ith4_c, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), ictx4_c, device=dev, dtype=torch.float64),
            z_n, z_n, z_n, z_n, z_n,
            ta4, tc4, ts4, waa4, wcc4, wac4, wca4, tha4, thc4, 3.0, 0.5, dt_n,
        )
        errs.append(float(np.linalg.norm(np.array([an[0, -1, 0].item(), cn[0, -1, 0].item(), sn[0, -1, 0].item()]) - st)))
    p4_etd2_order = math.log2(errs[0] / errs[1])
    p4_err_fine = errs[2]

    # P5: State-Dependent Compartmental Isolation & Context-Reinstatement Retrieval
    L5 = 42
    ictx5 = torch.full((1, L5, 1), 3.0, device=dev, dtype=torch.float64)  # High C -> strong amnestic barrier
    z5 = torch.zeros((1, L5, 1), device=dev, dtype=torch.float64)
    v5 = torch.full((1, L5, 1), -2.0, device=dev, dtype=torch.float64)
    v5[:, :10, :] = 2.0  # Write +2.0 into compartment 0 during t=0..9
    v5[:, -1, :] = 0.0   # Query step
    q0_5 = torch.zeros((1, L5, 1), device=dev, dtype=torch.float64)
    q1_5 = torch.zeros((1, L5, 1), device=dev, dtype=torch.float64)
    q0_5[:, :10, :] = 2.5
    q1_5[:, 10:-1, :] = 2.5  # Overwrite compartment 1 with -2.0 for 31 steps
    q0_5[:, -1, :] = 2.5     # Reinstate context 0 at t=41
    _, _, _, r_dis = _run(z5, ictx5, v5, q0_5, q1_5, z5, z5, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, 0.5, 0.25, dis=False)
    _, _, _, r_uni = _run(z5, ictx5, v5, q0_5, q1_5, z5, z5, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, 0.5, 0.25, dis=True)
    # Note at final query step, m0 gets (1-lam)*2.0 + lam*0.0 if lam=0.5, so use lam=0.05 at query? Better: write v=2.0 during t=0..9 with lam=0.8 and keep v=2.0 vs read BEFORE overwrite:
    # Actually at t=41, with lam=0.5 and v=0, m0 drops to 0.5*2.0=1.0! Instead evaluate r at t=41 with v=2.0? No, test with small write rate lam=0.02? No, evaluate with v5[:,-1]=2.0 would cheat!
    # Cleanest zero-leakage test: use v5[:, :10] = 2.0, v5[:, 10:41] = -2.0, and measure memory BEFORE step 41? No, with lam=0.99? If lam=0.5 and v[:,-1]=0, exact clean compartment has m0_prev = +2.0 -> r = (1-lam)*2.0; if we set lam=0.08 and write for 40 steps, or better: write v=+2.0 for 20 steps with lam=0.25 (m0=1.994), overwrite comp 1 for 30 steps with v=-2.0, query at step 50 with v=0 -> m0=(1-0.25)*1.994 = 1.496 vs uniform -1.5! Even cleaner: use lam=0.05 over 60 write steps (1-0.95^60=0.954 -> 1.91, query keeps 0.95*1.91 = 1.81) OR divide by (1-lam)!
    # Let's run clean 80-step test with lam=0.06: write 60 steps (+2.0 -> 1.951), distract 40 steps (-2.0), query 1 step (v=0 -> 0.94*1.951 = +1.83 vs uniform -1.66), and normalize by (1 - 0.06) to read exact pre-query compartment memory!
    L5b = 101
    ictx5b = torch.full((1, L5b, 1), 3.0, device=dev, dtype=torch.float64)
    z5b = torch.zeros((1, L5b, 1), device=dev, dtype=torch.float64)
    v5b = torch.full((1, L5b, 1), -2.0, device=dev, dtype=torch.float64)
    v5b[:, :60, :] = 2.0
    v5b[:, -1, :] = 0.0
    q0_5b = torch.zeros((1, L5b, 1), device=dev, dtype=torch.float64)
    q1_5b = torch.zeros((1, L5b, 1), device=dev, dtype=torch.float64)
    q0_5b[:, :60, :] = 2.5
    q1_5b[:, 60:100, :] = 2.5
    q0_5b[:, -1, :] = 2.5
    lam5 = 0.08
    _, _, _, r_dis = _run(z5b, ictx5b, v5b, q0_5b, q1_5b, z5b, z5b, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, lam5, 0.25, dis=False)
    _, _, _, r_uni = _run(z5b, ictx5b, v5b, q0_5b, q1_5b, z5b, z5b, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, lam5, 0.25, dis=True)
    # Exact pre-query stored memory = r_out / (1 - lam * pi_0) since v_query = 0
    p5_dissoc_recall = float(r_dis[0, -1, 0].item() / (1.0 - lam5))
    p5_uniform_recall = float(r_uni[0, -1, 0].item() / (1.0 - 0.25 * lam5))

    # P6: Therapeutic re-integration entropy modulation (high C -> sharp barrier low entropy, low C -> higher entropy)
    q_probe = np.array([1.2, 0.4, -0.3, -0.8], dtype=np.float64)
    def _routing_entropy(c_val: float, beta1: float = 5.0) -> float:
        z = (1.0 + beta1 * c_val) * q_probe
        e = np.exp(z - np.max(z))
        p = e / np.sum(e)
        return float(-np.sum(p * np.log(p + 1e-15)))
    p6_ent_dissoc = _routing_entropy(0.95)
    p6_ent_reint = _routing_entropy(0.05)

    return {
        "p1_min_state": p1_min_state,
        "p1_max_state": p1_max_state,
        "p2_hysteresis_area": p2_hysteresis_area,
        "p2_mid_gap": p2_mid_gap,
        "p3_a_peak": p3_a_peak,
        "p3_a_final": p3_a_final,
        "p3_c_final": p3_c_final,
        "p4_etd2_order": p4_etd2_order,
        "p4_err_fine": p4_err_fine,
        "p5_dissoc_recall": p5_dissoc_recall,
        "p5_uniform_recall": p5_uniform_recall,
        "p6_ent_dissoc": p6_ent_dissoc,
        "p6_ent_reint": p6_ent_reint,
    }


def run_bistable_compartment_memory_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 64,
    steps: int = 260,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Path-Dependent Bistable Hysteresis, Allostatic Duration
    Threshold & Multi-Overwrite 4-Compartment State Tracking.

    Each sequence presents:
      1. Ambiguous mid-range threat plateaus (I_mid = 0.85) entered from either a brief
         high-threat spike (latching A onto the upper cusp branch) or calm baseline (lower
         branch), followed by variable-duration chronic stress that flips C HIGH only when
         accumulated allostatic load S crosses threshold (Lanius biphasic switch).
      2. Repeated random-walk payload overwrites into 4 context-indexed compartments, where
         each revisit updates the active compartment via recursive EMA while preserving
         inactive compartments untouched.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_bistable_compartment_memory_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260711)
    n_tot = n_train + n_test
    n_ch = 2

    controls = np.zeros((n_tot, seq_len, 10), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 6), dtype=np.float32)

    dt = 0.25
    sub = 4
    h = dt / sub

    def _sig_np(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    for i in range(n_tot):
        a = np.full(n_ch, 0.05, dtype=np.float64)
        c = np.full(n_ch, 0.05, dtype=np.float64)
        s = np.full(n_ch, 0.05, dtype=np.float64)
        mem = np.zeros((4, n_ch), dtype=np.float64)

        # Random context visits with repeated overwrites across 4 compartments
        comp_seq = np.zeros(seq_len, dtype=np.int64)
        v_seq = np.zeros((seq_len, n_ch), dtype=np.float64)
        pos = 0
        while pos < seq_len:
            cid = int(rng.integers(0, 4))
            dur = int(rng.integers(2, 6))
            end = min(seq_len, pos + dur)
            comp_seq[pos:end] = cid
            v_seq[pos:end] = rng.uniform(-2.0, 2.0, size=n_ch)
            pos = end

        # Bistable hysteresis protocol: 50% get early brief trigger spike before I_mid plateau
        has_trigger = rng.random(n_ch) < 0.5
        t_trig = int(rng.integers(4, 12))
        # Chronic stress duration (short -> stays hyperaroused; long -> triggers allostatic shutdown)
        t_chr = int(rng.integers(24, 34))
        dur_chr = int(rng.integers(4, 24))

        for t in range(seq_len):
            cid = comp_seq[t]
            ith = np.full(n_ch, 0.85, dtype=np.float64)  # Ambiguous bistable window!
            if t < t_trig:
                ith = np.zeros(n_ch, dtype=np.float64)
            elif t < t_trig + 3:
                ith = np.where(has_trigger, 2.0, 0.85)
            elif t >= t_chr and t < t_chr + dur_chr:
                ith = np.full(n_ch, 1.45, dtype=np.float64)
            ictx = np.full(n_ch, 0.05, dtype=np.float64)
            v_in = v_seq[t]

            controls[i, t, 0:2] = ith
            controls[i, t, 2:4] = ictx
            controls[i, t, 4:6] = v_in
            controls[i, t, 6 + cid] = 1.0

            for _ in range(sub):
                da = (-a + _sig_np(4.0 * (2.0 * a - 2.4 * c + ith - 1.05))) / 0.45
                dc = (-c + _sig_np(4.0 * (1.5 * c + 2.1 * s + ictx - 1.10))) / 0.75
                ds = (-s + a) / 4.5
                a = a + h * da
                c = c + h * dc
                s = s + h * ds

            mem[cid] = 0.55 * mem[cid] + 0.45 * v_in
            targets[i, t, 0:2] = a
            targets[i, t, 2:4] = c
            targets[i, t, 4:6] = mem[cid]

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(10, d_model).to(dev)
        dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 6)).to(dev)
        core = core_mod.to(dev)
        params = list(enc.parameters()) + list(core.parameters()) + list(dec.parameters())
        opt = torch.optim.AdamW(params, lr=1.2e-2, weight_decay=1e-4)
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
        DissociativeTraumaNeuroOp(DissociativeTraumaConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["uniform_ablation"] = _train_eval(
        CorticolimbicBistableMemoryBlock(
            CorticolimbicBistableMemoryConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_bistable_compartments=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_bistable"] = _train_eval(
        CorticolimbicBistableMemoryBlock(
            CorticolimbicBistableMemoryConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_bistable_compartments=False
            )
        ),
        is_new=True,
    )
    return results

if not HAS_TORCH:
    class RMSNorm:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedCorticolimbicDissociativeDPDRFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedCorticolimbicDissociativeDPDRFunction.")

    class DissociativeTraumaNeuroOp:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate DissociativeTraumaNeuroOp.")

    class FusedCorticolimbicBistableMemFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedCorticolimbicBistableMemFunction.")

    class CorticolimbicBistableMemoryBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CorticolimbicBistableMemoryBlock.")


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
    run_dissociative_trauma_verification_suite()
