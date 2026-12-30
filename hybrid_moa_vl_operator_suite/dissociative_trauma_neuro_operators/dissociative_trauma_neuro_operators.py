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
   plus per-row partial `GradTheta`, `GradKappa`, `GradAlphaHyper`, `GradGammaDpdr`)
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
        tl.store(GradTheta_ptr + row_id * D_MODEL + cols, d_theta.to(GradTheta_ptr.dtype.element_ty), mask=mask)
        tl.store(GradKappa_ptr + row_id * D_MODEL + cols, d_kappa.to(GradKappa_ptr.dtype.element_ty), mask=mask)
        tl.store(GradAlphaHyper_ptr + row_id * D_MODEL + cols, d_alphahyper.to(GradAlphaHyper_ptr.dtype.element_ty), mask=mask)
        tl.store(GradGammaDpdr_ptr + row_id * D_MODEL + cols, d_gammadpdr.to(GradGammaDpdr_ptr.dtype.element_ty), mask=mask)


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
    class _LazyDiagDict(dict):
        """读取诊断值时再转换设备标量，保留可微辅助张量。"""

        def __getitem__(self, key):
            value = super().__getitem__(key)
            if isinstance(value, torch.Tensor) and value.ndim == 0:
                value = value.detach().item()
                self[key] = value
            return value

        def get(self, key, default=None):
            return self[key] if key in self else default

        def _materialize(self):
            for key in self:
                self[key]

        def values(self):
            self._materialize()
            return super().values()

        def items(self):
            self._materialize()
            return super().items()

        def copy(self):
            self._materialize()
            return super().copy()

        def __repr__(self):
            return repr(self.copy())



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
            if HAS_TRITON and x_sens.is_cuda and x_sens.shape[-1] <= 1024:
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
                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                d_theta = theta_dissoc.new_empty((num_rows, *theta_dissoc.shape), dtype=acc_dtype)
                d_kappa = kappa_dissoc.new_empty((num_rows, *kappa_dissoc.shape), dtype=acc_dtype)
                d_alphahyper = alpha_hyper.new_empty((num_rows, *alpha_hyper.shape), dtype=acc_dtype)
                d_gammadpdr = gamma_dpdr.new_empty((num_rows, *gamma_dpdr.shape), dtype=acc_dtype)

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
                d_theta = d_theta.sum(dim=0)
                d_kappa = d_kappa.sum(dim=0)
                d_alphahyper = d_alphahyper.sum(dim=0)
                d_gammadpdr = d_gammadpdr.sum(dim=0)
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
                mean_g_shut = g_shut_tensor.detach().mean()
                offdiag = ~torch.eye(C, dtype=torch.bool, device=x.device)
                mean_perm = (perm_norm.masked_fill(~offdiag, 0.0).sum() / (C * (C - 1))) if C > 1 else 0.0
            diagnostics: Dict[str, object] = _LazyDiagDict({
                "g_shut_tensor": g_shut_tensor,
                "mean_corticolimbic_shutdown_gate": mean_g_shut,
                "mean_offdiag_amnestic_permeability": mean_perm,
            })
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
        if L == 0:
            empty = torch.empty((B, 0, M), device=i_threat.device, dtype=orig_dtype)
            return empty, empty.clone(), empty.clone(), empty.clone()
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
            if L == 0 or B == 0:
                ctx.is_empty = True
                ctx.is_fp64 = i_threat.dtype == torch.float64
                ctx.save_for_backward(
                    i_threat, i_ctx, v_mem, q0, q1, q2, q3,
                    tau_a_raw, tau_c_raw, tau_s_raw,
                    w_aa_raw, w_cc_raw, w_ac_raw, w_ca_raw,
                    theta_a, theta_c, beta_bar_raw, lam_mem_raw,
                )
                empty = torch.empty((B, L, M), device=i_threat.device, dtype=i_threat.dtype)
                return empty, empty.clone(), empty.clone(), empty.clone()
            ctx.is_empty = False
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
            if getattr(ctx, "is_empty", False):
                return tuple(torch.zeros_like(t) for t in ctx.saved_tensors) + (None, None, None)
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
            # Per-drive orthogonal init preserves unit variance per physical channel at initialization.
            with torch.no_grad():
                for _ch in self.in_proj.weight.chunk(7, dim=0):
                    nn.init.orthogonal_(_ch, gain=1.0)
                nn.init.orthogonal_(self.out_proj.weight, gain=1.0)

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
                diagnostics: Dict[str, object] = _LazyDiagDict({
                    "g_shut_tensor": g_shut_tensor,
                    "mean_amygdala_arousal": a.float().mean(),
                    "mean_vmpfc_shutdown": c.float().mean(),
                    "mean_allostatic_load": s.float().mean(),
                    "max_state_bound_err": (
                        torch.stack((
                            (a.float().max() - 1.0).clamp_min(0.0),
                            (-a.float().min()).clamp_min(0.0),
                            (c.float().max() - 1.0).clamp_min(0.0),
                            (-c.float().min()).clamp_min(0.0),
                        )).max()
                    ),
                })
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
