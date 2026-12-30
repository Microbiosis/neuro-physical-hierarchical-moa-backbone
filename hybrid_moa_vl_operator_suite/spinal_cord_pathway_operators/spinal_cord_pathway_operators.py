"""
Human Lower Central Nervous System (Spinal Cord) Neural Pathway Operator Library
(`spinal_cord_pathway_operators.py`).

A standalone deep learning feature operator library translating spinal cord
neuroanatomy and lower CNS sensorimotor reflex/oscillatory pathways into
end-to-end differentiable PyTorch operators (`nn.Module` & `torch.autograd.Function`),
fused Triton GPU Kernels (`@triton.jit`), and analytical NumPy forward/backward
verification kernels.

Core Spinal Cord Neuroscience Pathways Mapped to Neural Operators:
1. Dorsal Horn Gate Control & Primary Afferent Depolarization (PAD) (Melzack & Wall):
   Splits incoming sensory signals into fast myelinated A-beta proprioceptive
   fibers (`X_abeta`) and slow unmyelinated C/A-delta nociceptive fibers (`X_c`),
   modulated by descending corticospinal control (`X_desc`). GABAergic dorsal horn
   interneurons apply presynaptic PAD gating:
       G_pad = exp(-kappa_pad * (X_abeta^2 + beta_desc * X_desc^2))
       S     = X_abeta + G_pad * tanh(X_c)
2. Monosynaptic Stretch Reflex & Sherrington Ia Reciprocal Inhibition:
   Partitions spinal channels into paired Agonist/Flexor (`S_f` in [0..D/2)) and
   Antagonist/Extensor (`S_e` in [D/2..D)) motor pools. Ia inhibitory interneurons
   cross-inhibit opposing pools to prevent co-contraction:
       R_f = S_f - gamma_ia * (S_e / (1 + S_e^2))
       R_e = S_e - gamma_ia * (S_f / (1 + S_f^2))
3. Ventral Horn Renshaw Cell Recurrent Inhibition (Renshaw / Eccles):
   Motoneuron axon collaterals excite glycinergic Renshaw interneurons that feed
   back to divisively suppress excessive motor discharge:
       M_f = R_f / (1 + lambda_rc_f * R_f^2)
       M_e = R_e / (1 + lambda_rc_e * R_e^2)
4. Spinal Central Pattern Generator (CPG) Half-Center Oscillator & Propriospinal Tract:
   Generates intrinsic rostro-caudal traveling-wave rhythmicity across spinal
   segments t = 0..L-1 with quadrature Flexor-Extensor phase coupling, alongside
   ascending/descending intersegmental propriospinal propagation.
5. Fused Triton GPU Kernels (`@triton.jit`):
   Processes paired Flexor-Extensor channels in SRAM to fuse Dorsal Gate Control,
   Ia Reciprocal Cross-Inhibition, Renshaw Recurrent Stabilization, and CPG
   Rhythmic Drive in a single HBM -> SRAM -> HBM pass.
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
class SpinalCordPathwayConfig:
    """Configuration for the Spinal Cord Neural Pathway Operator."""
    d_model: int = 256                    # Must be even (split into D/2 Flexor + D/2 Extensor pools)
    n_heads: int = 8
    beta_desc: float = 0.50               # Descending corticospinal contribution to dorsal PAD gate
    kappa_pad_init: float = 0.60          # Dorsal horn presynaptic PAD gating strength
    gamma_ia_init: float = 0.45           # Sherrington Ia reciprocal inhibition coupling
    lambda_rc_init: float = 0.35          # Ventral horn Renshaw cell recurrent inhibition scale
    alpha_cpg_init: float = 0.25          # Spinal CPG half-center oscillator amplitude
    propriospinal_decay: float = 0.20     # Intersegmental rostro-caudal conduction attenuation
    rms_norm_eps: float = 1e-6


@dataclass
class SpinalCPGReflexODEConfig:
    """Configuration for the Biophysical 5-State Matsuoka CPG + Ia Reflex + Renshaw ODE Operator."""
    d_model: int = 256
    num_pools: Optional[int] = None       # Flexor-Extensor motor pool pairs M (defaults to max(1, d_model // 2))
    dt_step: float = 0.20                 # ETD2-RK integration step Delta t > 0
    tau_u_init: float = 0.60              # Motoneuron / CPG membrane time constant tau_u
    tau_v_init: float = 2.80              # Slow Ca2+-activated K+ adaptation time constant tau_v
    tau_rc_init: float = 0.50             # Ventral horn Renshaw cell time constant tau_rc
    b_adapt_init: float = 2.80            # Spike-frequency adaptation strength b_adapt
    w_ia_init: float = 2.40               # Sherrington Ia reciprocal inhibition weight w_ia
    w_rc_init: float = 0.45               # Renshaw cell recurrent inhibition weight w_rc
    kappa_pad_init: float = 0.80          # Melzack-Wall dorsal horn PAD presynaptic gate strength
    beta_desc: float = 0.50               # Descending analgesia weighting in PAD gate
    phi_beta: float = 2.0                 # Smooth firing-rate softplus sharpness beta
    disable_reciprocal_adaptation: bool = False  # Ablation: disable Ia reciprocal inhibition & adaptation
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.num_pools is None:
            self.num_pools = max(1, self.d_model // 2)
        if self.num_pools <= 0 or self.dt_step <= 0.0:
            raise ValueError("num_pools and dt_step must be positive.")
        if not math.isfinite(self.phi_beta) or self.phi_beta <= 0.0:
            raise ValueError(f"phi_beta must be finite and positive, got {self.phi_beta!r}.")


# ==============================================================================
# 2. Fused Triton GPU Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _sp_exp(x, FP64: tl.constexpr):
        return tld.exp(x) if FP64 else tl.exp(x)

    @triton.jit
    def _sp_log(x, FP64: tl.constexpr):
        return tld.log(x) if FP64 else tl.log(x)

    @triton.jit
    def _sp_softplus(x, FP64: tl.constexpr):
        return tl.maximum(x, 0.0) + _sp_log(1.0 + _sp_exp(-tl.abs(x), FP64), FP64)

    @triton.jit
    def _sp_sigmoid(x, FP64: tl.constexpr):
        ax = tl.abs(x)
        e = _sp_exp(-ax, FP64)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _sp_phi(u, beta_v, FP64: tl.constexpr):
        return _sp_softplus(beta_v * u, FP64) / beta_v

    @triton.jit(do_not_specialize=["L_SEQ"])
    def fused_spinal_dorsal_reflex_renshaw_fwd_kernel(
        XAbeta_ptr,     # [B, L, D] fast myelinated A-beta sensory afferents
        XC_ptr,         # [B, L, D] slow unmyelinated C-fiber afferents
        XDesc_ptr,      # [B, L, D] descending corticospinal tract modulation
        KappaPad_ptr,   # [D] dorsal horn PAD presynaptic gate strength
        GammaIa_ptr,    # [D_HALF] Ia reciprocal inhibition weight between Flexor/Extensor pairs
        LambdaRc_ptr,   # [D] ventral horn Renshaw cell recurrent inhibition factor
        AlphaCpg_ptr,   # [D] CPG half-center oscillator amplitude
        OmegaCpg_ptr,   # [D_HALF] CPG segmental frequency per motor pair
        Out_ptr,        # [B, L, D] ventral root motor output
        L_SEQ,
        D_MODEL: tl.constexpr,
        D_HALF: tl.constexpr,
        beta_desc: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Each program instance handles one (b, l) spinal segment across paired
        Flexor [0..D_HALF) and Extensor [D_HALF..D_MODEL) channels in SRAM.
        """
        row_id = tl.program_id(0)
        l_idx = row_id % L_SEQ
        t_seg = l_idx.to(ACC)
        bdesc_v = tl.full((), beta_desc, dtype=ACC)

        for d0 in range(0, D_HALF, BLOCK_DH):
            cols = d0 + tl.arange(0, BLOCK_DH)
            mask = cols < D_HALF

            off_f = row_id * D_MODEL + cols
            off_e = row_id * D_MODEL + D_HALF + cols

            xa_f = tl.load(XAbeta_ptr + off_f, mask=mask, other=0.0).to(ACC)
            xa_e = tl.load(XAbeta_ptr + off_e, mask=mask, other=0.0).to(ACC)
            xc_f = tl.load(XC_ptr + off_f, mask=mask, other=0.0).to(ACC)
            xc_e = tl.load(XC_ptr + off_e, mask=mask, other=0.0).to(ACC)
            xd_f = tl.load(XDesc_ptr + off_f, mask=mask, other=0.0).to(ACC)
            xd_e = tl.load(XDesc_ptr + off_e, mask=mask, other=0.0).to(ACC)

            kap_f = tl.load(KappaPad_ptr + cols, mask=mask, other=0.0).to(ACC)
            kap_e = tl.load(KappaPad_ptr + D_HALF + cols, mask=mask, other=0.0).to(ACC)
            gam_ia = tl.load(GammaIa_ptr + cols, mask=mask, other=0.0).to(ACC)
            lam_f = tl.load(LambdaRc_ptr + cols, mask=mask, other=0.0).to(ACC)
            lam_e = tl.load(LambdaRc_ptr + D_HALF + cols, mask=mask, other=0.0).to(ACC)
            alp_f = tl.load(AlphaCpg_ptr + cols, mask=mask, other=0.0).to(ACC)
            alp_e = tl.load(AlphaCpg_ptr + D_HALF + cols, mask=mask, other=0.0).to(ACC)
            omega = tl.load(OmegaCpg_ptr + cols, mask=mask, other=0.0).to(ACC)

            pad_ef = xa_f * xa_f + bdesc_v * xd_f * xd_f
            pad_ee = xa_e * xa_e + bdesc_v * xd_e * xd_e
            phase = omega * t_seg
            if FP64:
                g_pad_f = tld.exp(-kap_f * pad_ef)
                g_pad_e = tld.exp(-kap_e * pad_ee)
                tanh_xc_f = tld.tanh(xc_f)
                tanh_xc_e = tld.tanh(xc_e)
                sin_ph = tld.sin(phase)
                cos_ph = tld.cos(phase)
            else:
                g_pad_f = tl.exp(-kap_f * pad_ef)
                g_pad_e = tl.exp(-kap_e * pad_ee)
                tanh_xc_f = 2.0 * tl.sigmoid(2.0 * xc_f) - 1.0
                tanh_xc_e = 2.0 * tl.sigmoid(2.0 * xc_e) - 1.0
                sin_ph = tl.sin(phase)
                cos_ph = tl.cos(phase)

            s_f = xa_f + g_pad_f * tanh_xc_f
            s_e = xa_e + g_pad_e * tanh_xc_e

            inh_from_e = s_e / (1.0 + s_e * s_e)
            inh_from_f = s_f / (1.0 + s_f * s_f)
            r_f = s_f - gam_ia * inh_from_e
            r_e = s_e - gam_ia * inh_from_f

            out_f = (r_f / (1.0 + lam_f * r_f * r_f)) + alp_f * sin_ph
            out_e = (r_e / (1.0 + lam_e * r_e * r_e)) + alp_e * cos_ph

            tl.store(Out_ptr + off_f, out_f.to(Out_ptr.dtype.element_ty), mask=mask)
            tl.store(Out_ptr + off_e, out_e.to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L_SEQ"])
    def fused_spinal_dorsal_reflex_renshaw_bwd_kernel(
        GradOut_ptr,        # [B, L, D] upstream gradient
        XAbeta_ptr,         # [B, L, D]
        XC_ptr,             # [B, L, D]
        XDesc_ptr,          # [B, L, D]
        KappaPad_ptr,       # [D]
        GammaIa_ptr,        # [D_HALF]
        LambdaRc_ptr,       # [D]
        AlphaCpg_ptr,       # [D]
        OmegaCpg_ptr,       # [D_HALF]
        GradXAbeta_ptr,     # [B, L, D] output grad
        GradXC_ptr,         # [B, L, D] output grad
        GradXDesc_ptr,      # [B, L, D] output grad
        GradKappaPad_ptr,   # [rows, D] partial parameter grad in ACC
        GradGammaIa_ptr,    # [rows, D_HALF] partial parameter grad in ACC
        GradLambdaRc_ptr,   # [rows, D] partial parameter grad in ACC
        GradAlphaCpg_ptr,   # [rows, D] partial parameter grad in ACC
        GradOmegaCpg_ptr,   # [rows, D_HALF] partial parameter grad in ACC
        L_SEQ,
        D_MODEL: tl.constexpr,
        D_HALF: tl.constexpr,
        beta_desc: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused Analytical Backward Kernel for the Spinal Dorsal-Reflex-Renshaw Operator.
        Computes coupled Flexor-Extensor input gradients (dXAbeta, dXC, dXDesc) and
        all 5 parameter gradients in SRAM.
        """
        row_id = tl.program_id(0)
        l_idx = row_id % L_SEQ
        t_seg = l_idx.to(ACC)
        bdesc_v = tl.full((), beta_desc, dtype=ACC)

        for d0 in range(0, D_HALF, BLOCK_DH):
            cols = d0 + tl.arange(0, BLOCK_DH)
            mask = cols < D_HALF

            off_f = row_id * D_MODEL + cols
            off_e = row_id * D_MODEL + D_HALF + cols

            dout_f = tl.load(GradOut_ptr + off_f, mask=mask, other=0.0).to(ACC)
            dout_e = tl.load(GradOut_ptr + off_e, mask=mask, other=0.0).to(ACC)

            xa_f = tl.load(XAbeta_ptr + off_f, mask=mask, other=0.0).to(ACC)
            xa_e = tl.load(XAbeta_ptr + off_e, mask=mask, other=0.0).to(ACC)
            xc_f = tl.load(XC_ptr + off_f, mask=mask, other=0.0).to(ACC)
            xc_e = tl.load(XC_ptr + off_e, mask=mask, other=0.0).to(ACC)
            xd_f = tl.load(XDesc_ptr + off_f, mask=mask, other=0.0).to(ACC)
            xd_e = tl.load(XDesc_ptr + off_e, mask=mask, other=0.0).to(ACC)

            kap_f = tl.load(KappaPad_ptr + cols, mask=mask, other=0.0).to(ACC)
            kap_e = tl.load(KappaPad_ptr + D_HALF + cols, mask=mask, other=0.0).to(ACC)
            gam_ia = tl.load(GammaIa_ptr + cols, mask=mask, other=0.0).to(ACC)
            lam_f = tl.load(LambdaRc_ptr + cols, mask=mask, other=0.0).to(ACC)
            lam_e = tl.load(LambdaRc_ptr + D_HALF + cols, mask=mask, other=0.0).to(ACC)
            alp_f = tl.load(AlphaCpg_ptr + cols, mask=mask, other=0.0).to(ACC)
            alp_e = tl.load(AlphaCpg_ptr + D_HALF + cols, mask=mask, other=0.0).to(ACC)
            omega = tl.load(OmegaCpg_ptr + cols, mask=mask, other=0.0).to(ACC)

            pad_ef = xa_f * xa_f + bdesc_v * xd_f * xd_f
            pad_ee = xa_e * xa_e + bdesc_v * xd_e * xd_e
            phase = omega * t_seg
            if FP64:
                g_pad_f = tld.exp(-kap_f * pad_ef)
                g_pad_e = tld.exp(-kap_e * pad_ee)
                tanh_xc_f = tld.tanh(xc_f)
                tanh_xc_e = tld.tanh(xc_e)
                sin_ph = tld.sin(phase)
                cos_ph = tld.cos(phase)
            else:
                g_pad_f = tl.exp(-kap_f * pad_ef)
                g_pad_e = tl.exp(-kap_e * pad_ee)
                tanh_xc_f = 2.0 * tl.sigmoid(2.0 * xc_f) - 1.0
                tanh_xc_e = 2.0 * tl.sigmoid(2.0 * xc_e) - 1.0
                sin_ph = tl.sin(phase)
                cos_ph = tl.cos(phase)

            s_f = xa_f + g_pad_f * tanh_xc_f
            s_e = xa_e + g_pad_e * tanh_xc_e

            denom_sf = 1.0 + s_f * s_f
            denom_se = 1.0 + s_e * s_e
            inh_from_e = s_e / denom_se
            inh_from_f = s_f / denom_sf
            r_f = s_f - gam_ia * inh_from_e
            r_e = s_e - gam_ia * inh_from_f

            # 0. CPG parameter gradients
            d_alp_f = dout_f * sin_ph
            d_alp_e = dout_e * cos_ph
            d_omega = (dout_f * alp_f * cos_ph - dout_e * alp_e * sin_ph) * t_seg

            # 1. Derivative through Renshaw Cell Recurrent Inhibition
            rf_sq = r_f * r_f
            re_sq = r_e * r_e
            denom_rc_f = 1.0 + lam_f * rf_sq
            denom_rc_e = 1.0 + lam_e * re_sq
            d_lam_f = dout_f * (-r_f * rf_sq / (denom_rc_f * denom_rc_f))
            d_lam_e = dout_e * (-r_e * re_sq / (denom_rc_e * denom_rc_e))
            d_rf = dout_f * (1.0 - lam_f * rf_sq) / (denom_rc_f * denom_rc_f)
            d_re = dout_e * (1.0 - lam_e * re_sq) / (denom_rc_e * denom_rc_e)

            # 2. Derivative through Sherrington Ia Reciprocal Cross-Inhibition
            d_gam_ia = -d_rf * inh_from_e - d_re * inh_from_f
            dinh_dsf = (1.0 - s_f * s_f) / (denom_sf * denom_sf)
            dinh_dse = (1.0 - s_e * s_e) / (denom_se * denom_se)
            d_sf = d_rf - d_re * gam_ia * dinh_dsf
            d_se = d_re - d_rf * gam_ia * dinh_dse

            # 3. Derivative through Dorsal Horn Gate Control (PAD)
            dgpad_f = d_sf * tanh_xc_f * g_pad_f
            dgpad_e = d_se * tanh_xc_e * g_pad_e
            d_kap_f = -dgpad_f * pad_ef
            d_kap_e = -dgpad_e * pad_ee

            dxa_f = d_sf + dgpad_f * (-2.0 * kap_f * xa_f)
            dxa_e = d_se + dgpad_e * (-2.0 * kap_e * xa_e)
            dxc_f = d_sf * g_pad_f * (1.0 - tanh_xc_f * tanh_xc_f)
            dxc_e = d_se * g_pad_e * (1.0 - tanh_xc_e * tanh_xc_e)
            dxd_f = dgpad_f * (-2.0 * kap_f * bdesc_v * xd_f)
            dxd_e = dgpad_e * (-2.0 * kap_e * bdesc_v * xd_e)

            tl.store(GradXAbeta_ptr + off_f, dxa_f.to(GradXAbeta_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXAbeta_ptr + off_e, dxa_e.to(GradXAbeta_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXC_ptr + off_f, dxc_f.to(GradXC_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXC_ptr + off_e, dxc_e.to(GradXC_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXDesc_ptr + off_f, dxd_f.to(GradXDesc_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXDesc_ptr + off_e, dxd_e.to(GradXDesc_ptr.dtype.element_ty), mask=mask)

            tl.store(GradKappaPad_ptr + row_id * D_MODEL + cols, d_kap_f.to(GradKappaPad_ptr.dtype.element_ty), mask=mask)
            tl.store(GradKappaPad_ptr + row_id * D_MODEL + D_HALF + cols, d_kap_e.to(GradKappaPad_ptr.dtype.element_ty), mask=mask)
            tl.store(GradGammaIa_ptr + row_id * D_HALF + cols, d_gam_ia.to(GradGammaIa_ptr.dtype.element_ty), mask=mask)
            tl.store(GradLambdaRc_ptr + row_id * D_MODEL + cols, d_lam_f.to(GradLambdaRc_ptr.dtype.element_ty), mask=mask)
            tl.store(GradLambdaRc_ptr + row_id * D_MODEL + D_HALF + cols, d_lam_e.to(GradLambdaRc_ptr.dtype.element_ty), mask=mask)
            tl.store(GradAlphaCpg_ptr + row_id * D_MODEL + cols, d_alp_f.to(GradAlphaCpg_ptr.dtype.element_ty), mask=mask)
            tl.store(GradAlphaCpg_ptr + row_id * D_MODEL + D_HALF + cols, d_alp_e.to(GradAlphaCpg_ptr.dtype.element_ty), mask=mask)
            tl.store(GradOmegaCpg_ptr + row_id * D_HALF + cols, d_omega.to(GradOmegaCpg_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _spinal_cpg_renshaw_ode_fwd_kernel(
        Iaf_ptr, Iae_ptr, Icf_ptr, Ice_ptr, Idesc_ptr,
        TauURaw_ptr, TauVRaw_ptr, TauRRaw_ptr,
        BAdaptRaw_ptr, WIaRaw_ptr, WRcRaw_ptr, KappaRaw_ptr,
        ITonic_ptr, InitUf_ptr, InitUe_ptr,
        Uf_ptr, Ue_ptr, Vf_ptr, Ve_ptr, Rc_ptr,
        L, M,
        stride_b, stride_l,
        DT_STEP: tl.constexpr,
        BETA_DESC: tl.constexpr,
        PHI_BETA: tl.constexpr,
        DISABLE_CPG: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent-SRAM 2nd-order Exponential Midpoint (ETD2-RK) Forward Scan for the
        5-State Biophysical Spinal Cord Matsuoka CPG + Sherrington Ia + Renshaw Cell +
        Melzack-Wall Dorsal Horn PAD ODE.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        dt_v = tl.full((), DT_STEP, dtype=ACC)
        half_dt = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        bdesc_v = tl.full((), BETA_DESC, dtype=ACC)
        pbeta_v = tl.full((), PHI_BETA, dtype=ACC)

        tau_u = _sp_softplus(tl.load(TauURaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.05, dtype=ACC)
        tau_v = _sp_softplus(tl.load(TauVRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.20, dtype=ACC)
        tau_r = _sp_softplus(tl.load(TauRRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.05, dtype=ACC)

        if DISABLE_CPG:
            b_ad = tl.zeros([BLOCK_M], dtype=ACC)
            w_ia = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            b_ad = _sp_softplus(tl.load(BAdaptRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
            w_ia = _sp_softplus(tl.load(WIaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        w_rc = _sp_softplus(tl.load(WRcRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        kappa = _sp_softplus(tl.load(KappaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        i_tonic = tl.load(ITonic_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        # Precompute exact exponential decay factors outside time loop
        au_h = _sp_exp(-half_dt / tau_u, FP64)
        av_h = _sp_exp(-half_dt / tau_v, FP64)
        ar_h = _sp_exp(-half_dt / tau_r, FP64)
        au = au_h * au_h
        av = av_h * av_h
        ar = ar_h * ar_h

        uf = tl.load(InitUf_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        ue = tl.load(InitUe_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        vf = tl.zeros([BLOCK_M], dtype=ACC)
        ve = tl.zeros([BLOCK_M], dtype=ACC)
        rc = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for t in range(0, L):
            offs = base_b + t * stride_l + m_offs
            iaf = tl.load(Iaf_ptr + offs, mask=mask, other=0.0).to(ACC)
            iae = tl.load(Iae_ptr + offs, mask=mask, other=0.0).to(ACC)
            icf = tl.load(Icf_ptr + offs, mask=mask, other=0.0).to(ACC)
            ice = tl.load(Ice_ptr + offs, mask=mask, other=0.0).to(ACC)
            idesc = tl.load(Idesc_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Dorsal Horn Melzack-Wall PAD Gate Control
            pad_e = iaf * iaf + iae * iae + bdesc_v * idesc * idesc
            g_pad = 1.0 / (1.0 + kappa * pad_e)
            in_f = iaf + g_pad * icf + i_tonic
            in_e = iae + g_pad * ice + i_tonic

            # Stage 1: Half-step exponential predictor (t -> t + dt/2)
            yf0 = _sp_phi(uf, pbeta_v, FP64)
            ye0 = _sp_phi(ue, pbeta_v, FP64)
            f_uf0 = -b_ad * vf - w_ia * ye0 - w_rc * rc + in_f
            f_ue0 = -b_ad * ve - w_ia * yf0 - w_rc * rc + in_e
            f_rc0 = 0.5 * (yf0 + ye0)

            uf_m = au_h * uf + (1.0 - au_h) * f_uf0
            ue_m = au_h * ue + (1.0 - au_h) * f_ue0
            vf_m = av_h * vf + (1.0 - av_h) * yf0
            ve_m = av_h * ve + (1.0 - av_h) * ye0
            rc_m = ar_h * rc + (1.0 - ar_h) * f_rc0

            # Stage 2: Full-step exponential midpoint update (2nd-order O(dt^2))
            yfm = _sp_phi(uf_m, pbeta_v, FP64)
            yem = _sp_phi(ue_m, pbeta_v, FP64)
            f_ufm = -b_ad * vf_m - w_ia * yem - w_rc * rc_m + in_f
            f_uem = -b_ad * ve_m - w_ia * yfm - w_rc * rc_m + in_e
            f_rcm = 0.5 * (yfm + yem)

            uf = au * uf + (1.0 - au) * f_ufm
            ue = au * ue + (1.0 - au) * f_uem
            vf = av * vf + (1.0 - av) * yfm
            ve = av * ve + (1.0 - av) * yem
            rc = ar * rc + (1.0 - ar) * f_rcm

            tl.store(Uf_ptr + offs, uf.to(Uf_ptr.dtype.element_ty), mask=mask)
            tl.store(Ue_ptr + offs, ue.to(Ue_ptr.dtype.element_ty), mask=mask)
            tl.store(Vf_ptr + offs, vf.to(Vf_ptr.dtype.element_ty), mask=mask)
            tl.store(Ve_ptr + offs, ve.to(Ve_ptr.dtype.element_ty), mask=mask)
            tl.store(Rc_ptr + offs, rc.to(Rc_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _spinal_cpg_renshaw_ode_bwd_kernel(
        GUf_ptr, GUe_ptr, GVf_ptr, GVe_ptr, GRc_ptr,
        Uf_ptr, Ue_ptr, Vf_ptr, Ve_ptr, Rc_ptr,
        Iaf_ptr, Iae_ptr, Icf_ptr, Ice_ptr, Idesc_ptr,
        TauURaw_ptr, TauVRaw_ptr, TauRRaw_ptr,
        BAdaptRaw_ptr, WIaRaw_ptr, WRcRaw_ptr, KappaRaw_ptr,
        ITonic_ptr, InitUf_ptr, InitUe_ptr,
        GIaf_ptr, GIae_ptr, GIcf_ptr, GIce_ptr, GIdesc_ptr,
        PartGTauU_ptr, PartGTauV_ptr, PartGTauR_ptr,
        PartGBAd_ptr, PartGWIa_ptr, PartGWRc_ptr, PartGKappa_ptr,
        PartGITonic_ptr, PartGInitUf_ptr, PartGInitUe_ptr,
        L, M,
        stride_b, stride_l,
        DT_STEP: tl.constexpr,
        BETA_DESC: tl.constexpr,
        PHI_BETA: tl.constexpr,
        DISABLE_CPG: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Zero-atomic exact discrete adjoint for the 5-State ETD2-RK Spinal CPG + Renshaw ODE.
        Recomputes midpoint states in SRAM registers; outputs deterministic [B, M] parameter partials.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        dt_v = tl.full((), DT_STEP, dtype=ACC)
        half_dt = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        bdesc_v = tl.full((), BETA_DESC, dtype=ACC)
        pbeta_v = tl.full((), PHI_BETA, dtype=ACC)

        tu_r = tl.load(TauURaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        tv_r = tl.load(TauVRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        tr_r = tl.load(TauRRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        bad_r = tl.load(BAdaptRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        wia_r = tl.load(WIaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        wrc_r = tl.load(WRcRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        kap_r = tl.load(KappaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        i_tonic = tl.load(ITonic_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        init_uf = tl.load(InitUf_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        init_ue = tl.load(InitUe_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        tau_u = _sp_softplus(tu_r, FP64) + tl.full((), 0.05, dtype=ACC)
        tau_v = _sp_softplus(tv_r, FP64) + tl.full((), 0.20, dtype=ACC)
        tau_r = _sp_softplus(tr_r, FP64) + tl.full((), 0.05, dtype=ACC)
        if DISABLE_CPG:
            b_ad = tl.zeros([BLOCK_M], dtype=ACC)
            w_ia = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            b_ad = _sp_softplus(bad_r, FP64)
            w_ia = _sp_softplus(wia_r, FP64)
        w_rc = _sp_softplus(wrc_r, FP64)
        kappa = _sp_softplus(kap_r, FP64)

        au_h = _sp_exp(-half_dt / tau_u, FP64)
        av_h = _sp_exp(-half_dt / tau_v, FP64)
        ar_h = _sp_exp(-half_dt / tau_r, FP64)
        au = au_h * au_h
        av = av_h * av_h
        ar = ar_h * ar_h

        adj_uf = tl.zeros([BLOCK_M], dtype=ACC)
        adj_ue = tl.zeros([BLOCK_M], dtype=ACC)
        adj_vf = tl.zeros([BLOCK_M], dtype=ACC)
        adj_ve = tl.zeros([BLOCK_M], dtype=ACC)
        adj_rc = tl.zeros([BLOCK_M], dtype=ACC)

        acc_auh = tl.zeros([BLOCK_M], dtype=ACC)
        acc_avh = tl.zeros([BLOCK_M], dtype=ACC)
        acc_arh = tl.zeros([BLOCK_M], dtype=ACC)
        acc_bad = tl.zeros([BLOCK_M], dtype=ACC)
        acc_wia = tl.zeros([BLOCK_M], dtype=ACC)
        acc_wrc = tl.zeros([BLOCK_M], dtype=ACC)
        acc_kap = tl.zeros([BLOCK_M], dtype=ACC)
        acc_ton = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for rev in range(0, L):
            t = L - 1 - rev
            offs = base_b + t * stride_l + m_offs

            g_uf = adj_uf + tl.load(GUf_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_ue = adj_ue + tl.load(GUe_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_vf = adj_vf + tl.load(GVf_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_ve = adj_ve + tl.load(GVe_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_rc = adj_rc + tl.load(GRc_ptr + offs, mask=mask, other=0.0).to(ACC)

            if t > 0:
                poffs = base_b + (t - 1) * stride_l + m_offs
                uf0 = tl.load(Uf_ptr + poffs, mask=mask, other=0.0).to(ACC)
                ue0 = tl.load(Ue_ptr + poffs, mask=mask, other=0.0).to(ACC)
                vf0 = tl.load(Vf_ptr + poffs, mask=mask, other=0.0).to(ACC)
                ve0 = tl.load(Ve_ptr + poffs, mask=mask, other=0.0).to(ACC)
                rc0 = tl.load(Rc_ptr + poffs, mask=mask, other=0.0).to(ACC)
            else:
                uf0 = init_uf
                ue0 = init_ue
                vf0 = tl.zeros([BLOCK_M], dtype=ACC)
                ve0 = tl.zeros([BLOCK_M], dtype=ACC)
                rc0 = tl.zeros([BLOCK_M], dtype=ACC)

            iaf = tl.load(Iaf_ptr + offs, mask=mask, other=0.0).to(ACC)
            iae = tl.load(Iae_ptr + offs, mask=mask, other=0.0).to(ACC)
            icf = tl.load(Icf_ptr + offs, mask=mask, other=0.0).to(ACC)
            ice = tl.load(Ice_ptr + offs, mask=mask, other=0.0).to(ACC)
            idesc = tl.load(Idesc_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Recompute forward step in registers
            pad_e = iaf * iaf + iae * iae + bdesc_v * idesc * idesc
            g_pad = 1.0 / (1.0 + kappa * pad_e)
            in_f = iaf + g_pad * icf + i_tonic
            in_e = iae + g_pad * ice + i_tonic

            yf0 = _sp_phi(uf0, pbeta_v, FP64)
            ye0 = _sp_phi(ue0, pbeta_v, FP64)
            dyf0 = _sp_sigmoid(pbeta_v * uf0, FP64)
            dye0 = _sp_sigmoid(pbeta_v * ue0, FP64)
            f_uf0 = -b_ad * vf0 - w_ia * ye0 - w_rc * rc0 + in_f
            f_ue0 = -b_ad * ve0 - w_ia * yf0 - w_rc * rc0 + in_e
            f_rc0 = 0.5 * (yf0 + ye0)

            uf_m = au_h * uf0 + (1.0 - au_h) * f_uf0
            ue_m = au_h * ue0 + (1.0 - au_h) * f_ue0
            vf_m = av_h * vf0 + (1.0 - av_h) * yf0
            ve_m = av_h * ve0 + (1.0 - av_h) * ye0
            rc_m = ar_h * rc0 + (1.0 - ar_h) * f_rc0

            yfm = _sp_phi(uf_m, pbeta_v, FP64)
            yem = _sp_phi(ue_m, pbeta_v, FP64)
            dyfm = _sp_sigmoid(pbeta_v * uf_m, FP64)
            dyem = _sp_sigmoid(pbeta_v * ue_m, FP64)
            f_ufm = -b_ad * vf_m - w_ia * yem - w_rc * rc_m + in_f
            f_uem = -b_ad * ve_m - w_ia * yfm - w_rc * rc_m + in_e
            f_rcm = 0.5 * (yfm + yem)

            # Backprop Stage 2: full step
            d_au = g_uf * (uf0 - f_ufm) + g_ue * (ue0 - f_uem)
            d_av = g_vf * (vf0 - yfm) + g_ve * (ve0 - yem)
            d_ar = g_rc * (rc0 - f_rcm)
            acc_auh = acc_auh + 2.0 * au_h * d_au
            acc_avh = acc_avh + 2.0 * av_h * d_av
            acc_arh = acc_arh + 2.0 * ar_h * d_ar

            g_fufm = g_uf * (1.0 - au)
            g_fuem = g_ue * (1.0 - au)
            g_yfm = g_vf * (1.0 - av) + 0.5 * g_rc * (1.0 - ar) - w_ia * g_fuem
            g_yem = g_ve * (1.0 - av) + 0.5 * g_rc * (1.0 - ar) - w_ia * g_fufm

            acc_bad = acc_bad - g_fufm * vf_m - g_fuem * ve_m
            acc_wia = acc_wia - g_fufm * yem - g_fuem * yfm
            acc_wrc = acc_wrc - (g_fufm + g_fuem) * rc_m

            g_ufm = g_yfm * dyfm
            g_uem = g_yem * dyem
            g_vfm = -b_ad * g_fufm
            g_vem = -b_ad * g_fuem
            g_rcm = -w_rc * (g_fufm + g_fuem)

            # Backprop Stage 1: half-step predictor
            acc_auh = acc_auh + g_ufm * (uf0 - f_uf0) + g_uem * (ue0 - f_ue0)
            acc_avh = acc_avh + g_vfm * (vf0 - yf0) + g_vem * (ve0 - ye0)
            acc_arh = acc_arh + g_rcm * (rc0 - f_rc0)

            g_fuf0 = g_ufm * (1.0 - au_h)
            g_fue0 = g_uem * (1.0 - au_h)
            g_yf0 = g_vfm * (1.0 - av_h) + 0.5 * g_rcm * (1.0 - ar_h) - w_ia * g_fue0
            g_ye0 = g_vem * (1.0 - av_h) + 0.5 * g_rcm * (1.0 - ar_h) - w_ia * g_fuf0

            acc_bad = acc_bad - g_fuf0 * vf0 - g_fue0 * ve0
            acc_wia = acc_wia - g_fuf0 * ye0 - g_fue0 * yf0
            acc_wrc = acc_wrc - (g_fuf0 + g_fue0) * rc0

            # Total gradient into (uf0, ue0, vf0, ve0, rc0) for t - 1
            adj_uf = g_uf * au + g_ufm * au_h + g_yf0 * dyf0
            adj_ue = g_ue * au + g_uem * au_h + g_ye0 * dye0
            adj_vf = g_vf * av + g_vfm * av_h - b_ad * g_fuf0
            adj_ve = g_ve * av + g_vem * av_h - b_ad * g_fue0
            adj_rc = g_rc * ar + g_rcm * ar_h - w_rc * (g_fuf0 + g_fue0)

            # Backprop Dorsal Horn Melzack-Wall PAD Gate
            g_inf = g_fufm + g_fuf0
            g_ine = g_fuem + g_fue0
            acc_ton = acc_ton + g_inf + g_ine

            g_gpad = g_inf * icf + g_ine * ice
            g_pad_e = g_gpad * (-g_pad * g_pad * kappa)
            acc_kap = acc_kap + g_gpad * (-g_pad * g_pad * pad_e)

            g_iaf = g_inf + g_pad_e * (2.0 * iaf)
            g_iae = g_ine + g_pad_e * (2.0 * iae)
            g_icf = g_inf * g_pad
            g_ice = g_ine * g_pad
            g_idesc = g_pad_e * (2.0 * bdesc_v * idesc)

            tl.store(GIaf_ptr + offs, g_iaf.to(GIaf_ptr.dtype.element_ty), mask=mask)
            tl.store(GIae_ptr + offs, g_iae.to(GIae_ptr.dtype.element_ty), mask=mask)
            tl.store(GIcf_ptr + offs, g_icf.to(GIcf_ptr.dtype.element_ty), mask=mask)
            tl.store(GIce_ptr + offs, g_ice.to(GIce_ptr.dtype.element_ty), mask=mask)
            tl.store(GIdesc_ptr + offs, g_idesc.to(GIdesc_ptr.dtype.element_ty), mask=mask)

        # Chain accumulated parameter gradients through softplus & exp(-half_dt/tau)
        p_offs = b * M + m_offs
        d_tu_r = acc_auh * au_h * (half_dt / (tau_u * tau_u)) * _sp_sigmoid(tu_r, FP64)
        d_tv_r = acc_avh * av_h * (half_dt / (tau_v * tau_v)) * _sp_sigmoid(tv_r, FP64)
        d_tr_r = acc_arh * ar_h * (half_dt / (tau_r * tau_r)) * _sp_sigmoid(tr_r, FP64)
        if DISABLE_CPG:
            d_bad_r = tl.zeros([BLOCK_M], dtype=ACC)
            d_wia_r = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            d_bad_r = acc_bad * _sp_sigmoid(bad_r, FP64)
            d_wia_r = acc_wia * _sp_sigmoid(wia_r, FP64)
        d_wrc_r = acc_wrc * _sp_sigmoid(wrc_r, FP64)
        d_kap_r = acc_kap * _sp_sigmoid(kap_r, FP64)

        tl.store(PartGTauU_ptr + p_offs, d_tu_r, mask=mask)
        tl.store(PartGTauV_ptr + p_offs, d_tv_r, mask=mask)
        tl.store(PartGTauR_ptr + p_offs, d_tr_r, mask=mask)
        tl.store(PartGBAd_ptr + p_offs, d_bad_r, mask=mask)
        tl.store(PartGWIa_ptr + p_offs, d_wia_r, mask=mask)
        tl.store(PartGWRc_ptr + p_offs, d_wrc_r, mask=mask)
        tl.store(PartGKappa_ptr + p_offs, d_kap_r, mask=mask)
        tl.store(PartGITonic_ptr + p_offs, acc_ton, mask=mask)
        tl.store(PartGInitUf_ptr + p_offs, adj_uf, mask=mask)
        tl.store(PartGInitUe_ptr + p_offs, adj_ue, mask=mask)


else:
    def fused_spinal_dorsal_reflex_renshaw_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_spinal_dorsal_reflex_renshaw_fwd_kernel.")

    def fused_spinal_dorsal_reflex_renshaw_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_spinal_dorsal_reflex_renshaw_bwd_kernel.")

    def _spinal_cpg_renshaw_ode_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _spinal_cpg_renshaw_ode_fwd_kernel.")

    def _spinal_cpg_renshaw_ode_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _spinal_cpg_renshaw_ode_bwd_kernel.")


# ==============================================================================
# 3. Analytical Forward/Backward Kernels & Propriospinal Tract Engine (NumPy)
# ==============================================================================

class SpinalCordAnalyticalKernels:
    """
    Exact forward and analytical backward kernels for the Spinal Cord Neural
    Pathway Operator, plus Intersegmental Propriospinal & Ascending-Descending
    Tract Propagation.
    """

    @staticmethod
    def fused_spinal_dorsal_reflex_renshaw_forward(
        x_abeta: np.ndarray,
        x_cfiber: np.ndarray,
        x_desc: np.ndarray,
        kappa_pad: np.ndarray,
        gamma_ia: np.ndarray,
        lambda_rc: np.ndarray,
        alpha_cpg: np.ndarray,
        omega_cpg: np.ndarray,
        beta_desc: float = 0.50,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass for the Fused Spinal Dorsal-Gate + Ia Reciprocal Reflex +
        Renshaw Recurrent Inhibition + Half-Center CPG Operator.

        Args:
            x_abeta: Fast myelinated A-beta sensory afferents [B, L, D]
            x_cfiber: Slow unmyelinated C-fiber sensory afferents [B, L, D]
            x_desc: Descending corticospinal modulation [B, L, D]
            kappa_pad: Dorsal horn PAD presynaptic gate strength [D]
            gamma_ia: Sherrington Ia reciprocal inhibition weight [D // 2]
            lambda_rc: Ventral horn Renshaw cell recurrent inhibition weight [D]
            alpha_cpg: CPG half-center oscillator amplitude [D]
            omega_cpg: CPG segmental oscillation frequency [D // 2]
        Returns:
            out: Ventral root motor pathway output [B, L, D]
            cache: Intermediate spinal pathway states for exact analytical backward
        """
        B, L, D = x_abeta.shape
        if D % 2 != 0:
            raise ValueError("d_model D must be even to form Flexor-Extensor pairs.")
        D_half = D // 2

        kap_b = kappa_pad[None, None, :]     # [1, 1, D]
        gam_b = gamma_ia[None, None, :]      # [1, 1, D_half]
        lam_b = lambda_rc[None, None, :]     # [1, 1, D]
        alp_b = alpha_cpg[None, None, :]     # [1, 1, D]

        # 1. Dorsal Horn Gate Control & Presynaptic PAD Inhibition
        pad_energy = np.square(x_abeta) + beta_desc * np.square(x_desc)
        g_pad = np.exp(-kap_b * pad_energy)  # [B, L, D]
        tanh_xc = np.tanh(x_cfiber)
        s_dorsal = x_abeta + g_pad * tanh_xc  # [B, L, D]

        # Split into paired Flexor (Agonist) and Extensor (Antagonist) pools
        s_f = s_dorsal[:, :, :D_half]
        s_e = s_dorsal[:, :, D_half:]

        # 2. Sherrington Ia Reciprocal Inhibition between Flexor and Extensor pools
        denom_sf = 1.0 + np.square(s_f)
        denom_se = 1.0 + np.square(s_e)
        inh_from_e = s_e / denom_se
        inh_from_f = s_f / denom_sf

        r_f = s_f - gam_b * inh_from_e
        r_e = s_e - gam_b * inh_from_f
        r_reflex = np.concatenate([r_f, r_e], axis=-1)  # [B, L, D]

        # 3. Ventral Horn Renshaw Cell Recurrent Stabilizing Inhibition
        r_sq = np.square(r_reflex)
        denom_rc = 1.0 + lam_b * r_sq
        m_renshaw = r_reflex / denom_rc  # [B, L, D]

        # 4. Spinal Central Pattern Generator (CPG) Half-Center Quadrature Oscillation
        t_seg = np.arange(L, dtype=np.float64)[None, :, None]  # [1, L, 1]
        phase = t_seg * omega_cpg[None, None, :]               # [1, L, D_half]
        cpg_wave = np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)  # [1, L, D]

        out = m_renshaw + alp_b * cpg_wave

        cache = {
            "x_abeta": x_abeta,
            "x_cfiber": x_cfiber,
            "x_desc": x_desc,
            "kappa_pad": kappa_pad,
            "gamma_ia": gamma_ia,
            "lambda_rc": lambda_rc,
            "alpha_cpg": alpha_cpg,
            "omega_cpg": omega_cpg,
            "pad_energy": pad_energy,
            "g_pad": g_pad,
            "tanh_xc": tanh_xc,
            "s_f": s_f,
            "s_e": s_e,
            "denom_sf": denom_sf,
            "denom_se": denom_se,
            "inh_from_e": inh_from_e,
            "inh_from_f": inh_from_f,
            "r_reflex": r_reflex,
            "r_sq": r_sq,
            "denom_rc": denom_rc,
            "cpg_wave": cpg_wave,
            "phase": phase,
            "beta_desc": np.array(beta_desc),
        }
        return out, cache

    @staticmethod
    def fused_spinal_dorsal_reflex_renshaw_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass computing gradients w.r.t. all 8 inputs &
        spinal cord neurobiological parameters:
        (d_xabeta, d_xcfiber, d_xdesc, d_kappa_pad, d_gamma_ia, d_lambda_rc, d_alpha_cpg, d_omega_cpg).
        """
        x_abeta = cache["x_abeta"]
        x_desc = cache["x_desc"]
        kappa_pad = cache["kappa_pad"][None, None, :]
        gamma_ia = cache["gamma_ia"][None, None, :]
        lambda_rc = cache["lambda_rc"][None, None, :]
        alpha_cpg = cache["alpha_cpg"][None, None, :]
        pad_energy = cache["pad_energy"]
        g_pad = cache["g_pad"]
        tanh_xc = cache["tanh_xc"]
        s_f = cache["s_f"]
        s_e = cache["s_e"]
        denom_sf = cache["denom_sf"]
        denom_se = cache["denom_se"]
        inh_from_e = cache["inh_from_e"]
        inh_from_f = cache["inh_from_f"]
        r_reflex = cache["r_reflex"]
        r_sq = cache["r_sq"]
        denom_rc = cache["denom_rc"]
        cpg_wave = cache["cpg_wave"]
        phase = cache["phase"]
        beta_desc = float(cache["beta_desc"])

        _, L, D = x_abeta.shape
        D_half = D // 2

        # 1. CPG Half-Center Oscillator parameter gradients
        d_alpha_cpg = np.sum(grad_out * cpg_wave, axis=(0, 1))  # [D]
        grad_cpg = grad_out * alpha_cpg
        t_seg = np.arange(L, dtype=np.float64)[None, :, None]
        d_phase = (
            grad_cpg[:, :, :D_half] * np.cos(phase)
            - grad_cpg[:, :, D_half:] * np.sin(phase)
        )
        d_omega_cpg = np.sum(d_phase * t_seg, axis=(0, 1))      # [D_half]

        # 2. Ventral Horn Renshaw Cell Recurrent Inhibition gradients
        # m_renshaw = r / (1 + lambda_rc * r^2)
        d_lambda_rc = np.sum(
            grad_out * (-r_reflex * r_sq / np.square(denom_rc)), axis=(0, 1)
        )  # [D]
        d_r = grad_out * (1.0 - lambda_rc * r_sq) / np.square(denom_rc)  # [B, L, D]

        # 3. Sherrington Ia Reciprocal Inhibition gradients
        d_rf = d_r[:, :, :D_half]
        d_re = d_r[:, :, D_half:]
        d_gamma_ia = np.sum(
            -d_rf * inh_from_e - d_re * inh_from_f, axis=(0, 1)
        )  # [D_half]

        dinh_dsf = (1.0 - np.square(s_f)) / np.square(denom_sf)
        dinh_dse = (1.0 - np.square(s_e)) / np.square(denom_se)
        d_sf = d_rf - d_re * gamma_ia * dinh_dsf
        d_se = d_re - d_rf * gamma_ia * dinh_dse
        d_sdorsal = np.concatenate([d_sf, d_se], axis=-1)  # [B, L, D]

        # 4. Dorsal Horn Gate Control & PAD Presynaptic Inhibition gradients
        d_gpad = d_sdorsal * tanh_xc
        d_kappa_pad = np.sum(d_gpad * (-pad_energy * g_pad), axis=(0, 1))  # [D]
        d_pad_energy = d_gpad * (-kappa_pad * g_pad)

        d_xabeta = d_sdorsal + d_pad_energy * (2.0 * x_abeta)
        d_xcfiber = d_sdorsal * g_pad * (1.0 - np.square(tanh_xc))
        d_xdesc = d_pad_energy * (2.0 * beta_desc * x_desc)

        return {
            "d_xabeta": d_xabeta,
            "d_xcfiber": d_xcfiber,
            "d_xdesc": d_xdesc,
            "d_kappa_pad": d_kappa_pad,
            "d_gamma_ia": d_gamma_ia,
            "d_lambda_rc": d_lambda_rc,
            "d_alpha_cpg": d_alpha_cpg,
            "d_omega_cpg": d_omega_cpg,
        }

    @staticmethod
    def propriospinal_intersegmental_tract_forward(
        q_seg: np.ndarray,
        k_seg: np.ndarray,
        v_seg: np.ndarray,
        conduction_decay: np.ndarray,
        phase_velocity: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Propriospinal Intersegmental & Spinothalamic Tract Attention Operator.
        Models rostro-caudal spinal cord coordination across vertebral segments
        (t, tau) via exponential conduction attenuation and traveling-wave CPG
        phase-lag coupling:
            W_tract(t, tau) = exp(-decay_h * (t - tau)) * cos(vel_h * (t - tau))
        """
        B, H, L, D_h = q_seg.shape
        scale = 1.0 / math.sqrt(D_h)

        idx = np.arange(L, dtype=np.float64)
        dt = (idx[:, None] - idx[None, :])[None, :, :]  # [1, L, L]
        causal = dt >= 0
        dt_pos = np.maximum(dt, 0.0)

        dec = np.abs(conduction_decay)[:, None, None]   # [H, 1, 1]
        vel = phase_velocity[:, None, None]             # [H, 1, 1]
        tract_kernel = np.exp(-dec * dt_pos) * np.cos(vel * dt_pos)  # [H, L, L]

        scores = np.matmul(q_seg, np.swapaxes(k_seg, -1, -2)) * scale + tract_kernel[None, ...]
        scores = np.where(causal[None, ...], scores, -np.inf)

        s_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - s_max)
        attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        out = np.matmul(attn, v_seg)
        return out, tract_kernel


# ==============================================================================
# 4. PyTorch Neural Operator Modules (`nn.Module` & `autograd.Function`)
# ==============================================================================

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


    class FusedSpinalDorsalReflexRenshawFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Spinal Dorsal-Gate
        (PAD) + Sherrington Ia Reciprocal Reflex + Ventral Horn Renshaw Cell
        Recurrent Inhibition + Half-Center CPG Operator.
        """

        @staticmethod
        def forward(
            ctx,
            x_abeta: torch.Tensor,
            x_cfiber: torch.Tensor,
            x_desc: torch.Tensor,
            kappa_pad: torch.Tensor,
            gamma_ia: torch.Tensor,
            lambda_rc: torch.Tensor,
            alpha_cpg: torch.Tensor,
            omega_cpg: torch.Tensor,
            beta_desc: float,
        ) -> torch.Tensor:
            B, L, D = x_abeta.shape
            D_half = D // 2
            ctx.beta_desc = beta_desc
            if HAS_TRITON and x_abeta.is_cuda:
                num_rows = B * L
                block_dh = min(triton.next_power_of_2(D_half), 1024)
                grid = (num_rows,)
                is_fp64 = x_abeta.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                xa_c = x_abeta.contiguous()
                xc_c = x_cfiber.contiguous()
                xd_c = x_desc.contiguous()
                kap_c = kappa_pad.contiguous()
                gam_c = gamma_ia.contiguous()
                lam_c = lambda_rc.contiguous()
                alp_c = alpha_cpg.contiguous()
                omg_c = omega_cpg.contiguous()
                out = torch.empty_like(xa_c, memory_format=torch.contiguous_format)
                fused_spinal_dorsal_reflex_renshaw_fwd_kernel[grid](
                    xa_c, xc_c, xd_c, kap_c, gam_c, lam_c, alp_c, omg_c, out,
                    L, D_MODEL=D, D_HALF=D_half, beta_desc=beta_desc,
                    BLOCK_DH=block_dh, ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(xa_c, xc_c, xd_c, kap_c, gam_c, lam_c, alp_c, omg_c)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            kap_b = kappa_pad.view(1, 1, D)
            gam_b = gamma_ia.view(1, 1, D_half)
            lam_b = lambda_rc.view(1, 1, D)
            alp_b = alpha_cpg.view(1, 1, D)

            pad_energy = x_abeta.pow(2) + beta_desc * x_desc.pow(2)
            g_pad = torch.exp(-kap_b * pad_energy)
            tanh_xc = torch.tanh(x_cfiber)
            s_dorsal = x_abeta + g_pad * tanh_xc

            s_f, s_e = s_dorsal.split(D_half, dim=-1)
            denom_sf = 1.0 + s_f.pow(2)
            denom_se = 1.0 + s_e.pow(2)
            inh_from_e = s_e / denom_se
            inh_from_f = s_f / denom_sf

            r_f = s_f - gam_b * inh_from_e
            r_e = s_e - gam_b * inh_from_f
            r_reflex = torch.cat([r_f, r_e], dim=-1)

            r_sq = r_reflex.pow(2)
            denom_rc = 1.0 + lam_b * r_sq
            m_renshaw = r_reflex / denom_rc

            acc_dtype = torch.float64 if x_abeta.dtype == torch.float64 else torch.float32
            t_seg = torch.arange(L, device=x_abeta.device, dtype=acc_dtype).view(1, L, 1)
            phase = t_seg * omega_cpg.to(acc_dtype).view(1, 1, D_half)
            cpg_wave = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1).to(x_abeta.dtype)

            out = m_renshaw + alp_b * cpg_wave

            ctx.save_for_backward(
                x_abeta, x_desc, kappa_pad, gamma_ia, lambda_rc, alpha_cpg,
                pad_energy, g_pad, tanh_xc, s_f, s_e, denom_sf, denom_se,
                inh_from_e, inh_from_f, r_reflex, r_sq, denom_rc, cpg_wave, phase
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_abeta, x_cfiber, x_desc, kappa_pad, gamma_ia, lambda_rc, alpha_cpg, omega_cpg = ctx.saved_tensors
                B, L, D = x_abeta.shape
                D_half = D // 2
                num_rows = B * L
                block_dh = min(triton.next_power_of_2(D_half), 1024)
                grid = (num_rows,)
                is_fp64 = x_abeta.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_xabeta = torch.empty_like(x_abeta, memory_format=torch.contiguous_format)
                d_xcfiber = torch.empty_like(x_cfiber, memory_format=torch.contiguous_format)
                d_xdesc = torch.empty_like(x_desc, memory_format=torch.contiguous_format)
                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                d_kappa_pad = kappa_pad.new_empty((num_rows, *kappa_pad.shape), dtype=acc_dtype)
                d_gamma_ia = gamma_ia.new_empty((num_rows, *gamma_ia.shape), dtype=acc_dtype)
                d_lambda_rc = lambda_rc.new_empty((num_rows, *lambda_rc.shape), dtype=acc_dtype)
                d_alpha_cpg = alpha_cpg.new_empty((num_rows, *alpha_cpg.shape), dtype=acc_dtype)
                d_omega_cpg = omega_cpg.new_empty((num_rows, *omega_cpg.shape), dtype=acc_dtype)

                fused_spinal_dorsal_reflex_renshaw_bwd_kernel[grid](
                    grad_out.contiguous(), x_abeta, x_cfiber, x_desc,
                    kappa_pad, gamma_ia, lambda_rc, alpha_cpg, omega_cpg,
                    d_xabeta, d_xcfiber, d_xdesc,
                    d_kappa_pad, d_gamma_ia, d_lambda_rc, d_alpha_cpg, d_omega_cpg,
                    L, D_MODEL=D, D_HALF=D_half, beta_desc=ctx.beta_desc,
                    BLOCK_DH=block_dh, ACC=tl_acc, FP64=is_fp64,
                )
                d_kappa_pad = d_kappa_pad.sum(dim=0)
                d_gamma_ia = d_gamma_ia.sum(dim=0)
                d_lambda_rc = d_lambda_rc.sum(dim=0)
                d_alpha_cpg = d_alpha_cpg.sum(dim=0)
                d_omega_cpg = d_omega_cpg.sum(dim=0)
                return (
                    d_xabeta, d_xcfiber, d_xdesc,
                    d_kappa_pad.to(kappa_pad.dtype),
                    d_gamma_ia.to(gamma_ia.dtype),
                    d_lambda_rc.to(lambda_rc.dtype),
                    d_alpha_cpg.to(alpha_cpg.dtype),
                    d_omega_cpg.to(omega_cpg.dtype),
                    None,
                )

            (
                x_abeta, x_desc, kappa_pad, gamma_ia, lambda_rc, alpha_cpg,
                pad_energy, g_pad, tanh_xc, s_f, s_e, denom_sf, denom_se,
                inh_from_e, inh_from_f, r_reflex, r_sq, denom_rc, cpg_wave, phase
            ) = ctx.saved_tensors
            beta_desc = ctx.beta_desc
            _, L, D = x_abeta.shape
            D_half = D // 2

            kap_b = kappa_pad.view(1, 1, D)
            gam_b = gamma_ia.view(1, 1, D_half)
            lam_b = lambda_rc.view(1, 1, D)
            alp_b = alpha_cpg.view(1, 1, D)

            d_alpha_cpg = (grad_out * cpg_wave).sum(dim=(0, 1))
            acc_dtype = torch.float64 if x_abeta.dtype == torch.float64 else torch.float32
            grad_cpg = (grad_out * alp_b).to(acc_dtype)
            t_seg = torch.arange(L, device=x_abeta.device, dtype=acc_dtype).view(1, L, 1)
            d_phase = (
                grad_cpg[:, :, :D_half] * torch.cos(phase)
                - grad_cpg[:, :, D_half:] * torch.sin(phase)
            )
            d_omega_cpg = (d_phase * t_seg).sum(dim=(0, 1)).to(x_abeta.dtype)

            d_lambda_rc = (grad_out * (-r_reflex * r_sq / denom_rc.pow(2))).sum(dim=(0, 1))
            d_r = grad_out * (1.0 - lam_b * r_sq) / denom_rc.pow(2)

            d_rf, d_re = d_r.split(D_half, dim=-1)
            d_gamma_ia = (-d_rf * inh_from_e - d_re * inh_from_f).sum(dim=(0, 1))

            dinh_dsf = (1.0 - s_f.pow(2)) / denom_sf.pow(2)
            dinh_dse = (1.0 - s_e.pow(2)) / denom_se.pow(2)
            d_sf = d_rf - d_re * gam_b * dinh_dsf
            d_se = d_re - d_rf * gam_b * dinh_dse
            d_sdorsal = torch.cat([d_sf, d_se], dim=-1)

            d_gpad = d_sdorsal * tanh_xc
            d_kappa_pad = (d_gpad * (-pad_energy * g_pad)).sum(dim=(0, 1))
            d_pad_energy = d_gpad * (-kap_b * g_pad)

            d_xabeta = d_sdorsal + d_pad_energy * (2.0 * x_abeta)
            d_xcfiber = d_sdorsal * g_pad * (1.0 - tanh_xc.pow(2))
            d_xdesc = d_pad_energy * (2.0 * beta_desc * x_desc)

            return (
                d_xabeta, d_xcfiber, d_xdesc,
                d_kappa_pad, d_gamma_ia, d_lambda_rc, d_alpha_cpg, d_omega_cpg,
                None
            )


    class SpinalCordPathwayOp(nn.Module):
        """
        Complete Human Lower CNS (Spinal Cord) Neural Pathway Operator (`nn.Module`).
        Maps sequence hidden representations [B, L, D] -> [B, L, D] by combining:
        - Dorsal Root A-beta / C-fiber Split & Dorsal Horn PAD Gate Control
        - Monosynaptic Stretch Reflex Bypass & Sherrington Ia Reciprocal Inhibition
        - Ventral Horn Renshaw Cell Recurrent Inhibition & Half-Center CPG
        - Intersegmental Propriospinal & Ascending Spinothalamic Tract Coordination
        """

        def __init__(self, config: SpinalCordPathwayConfig):
            super().__init__()
            if config.d_model % 2 != 0 or config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            self.d_model = config.d_model
            self.d_half = config.d_model // 2
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads

            # 1. Dorsal Root Entry Zone + Corticospinal Tract projection:
            #    Splits input into [Fast A-beta Afferent, Slow C-fiber Afferent, Descending Tract]
            self.pathway_split_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=True)

            # 2. Spinal Microcircuit Biophysical Parameters
            self.kappa_pad = nn.Parameter(
                torch.full((config.d_model,), config.kappa_pad_init)
            )
            self.gamma_ia = nn.Parameter(
                torch.full((self.d_half,), config.gamma_ia_init)
            )
            self.lambda_rc = nn.Parameter(
                torch.full((config.d_model,), config.lambda_rc_init)
            )
            self.alpha_cpg = nn.Parameter(
                torch.full((config.d_model,), config.alpha_cpg_init)
            )
            cpg_freqs = torch.exp(
                -math.log(1000.0) * torch.arange(0, self.d_half, dtype=torch.float32) / self.d_half
            )
            self.omega_cpg = nn.Parameter(cpg_freqs)

            # 3. Intersegmental Propriospinal & Spinothalamic Tract projections
            self.tract_qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.conduction_decay = nn.Parameter(
                torch.linspace(0.05, config.propriospinal_decay, config.n_heads)
            )
            self.phase_velocity = nn.Parameter(
                torch.linspace(0.1, 0.8, config.n_heads)
            )

            # 4. Ventral Root Motor Pool Integration & Normalization
            self.ventral_root_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, D = x.shape
            x_abeta, x_cfiber, x_desc = self.pathway_split_proj(x).chunk(3, dim=-1)

            # Path A: Fused Intra-Segmental Spinal Reflex, Gate Control, Renshaw & CPG
            ventral_reflex = FusedSpinalDorsalReflexRenshawFunction.apply(
                x_abeta, x_cfiber, x_desc,
                self.kappa_pad, self.gamma_ia, self.lambda_rc,
                self.alpha_cpg, self.omega_cpg, self.config.beta_desc
            )

            # Path B: Intersegmental Propriospinal Tract Coordination
            qkv = self.tract_qkv(ventral_reflex).view(B, L, 3, self.n_heads, self.d_head)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]

            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            idx_i = torch.arange(L, device=x.device, dtype=torch.long)
            dt = (idx_i.unsqueeze(1) - idx_i.unsqueeze(0)).clamp(min=0).to(acc_dtype).view(1, 1, L, L)
            causal_mask = (idx_i.unsqueeze(1) >= idx_i.unsqueeze(0)).view(1, 1, L, L)

            dec = self.conduction_decay.abs().to(acc_dtype).view(1, self.n_heads, 1, 1)
            vel = self.phase_velocity.to(acc_dtype).view(1, self.n_heads, 1, 1)
            tract_bias = (torch.exp(-dec * dt) * torch.cos(vel * dt)).to(x.dtype)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + tract_bias
            scores = scores.masked_fill(~causal_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            propriospinal_ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)

            out = self.out_norm(
                self.ventral_root_proj(torch.cat([ventral_reflex, propriospinal_ctx], dim=-1))
            )

            with torch.no_grad():
                g_pad = torch.exp(
                    -self.kappa_pad.view(1, 1, D) * (x_abeta.pow(2) + self.config.beta_desc * x_desc.pow(2))
                )
                diagnostics = _LazyDiagDict({
                    "mean_dorsal_pad_gate": g_pad.mean(),
                    "mean_renshaw_suppression": (
                        (1.0 / (1.0 + self.lambda_rc.view(1, 1, D) * ventral_reflex.pow(2))).mean()
                    ),
                })
            return out, diagnostics


    def spinal_cpg_renshaw_ode_eager(
        iaf: torch.Tensor,
        iae: torch.Tensor,
        icf: torch.Tensor,
        ice: torch.Tensor,
        idesc: torch.Tensor,
        tau_u_raw: torch.Tensor,
        tau_v_raw: torch.Tensor,
        tau_r_raw: torch.Tensor,
        b_adapt_raw: torch.Tensor,
        w_ia_raw: torch.Tensor,
        w_rc_raw: torch.Tensor,
        kappa_raw: torch.Tensor,
        i_tonic: torch.Tensor,
        init_uf: torch.Tensor,
        init_ue: torch.Tensor,
        dt_step: float,
        beta_desc: float,
        phi_beta: float,
        disable_cpg: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact differentiable PyTorch reference for 2nd-order ETD2-RK 5-State Spinal CPG+Renshaw ODE."""
        if not math.isfinite(phi_beta) or phi_beta <= 0.0:
            raise ValueError(f"phi_beta must be finite and positive, got {phi_beta!r}.")
        orig_dtype = iaf.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        iaf_a, iae_a = iaf.to(acc_dtype), iae.to(acc_dtype)
        icf_a, ice_a = icf.to(acc_dtype), ice.to(acc_dtype)
        idesc_a = idesc.to(acc_dtype)

        tau_u = F.softplus(tau_u_raw.to(acc_dtype)) + 0.05
        tau_v = F.softplus(tau_v_raw.to(acc_dtype)) + 0.20
        tau_r = F.softplus(tau_r_raw.to(acc_dtype)) + 0.05
        if disable_cpg:
            b_ad = torch.zeros_like(tau_u)
            w_ia = torch.zeros_like(tau_u)
        else:
            b_ad = F.softplus(b_adapt_raw.to(acc_dtype))
            w_ia = F.softplus(w_ia_raw.to(acc_dtype))
        w_rc = F.softplus(w_rc_raw.to(acc_dtype))
        kappa = F.softplus(kappa_raw.to(acc_dtype))
        ton = i_tonic.to(acc_dtype)

        half_dt = 0.5 * dt_step
        au_h = torch.exp(-half_dt / tau_u)
        av_h = torch.exp(-half_dt / tau_v)
        ar_h = torch.exp(-half_dt / tau_r)
        au, av, ar = au_h * au_h, av_h * av_h, ar_h * ar_h

        B, L, M = iaf_a.shape
        uf = init_uf.to(acc_dtype).unsqueeze(0).expand(B, M).clone()
        ue = init_ue.to(acc_dtype).unsqueeze(0).expand(B, M).clone()
        vf = torch.zeros((B, M), device=iaf.device, dtype=acc_dtype)
        ve = torch.zeros((B, M), device=iaf.device, dtype=acc_dtype)
        rc = torch.zeros((B, M), device=iaf.device, dtype=acc_dtype)

        def _phi(u):
            return F.softplus(phi_beta * u) / phi_beta

        uf_l, ue_l, vf_l, ve_l, rc_l = [], [], [], [], []
        for t in range(L):
            af_t, ae_t = iaf_a[:, t, :], iae_a[:, t, :]
            cf_t, ce_t = icf_a[:, t, :], ice_a[:, t, :]
            desc_t = idesc_a[:, t, :]

            pad_e = af_t * af_t + ae_t * ae_t + beta_desc * desc_t * desc_t
            g_pad = 1.0 / (1.0 + kappa * pad_e)
            in_f = af_t + g_pad * cf_t + ton
            in_e = ae_t + g_pad * ce_t + ton

            yf0, ye0 = _phi(uf), _phi(ue)
            f_uf0 = -b_ad * vf - w_ia * ye0 - w_rc * rc + in_f
            f_ue0 = -b_ad * ve - w_ia * yf0 - w_rc * rc + in_e
            f_rc0 = 0.5 * (yf0 + ye0)

            uf_m = au_h * uf + (1.0 - au_h) * f_uf0
            ue_m = au_h * ue + (1.0 - au_h) * f_ue0
            vf_m = av_h * vf + (1.0 - av_h) * yf0
            ve_m = av_h * ve + (1.0 - av_h) * ye0
            rc_m = ar_h * rc + (1.0 - ar_h) * f_rc0

            yfm, yem = _phi(uf_m), _phi(ue_m)
            f_ufm = -b_ad * vf_m - w_ia * yem - w_rc * rc_m + in_f
            f_uem = -b_ad * ve_m - w_ia * yfm - w_rc * rc_m + in_e
            f_rcm = 0.5 * (yfm + yem)

            uf = au * uf + (1.0 - au) * f_ufm
            ue = au * ue + (1.0 - au) * f_uem
            vf = av * vf + (1.0 - av) * yfm
            ve = av * ve + (1.0 - av) * yem
            rc = ar * rc + (1.0 - ar) * f_rcm

            uf_l.append(uf)
            ue_l.append(ue)
            vf_l.append(vf)
            ve_l.append(ve)
            rc_l.append(rc)

        return (
            torch.stack(uf_l, dim=1).to(orig_dtype),
            torch.stack(ue_l, dim=1).to(orig_dtype),
            torch.stack(vf_l, dim=1).to(orig_dtype),
            torch.stack(ve_l, dim=1).to(orig_dtype),
            torch.stack(rc_l, dim=1).to(orig_dtype),
        )


    class FusedSpinalCPGRenshawODEFunction(torch.autograd.Function):
        """Persistent-SRAM Triton ETD2-RK forward & zero-atomic discrete adjoint backward."""

        @staticmethod
        def forward(
            ctx,
            iaf: torch.Tensor,
            iae: torch.Tensor,
            icf: torch.Tensor,
            ice: torch.Tensor,
            idesc: torch.Tensor,
            tau_u_raw: torch.Tensor,
            tau_v_raw: torch.Tensor,
            tau_r_raw: torch.Tensor,
            b_adapt_raw: torch.Tensor,
            w_ia_raw: torch.Tensor,
            w_rc_raw: torch.Tensor,
            kappa_raw: torch.Tensor,
            i_tonic: torch.Tensor,
            init_uf: torch.Tensor,
            init_ue: torch.Tensor,
            dt_step: float,
            beta_desc: float,
            phi_beta: float,
            disable_cpg: bool,
        ):
            if not math.isfinite(phi_beta) or phi_beta <= 0.0:
                raise ValueError(f"phi_beta must be finite and positive, got {phi_beta!r}.")
            iaf = iaf.contiguous()
            iae = iae.contiguous()
            icf = icf.contiguous()
            ice = ice.contiguous()
            idesc = idesc.contiguous()
            tau_u_raw = tau_u_raw.contiguous()
            tau_v_raw = tau_v_raw.contiguous()
            tau_r_raw = tau_r_raw.contiguous()
            b_adapt_raw = b_adapt_raw.contiguous()
            w_ia_raw = w_ia_raw.contiguous()
            w_rc_raw = w_rc_raw.contiguous()
            kappa_raw = kappa_raw.contiguous()
            i_tonic = i_tonic.contiguous()
            init_uf = init_uf.contiguous()
            init_ue = init_ue.contiguous()

            B, L, M = iaf.shape
            is_fp64 = iaf.dtype == torch.float64
            tl_acc = tl.float64 if is_fp64 else tl.float32
            block_m = min(max(16, triton.next_power_of_2(M)), 128)
            grid = (B, triton.cdiv(M, block_m))

            uf = torch.empty_like(iaf)
            ue = torch.empty_like(iaf)
            vf = torch.empty_like(iaf)
            ve = torch.empty_like(iaf)
            rc = torch.empty_like(iaf)

            _spinal_cpg_renshaw_ode_fwd_kernel[grid](
                iaf, iae, icf, ice, idesc,
                tau_u_raw, tau_v_raw, tau_r_raw,
                b_adapt_raw, w_ia_raw, w_rc_raw, kappa_raw,
                i_tonic, init_uf, init_ue,
                uf, ue, vf, ve, rc,
                L, M, iaf.stride(0), iaf.stride(1),
                DT_STEP=float(dt_step),
                BETA_DESC=float(beta_desc),
                PHI_BETA=float(phi_beta),
                DISABLE_CPG=bool(disable_cpg),
                BLOCK_M=block_m,
                ACC=tl_acc,
                FP64=is_fp64,
            )

            ctx.dt_step = float(dt_step)
            ctx.beta_desc = float(beta_desc)
            ctx.phi_beta = float(phi_beta)
            ctx.disable_cpg = bool(disable_cpg)
            ctx.block_m = block_m
            ctx.is_fp64 = is_fp64
            ctx.save_for_backward(
                uf, ue, vf, ve, rc,
                iaf, iae, icf, ice, idesc,
                tau_u_raw, tau_v_raw, tau_r_raw,
                b_adapt_raw, w_ia_raw, w_rc_raw, kappa_raw,
                i_tonic, init_uf, init_ue,
            )
            return uf, ue, vf, ve, rc

        @staticmethod
        def backward(ctx, guf, gue, gvf, gve, grc):
            (
                uf, ue, vf, ve, rc,
                iaf, iae, icf, ice, idesc,
                tau_u_raw, tau_v_raw, tau_r_raw,
                b_adapt_raw, w_ia_raw, w_rc_raw, kappa_raw,
                i_tonic, init_uf, init_ue,
            ) = ctx.saved_tensors
            guf = guf.contiguous()
            gue = gue.contiguous()
            gvf = gvf.contiguous()
            gve = gve.contiguous()
            grc = grc.contiguous()

            B, L, M = iaf.shape
            acc_dtype = torch.float64 if ctx.is_fp64 else torch.float32
            tl_acc = tl.float64 if ctx.is_fp64 else tl.float32

            giaf = torch.empty_like(iaf)
            giae = torch.empty_like(iae)
            gicf = torch.empty_like(icf)
            gice = torch.empty_like(ice)
            gidesc = torch.empty_like(idesc)

            p_tu = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_tv = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_tr = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_bad = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_wia = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_wrc = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_kap = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_ton = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_iuf = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)
            p_iue = torch.empty((B, M), device=iaf.device, dtype=acc_dtype)

            grid = (B, triton.cdiv(M, ctx.block_m))
            _spinal_cpg_renshaw_ode_bwd_kernel[grid](
                guf, gue, gvf, gve, grc,
                uf, ue, vf, ve, rc,
                iaf, iae, icf, ice, idesc,
                tau_u_raw, tau_v_raw, tau_r_raw,
                b_adapt_raw, w_ia_raw, w_rc_raw, kappa_raw,
                i_tonic, init_uf, init_ue,
                giaf, giae, gicf, gice, gidesc,
                p_tu, p_tv, p_tr, p_bad, p_wia, p_wrc, p_kap, p_ton, p_iuf, p_iue,
                L, M, iaf.stride(0), iaf.stride(1),
                DT_STEP=ctx.dt_step,
                BETA_DESC=ctx.beta_desc,
                PHI_BETA=ctx.phi_beta,
                DISABLE_CPG=ctx.disable_cpg,
                BLOCK_M=ctx.block_m,
                ACC=tl_acc,
                FP64=ctx.is_fp64,
            )

            return (
                giaf, giae, gicf, gice, gidesc,
                p_tu.sum(dim=0).to(tau_u_raw.dtype),
                p_tv.sum(dim=0).to(tau_v_raw.dtype),
                p_tr.sum(dim=0).to(tau_r_raw.dtype),
                p_bad.sum(dim=0).to(b_adapt_raw.dtype),
                p_wia.sum(dim=0).to(w_ia_raw.dtype),
                p_wrc.sum(dim=0).to(w_rc_raw.dtype),
                p_kap.sum(dim=0).to(kappa_raw.dtype),
                p_ton.sum(dim=0).to(i_tonic.dtype),
                p_iuf.sum(dim=0).to(init_uf.dtype),
                p_iue.sum(dim=0).to(init_ue.dtype),
                None, None, None, None,
            )


    class SpinalCPGReflexODEBlock(nn.Module):
        """
        Biophysical 5-State Spinal Cord Matsuoka CPG + Sherrington Ia Reciprocal Inhibition +
        Ventral Horn Renshaw Recurrent Inhibition + Melzack-Wall Dorsal PAD ODE Operator.

        Evolves continuous-time coupled Flexor/Extensor motor pools (u_f, u_e, v_f, v_e, r_rc)
        in O(L*D) persistent-SRAM registers with 2nd-order ETD2-RK integration, exhibiting:
          - Autonomous supercritical Hopf bifurcation into anti-phase locomotor limit cycles
            under DC brainstem tonic drive (zero hardcoded sine waves!)
          - Renshaw cell co-contraction gain clamping without killing alternating gait
          - Melzack-Wall dorsal horn presynaptic nociceptive gate control
          - Unconditional Input-to-State Stability (all internal feedback is strictly inhibitory)
        """

        def __init__(self, config: SpinalCPGReflexODEConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.num_pools = int(config.num_pools)
            self.dt_step = float(config.dt_step)
            self.beta_desc = float(config.beta_desc)
            if not math.isfinite(config.phi_beta) or config.phi_beta <= 0.0:
                raise ValueError(f"phi_beta must be finite and positive, got {config.phi_beta!r}.")
            self.phi_beta = float(config.phi_beta)
            self.disable_cpg = bool(config.disable_reciprocal_adaptation)

            self.in_proj = nn.Linear(config.d_model, 5 * self.num_pools, bias=True)

            def _inv_sp(val: float) -> float:
                return math.log(math.expm1(max(val, 1e-4)))

            # Multi-scale membrane & adaptation constants across pools
            tu_init = torch.linspace(config.tau_u_init * 0.7, config.tau_u_init * 1.4, self.num_pools)
            tv_init = torch.linspace(config.tau_v_init * 0.7, config.tau_v_init * 1.4, self.num_pools)
            self.tau_u_raw = nn.Parameter(torch.tensor([_inv_sp(max(v.item() - 0.05, 0.05)) for v in tu_init]))
            self.tau_v_raw = nn.Parameter(torch.tensor([_inv_sp(max(v.item() - 0.20, 0.05)) for v in tv_init]))
            self.tau_r_raw = nn.Parameter(torch.full((self.num_pools,), _inv_sp(max(config.tau_rc_init - 0.05, 0.05))))
            self.b_adapt_raw = nn.Parameter(torch.full((self.num_pools,), _inv_sp(config.b_adapt_init)))
            self.w_ia_raw = nn.Parameter(torch.full((self.num_pools,), _inv_sp(config.w_ia_init)))
            self.w_rc_raw = nn.Parameter(torch.full((self.num_pools,), _inv_sp(config.w_rc_init)))
            self.kappa_raw = nn.Parameter(torch.full((self.num_pools,), _inv_sp(config.kappa_pad_init)))
            self.i_tonic = nn.Parameter(torch.full((self.num_pools,), 0.40))
            self.init_uf = nn.Parameter(torch.full((self.num_pools,), 0.08))
            self.init_ue = nn.Parameter(torch.full((self.num_pools,), -0.08))

            self.out_proj = nn.Linear(3 * self.num_pools, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            # Per-drive orthogonal init preserves unit variance per physical channel at initialization.
            with torch.no_grad():
                for _ch in self.in_proj.weight.chunk(5, dim=0):
                    nn.init.orthogonal_(_ch, gain=1.0)
                nn.init.orthogonal_(self.out_proj.weight, gain=1.0)

        def evolve_spinal_ode(
            self,
            iaf: torch.Tensor,
            iae: torch.Tensor,
            icf: torch.Tensor,
            ice: torch.Tensor,
            idesc: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_triton and HAS_TRITON and iaf.is_cuda:
                return FusedSpinalCPGRenshawODEFunction.apply(
                    iaf, iae, icf, ice, idesc,
                    self.tau_u_raw, self.tau_v_raw, self.tau_r_raw,
                    self.b_adapt_raw, self.w_ia_raw, self.w_rc_raw, self.kappa_raw,
                    self.i_tonic, self.init_uf, self.init_ue,
                    self.dt_step, self.beta_desc, self.phi_beta, self.disable_cpg,
                )
            return spinal_cpg_renshaw_ode_eager(
                iaf, iae, icf, ice, idesc,
                self.tau_u_raw, self.tau_v_raw, self.tau_r_raw,
                self.b_adapt_raw, self.w_ia_raw, self.w_rc_raw, self.kappa_raw,
                self.i_tonic, self.init_uf, self.init_ue,
                self.dt_step, self.beta_desc, self.phi_beta, self.disable_cpg,
            )

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            if not math.isfinite(self.phi_beta) or self.phi_beta <= 0.0:
                raise ValueError(f"phi_beta must be finite and positive, got {self.phi_beta!r}.")
            iaf, iae, icf, ice, idesc = self.in_proj(x).chunk(5, dim=-1)
            uf, ue, vf, ve, rc = self.evolve_spinal_ode(
                iaf, iae, icf, ice, idesc, use_triton=use_triton
            )
            yf = F.softplus(self.phi_beta * uf) / self.phi_beta
            ye = F.softplus(self.phi_beta * ue) / self.phi_beta
            obs = torch.cat([yf, ye, rc], dim=-1)
            out = self.out_norm(x + self.out_proj(obs))

            with torch.no_grad():
                yf_c = yf.float() - yf.float().mean(dim=1, keepdim=True)
                ye_c = ye.float() - ye.float().mean(dim=1, keepdim=True)
                corr = (yf_c * ye_c).mean(dim=1) / torch.sqrt(
                    (yf_c * yf_c).mean(dim=1) * (ye_c * ye_c).mean(dim=1)
                ).clamp_min(1e-6)
                diagnostics = _LazyDiagDict({
                    "mean_flexor_rate": yf.float().mean(),
                    "mean_extensor_rate": ye.float().mean(),
                    "mean_renshaw_rate": rc.float().mean(),
                    "mean_antiphase_corr": corr.mean(),
                })
            return out, diagnostics


# ==============================================================================
# 5. Tile-Accurate Triton Simulator, Gradcheck & HBM Bandwidth Profiler
# ==============================================================================

def simulate_triton_spinal_pathway_kernel(
    x_abeta: np.ndarray,
    x_cfiber: np.ndarray,
    x_desc: np.ndarray,
    kappa_pad: np.ndarray,
    gamma_ia: np.ndarray,
    lambda_rc: np.ndarray,
    alpha_cpg: np.ndarray,
    omega_cpg: np.ndarray,
    beta_desc: float = 0.50,
    block_dh: int = 32,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulates `fused_spinal_dorsal_reflex_renshaw_fwd_kernel` tile-by-tile across
    rows = B * L and paired Flexor/Extensor tiles of size BLOCK_DH in SRAM, and
    computes exact HBM memory traffic savings.
    """
    B, L, D = x_abeta.shape
    D_half = D // 2
    num_rows = B * L

    xa_2d = x_abeta.reshape(num_rows, D)
    xc_2d = x_cfiber.reshape(num_rows, D)
    xd_2d = x_desc.reshape(num_rows, D)
    out_2d = np.zeros_like(xa_2d)

    for row_id in range(num_rows):
        t_seg = float(row_id % L)
        for c0 in range(0, D_half, block_dh):
            c1 = min(c0 + block_dh, D_half)

            xa_f = xa_2d[row_id, c0:c1]
            xa_e = xa_2d[row_id, D_half + c0:D_half + c1]
            xc_f = xc_2d[row_id, c0:c1]
            xc_e = xc_2d[row_id, D_half + c0:D_half + c1]
            xd_f = xd_2d[row_id, c0:c1]
            xd_e = xd_2d[row_id, D_half + c0:D_half + c1]

            kap_f = kappa_pad[c0:c1]
            kap_e = kappa_pad[D_half + c0:D_half + c1]
            gam_ia = gamma_ia[c0:c1]
            lam_f = lambda_rc[c0:c1]
            lam_e = lambda_rc[D_half + c0:D_half + c1]
            alp_f = alpha_cpg[c0:c1]
            alp_e = alpha_cpg[D_half + c0:D_half + c1]
            omega = omega_cpg[c0:c1]

            g_pad_f = np.exp(-kap_f * (xa_f * xa_f + beta_desc * xd_f * xd_f))
            g_pad_e = np.exp(-kap_e * (xa_e * xa_e + beta_desc * xd_e * xd_e))
            s_f = xa_f + g_pad_f * np.tanh(xc_f)
            s_e = xa_e + g_pad_e * np.tanh(xc_e)

            r_f = s_f - gam_ia * (s_e / (1.0 + s_e * s_e))
            r_e = s_e - gam_ia * (s_f / (1.0 + s_f * s_f))

            phase = omega * t_seg
            out_2d[row_id, c0:c1] = (r_f / (1.0 + lam_f * r_f * r_f)) + alp_f * np.sin(phase)
            out_2d[row_id, D_half + c0:D_half + c1] = (r_e / (1.0 + lam_e * r_e * r_e)) + alp_e * np.cos(phase)

    out = out_2d.reshape(B, L, D)

    # HBM Bandwidth Comparison (Forward + Backward):
    # Unfused Eager PyTorch launches 11 elementwise/slice kernels across Dorsal Gate,
    # Flexor-Extensor split, Ia reciprocal inhibition, Renshaw inhibition, and CPG wave,
    # incurring ~42 tensor passes over [B, L, D] across Fwd+Bwd.
    # Fused Paired-Channel Triton Kernel reads (XAbeta, XC, XDesc) once and writes Out
    # once in Fwd (4 passes), and reads 4 + writes 3 in Bwd (11 total passes vs 42 eager passes).
    elem_bytes = B * L * D * bytes_per_elem
    eager_hbm_bytes = 42 * elem_bytes
    triton_hbm_bytes = 7 * elem_bytes + 4 * D * bytes_per_elem

    stats = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }
    return out, stats







if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedSpinalDorsalReflexRenshawFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedSpinalDorsalReflexRenshawFunction.")

    class SpinalCordPathwayOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SpinalCordPathwayOp.")

    class FusedSpinalCPGRenshawODEFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedSpinalCPGRenshawODEFunction.")

    class SpinalCPGReflexODEBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SpinalCPGReflexODEBlock.")


__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]
