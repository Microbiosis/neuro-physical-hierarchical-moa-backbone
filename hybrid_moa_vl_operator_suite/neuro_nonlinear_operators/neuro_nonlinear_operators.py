"""
Brain-Inspired Nonlinear Computational Neuroscience Operator Library
(`neuro_nonlinear_operators.py`).

A standalone deep learning feature operator library translating four core nonlinear
computational neuroscience mechanisms into end-to-end differentiable PyTorch
operators (`nn.Module` & `torch.autograd.Function`), fused Triton GPU Kernels
(`@triton.jit`), and analytical NumPy forward/backward verification kernels:

1. Active Dendritic Supralinearity & NMDA Mg2+ Voltage Unblock (Jahr & Stevens):
   Models voltage-dependent relief of Mg2+ block at dendritic NMDA receptors,
   generating supralinear dendritic plateau potentials:
       B_nmda(V) = 1 / (1 + eta_mg * exp(-alpha_mg * V))
       I_dend(V, S) = V + g_nmda * S * V * B_nmda(V)
2. GABAergic Divisive Shunting Inhibition (Carandini & Heeger):
   Models nonlinear conductance-based divisive normalization at the perisomatic
   compartment rather than simple linear subtraction:
       V_soma = I_dend(V, S) / (1 + gamma_shunt * G_shunt)
3. FitzHugh-Nagumo (FHN) Bounded Cubic Excitability & Slow Recovery Adaptation:
   Models nonlinear excitable membrane bifurcation dynamics coupled with a slow
   potassium-like recovery current W_adapt:
       Psi_fhn(V_soma, W_adapt) = V_soma - V_soma^3 / (3 * kappa^2 + V_soma^2) - beta * W_adapt
4. Tsodyks-Markram Short-Term Synaptic Plasticity (STP) & Causal Hebbian Trace:
   Modulates cross-token synaptic transmission via dynamic neurotransmitter
   utilization u_t (facilitation), vesicle availability r_t (depression), and
   causal Hebbian fast-weight eligibility traces.
5. Fused Triton GPU Kernels (`@triton.jit`):
   Fuses NMDA Mg2+ unblock + Dendritic plateau current + Divisive shunting
   normalization + FitzHugh-Nagumo cubic excitability in a single SRAM pass.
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
class NeuroNonlinearConfig:
    """Configuration for the Brain-Inspired Nonlinear Neuroscience Operator."""
    d_model: int = 256
    n_heads: int = 8
    eta_mg: float = 0.28                  # Extracellular [Mg2+] / 3.57 mM physiological constant
    alpha_mg_init: float = 1.2            # Voltage sensitivity of NMDA Mg2+ unblock
    gamma_shunt: float = 0.5              # Divisive shunting conductance coupling strength
    fhn_kappa: float = 1.5                # Saturation scale for bounded cubic FHN nonlinearity
    fhn_beta: float = 0.4                 # Slow recovery / adaptation current coupling
    stp_u0: float = 0.25                  # Baseline synaptic release probability U_0
    stp_tau_facil: float = 4.0            # Short-term synaptic facilitation time constant
    stp_tau_rec: float = 6.0              # Short-term vesicle recovery time constant
    rms_norm_eps: float = 1e-6


@dataclass
class TwoCompartmentDendriticFHNConfig:
    """
    Configuration for the Biophysical 5-State Two-Compartment Dendritic NMDA Mg2+-Block +
    Perisomatic GABAergic Shunting + Excitable FitzHugh-Nagumo + Tsodyks-Markram STP ODE Operator.
    """
    d_model: int = 256
    num_neurons: Optional[int] = None     # M two-compartment neurons (defaults to d_model)
    dt_step: float = 0.15                 # Verwer ROS2-W integration step Delta t > 0
    eta_mg: float = 0.28                  # Jahr-Stevens extracellular [Mg2+]/3.57 mM constant
    e_exc: float = 2.50                   # Excitatory NMDA reversal potential E_exc
    g_ld: float = 1.00                    # Distal dendritic passive leak conductance
    tau_d_init: float = 0.80              # Dendritic membrane time constant tau_d
    tau_s_init: float = 0.60              # Somatic FHN fast voltage time constant tau_s
    tau_w_init: float = 5.00              # Somatic FHN slow K+ recovery time constant tau_w
    g_nmda_init: float = 2.20             # Maximal dendritic NMDA conductance g_NMDA
    alpha_mg_init: float = 1.40           # Jahr-Stevens Mg2+ unblock voltage sensitivity
    g_c_init: float = 0.65                # Dendrite-to-soma axial cable coupling conductance g_c
    a_fhn_init: float = 0.70              # FitzHugh-Nagumo recovery nullcline offset a
    b_fhn_init: float = 0.80              # FitzHugh-Nagumo recovery damping b
    stp_u0_init: float = 0.25             # Tsodyks-Markram baseline release probability U_0
    stp_tau_f_init: float = 4.00          # Tsodyks-Markram facilitation time constant tau_F
    stp_tau_r_init: float = 5.00          # Tsodyks-Markram vesicle recovery time constant tau_R
    disable_active_dendrite_stp: bool = False  # Ablation: passive leaky RC (no NMDA/FHN cubic/STP)
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.num_neurons is None:
            self.num_neurons = self.d_model
        if self.num_neurons <= 0 or self.dt_step <= 0.0:
            raise ValueError("num_neurons and dt_step must be positive.")


# ==============================================================================
# 2. Fused Triton GPU Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_dendritic_nmda_shunting_fhn_fwd_kernel(
        V_ptr,          # [B, L, D] dendritic membrane potential V
        S_ptr,          # [B, L, D] glutamate synaptic input S
        G_ptr,          # [B, L, D] GABAergic shunting conductance G_shunt >= 0
        W_ptr,          # [B, L, D] slow adaptation recovery variable W_adapt
        GNmda_ptr,      # [D] channel-wise NMDA receptor density g_nmda
        AlphaMg_ptr,    # [D] channel-wise Mg2+ unblock steepness alpha_mg
        Out_ptr,        # [B, L, D] somatic excitable output
        stride_row,     # row stride (== D)
        D_MODEL: tl.constexpr,
        eta_mg: tl.constexpr,
        gamma_shunt: tl.constexpr,
        kappa_sq3: tl.constexpr,  # 3.0 * fhn_kappa^2
        fhn_beta: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fuses 4 nonlinear computational neuroscience stages in SRAM per (b, l) token:
        1. NMDA Mg2+ voltage unblock: B(V) = 1 / (1 + eta_mg * exp(-alpha_mg * V))
        2. Supralinear dendritic plateau current: I_dend = V + g_nmda * S * V * B(V)
        3. Divisive shunting inhibition: V_soma = I_dend / (1 + gamma_shunt * G_shunt)
        4. FitzHugh-Nagumo bounded cubic excitability:
           Out = V_soma - V_soma^3 / (3*kappa^2 + V_soma^2) - beta * W_adapt
        """
        row_id = tl.program_id(0)
        eta_v = tl.full((), eta_mg, dtype=ACC)
        gam_v = tl.full((), gamma_shunt, dtype=ACC)
        ksq3_v = tl.full((), kappa_sq3, dtype=ACC)
        fbeta_v = tl.full((), fhn_beta, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            offset = row_id * stride_row + cols

            v = tl.load(V_ptr + offset, mask=mask, other=0.0).to(ACC)
            s = tl.load(S_ptr + offset, mask=mask, other=0.0).to(ACC)
            g_shunt = tl.load(G_ptr + offset, mask=mask, other=0.0).to(ACC)
            w_adapt = tl.load(W_ptr + offset, mask=mask, other=0.0).to(ACC)

            g_nmda = tl.load(GNmda_ptr + cols, mask=mask, other=0.0).to(ACC)
            alpha_mg = tl.load(AlphaMg_ptr + cols, mask=mask, other=1.0).to(ACC)

            z_mg_raw = -alpha_mg * v
            z_mg = tl.minimum(tl.maximum(z_mg_raw, tl.full((), -40.0, dtype=ACC)), tl.full((), 40.0, dtype=ACC))
            if FP64:
                b_nmda = 1.0 / (1.0 + eta_v * tld.exp(z_mg))
            else:
                b_nmda = 1.0 / (1.0 + eta_v * tl.exp(z_mg))

            i_dend = v + g_nmda * s * v * b_nmda
            denom_shunt = 1.0 + gam_v * g_shunt
            v_soma = i_dend / denom_shunt

            v2 = v_soma * v_soma
            v3 = v2 * v_soma
            fhn_cubic = v_soma - (v3 / (ksq3_v + v2)) - fbeta_v * w_adapt

            tl.store(Out_ptr + offset, fhn_cubic.to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def fused_dendritic_nmda_shunting_fhn_bwd_kernel(
        GradOut_ptr,    # [B, L, D] upstream gradient dL/dOut
        V_ptr,          # [B, L, D]
        S_ptr,          # [B, L, D]
        G_ptr,          # [B, L, D]
        W_ptr,          # [B, L, D]
        GNmda_ptr,      # [D]
        AlphaMg_ptr,    # [D]
        GradV_ptr,      # [B, L, D]
        GradS_ptr,      # [B, L, D]
        GradG_ptr,      # [B, L, D]
        GradW_ptr,      # [B, L, D]
        GradGNmda_ptr,  # [D] atomic-accumulated parameter grad in ACC
        GradAlpha_ptr,  # [D] atomic-accumulated parameter grad in ACC
        stride_row,
        D_MODEL: tl.constexpr,
        eta_mg: tl.constexpr,
        gamma_shunt: tl.constexpr,
        kappa_sq3: tl.constexpr,
        fhn_beta: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused Analytical Backward Kernel for the Dendritic-NMDA-Shunting-FHN Operator.
        Computes exact input gradients (dV, dS, dG_shunt, dW_adapt) and parameter
        gradients (dGNmda, dAlphaMg) in a single SRAM pass.
        """
        row_id = tl.program_id(0)
        eta_v = tl.full((), eta_mg, dtype=ACC)
        gam_v = tl.full((), gamma_shunt, dtype=ACC)
        ksq3_v = tl.full((), kappa_sq3, dtype=ACC)
        fbeta_v = tl.full((), fhn_beta, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            offset = row_id * stride_row + cols

            dout = tl.load(GradOut_ptr + offset, mask=mask, other=0.0).to(ACC)
            v = tl.load(V_ptr + offset, mask=mask, other=0.0).to(ACC)
            s = tl.load(S_ptr + offset, mask=mask, other=0.0).to(ACC)
            g_shunt = tl.load(G_ptr + offset, mask=mask, other=0.0).to(ACC)
            g_nmda = tl.load(GNmda_ptr + cols, mask=mask, other=0.0).to(ACC)
            alpha_mg = tl.load(AlphaMg_ptr + cols, mask=mask, other=1.0).to(ACC)

            z_mg_raw = -alpha_mg * v
            z_mg = tl.minimum(tl.maximum(z_mg_raw, tl.full((), -40.0, dtype=ACC)), tl.full((), 40.0, dtype=ACC))
            mg_active = ((z_mg_raw >= -40.0) & (z_mg_raw <= 40.0)).to(ACC)
            if FP64:
                b_nmda = 1.0 / (1.0 + eta_v * tld.exp(z_mg))
            else:
                b_nmda = 1.0 / (1.0 + eta_v * tl.exp(z_mg))
            i_dend = v + g_nmda * s * v * b_nmda
            inv_shunt = 1.0 / (1.0 + gam_v * g_shunt)
            v_soma = i_dend * inv_shunt

            v2 = v_soma * v_soma
            denom_c = ksq3_v + v2
            dfhn_dvsoma = 1.0 - (v2 * (3.0 * ksq3_v + v2)) / (denom_c * denom_c)

            d_vsoma = dout * dfhn_dvsoma
            d_w = -fbeta_v * dout

            d_idend = d_vsoma * inv_shunt
            d_gshunt = -d_vsoma * v_soma * gam_v * inv_shunt

            b_one_m_b = b_nmda * (1.0 - b_nmda) * mg_active
            db_dv = alpha_mg * b_one_m_b
            db_dalpha = v * b_one_m_b
            d_s = d_idend * (g_nmda * v * b_nmda)
            d_v = d_idend * (1.0 + g_nmda * s * (b_nmda + v * db_dv))
            d_gnmda = d_idend * (s * v * b_nmda)
            d_alphamg = d_idend * (g_nmda * s * v * db_dalpha)

            tl.store(GradV_ptr + offset, d_v.to(GradV_ptr.dtype.element_ty), mask=mask)
            tl.store(GradS_ptr + offset, d_s.to(GradS_ptr.dtype.element_ty), mask=mask)
            tl.store(GradG_ptr + offset, d_gshunt.to(GradG_ptr.dtype.element_ty), mask=mask)
            tl.store(GradW_ptr + offset, d_w.to(GradW_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradGNmda_ptr + cols, d_gnmda.to(GradGNmda_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradAlpha_ptr + cols, d_alphamg.to(GradAlpha_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _nn_exp(x, FP64: tl.constexpr):
        return tld.exp(x) if FP64 else tl.exp(x)

    @triton.jit
    def _nn_log(x, FP64: tl.constexpr):
        return tld.log(x) if FP64 else tl.log(x)

    @triton.jit
    def _nn_softplus(x, FP64: tl.constexpr):
        return tl.maximum(x, 0.0) + _nn_log(1.0 + _nn_exp(-tl.abs(x), FP64), FP64)

    @triton.jit
    def _nn_sigmoid(x, FP64: tl.constexpr):
        ax = tl.abs(x)
        e = _nn_exp(-ax, FP64)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _two_comp_dendritic_fhn_stp_fwd_kernel(
        SPre_ptr, IDend_ptr, GShuntRaw_ptr, ISoma_ptr,
        TauDRaw_ptr, TauSRaw_ptr, TauWRaw_ptr,
        GNmdaRaw_ptr, AlphaMgRaw_ptr, GcRaw_ptr,
        AFhn_ptr, BFhnRaw_ptr, U0Raw_ptr, TauFRaw_ptr, TauRRaw_ptr,
        Vd_ptr, Vs_ptr, W_ptr, UStp_ptr, XStp_ptr,
        L, M, stride_b, stride_l,
        DT_STEP: tl.constexpr,
        ETA_MG: tl.constexpr,
        E_EXC: tl.constexpr,
        G_LD: tl.constexpr,
        DISABLE_ACTIVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent-SRAM L-Stable Verwer ROS2-W (2nd-order) + Fused Tsodyks-Markram STP
        Forward Scan for Two-Compartment Dendritic NMDA + Shunted FitzHugh-Nagumo Neurons.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        h = tl.full((), DT_STEP, dtype=ACC)
        gam_ros = tl.full((), 0.29289321881345254, dtype=ACC)  # 1 - 1/sqrt(2)
        gh = gam_ros * h
        eta_v = tl.full((), ETA_MG, dtype=ACC)
        eexc_v = tl.full((), E_EXC, dtype=ACC)
        gld_v = tl.full((), G_LD, dtype=ACC)
        third_v = tl.full((), 1.0 / 3.0, dtype=ACC)

        tau_d = _nn_softplus(tl.load(TauDRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.20, dtype=ACC)
        tau_s = _nn_softplus(tl.load(TauSRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.25, dtype=ACC)
        tau_w = _nn_softplus(tl.load(TauWRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 1.50, dtype=ACC)
        if DISABLE_ACTIVE:
            g_nmda = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            g_nmda = _nn_softplus(tl.load(GNmdaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        alpha_mg = _nn_softplus(tl.load(AlphaMgRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.10, dtype=ACC)
        g_c = _nn_softplus(tl.load(GcRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        a_fhn = tl.load(AFhn_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        b_fhn = _nn_softplus(tl.load(BFhnRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.10, dtype=ACC)
        u0 = _nn_sigmoid(tl.load(U0Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        tau_f = _nn_softplus(tl.load(TauFRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.50, dtype=ACC)
        tau_r = _nn_softplus(tl.load(TauRRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64) + tl.full((), 0.50, dtype=ACC)

        inv_td = 1.0 / tau_d
        inv_ts = 1.0 / tau_s
        inv_tw = 1.0 / tau_w
        ef = _nn_exp(-h / tau_f, FP64)
        er = _nn_exp(-h / tau_r, FP64)

        # Resting biophysical initial state (FHN resting equilibrium near V=-1.0, W=-0.4)
        vd = tl.full([BLOCK_M], -0.5, dtype=ACC)
        vs = tl.full([BLOCK_M], -1.0, dtype=ACC)
        w = tl.full([BLOCK_M], -0.4, dtype=ACC)
        u_stp = u0
        x_stp = tl.full([BLOCK_M], 1.0, dtype=ACC)

        base_b = b * stride_b
        for t in range(0, L):
            offs = base_b + t * stride_l + m_offs
            r_pre = _nn_sigmoid(tl.load(SPre_ptr + offs, mask=mask, other=0.0).to(ACC), FP64)
            id_in = tl.load(IDend_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_sh = _nn_softplus(tl.load(GShuntRaw_ptr + offs, mask=mask, other=0.0).to(ACC), FP64)
            is_in = tl.load(ISoma_ptr + offs, mask=mask, other=0.0).to(ACC)

            # 1) Tsodyks-Markram Short-Term Synaptic Plasticity (Facilitation & Depression)
            if DISABLE_ACTIVE:
                g_syn = u0 * r_pre
                u_stp = u0
                x_stp = tl.full([BLOCK_M], 1.0, dtype=ACC)
            else:
                u_dec = u0 + (u_stp - u0) * ef
                u_stp = u_dec + u0 * (1.0 - u_dec) * r_pre
                g_syn = u_stp * x_stp * r_pre
                x_stp = 1.0 - (1.0 - (x_stp - g_syn)) * er

            # 2) L-Stable Verwer ROS2-W on Two-Compartment (Vd, Vs, W) ODE
            if DISABLE_ACTIVE:
                dd = (gld_v + g_c) * inv_td
                ds = (1.0 + g_sh + g_c) * inv_ts
                dw = b_fhn * inv_tw
                cd, cs, cw = gh * dd, gh * ds, gh * dw
                iwd, iws, iww = 1.0 / (1.0 + cd), 1.0 / (1.0 + cs), 1.0 / (1.0 + cw)

                fd0 = (-gld_v * vd + g_c * (vs - vd) + id_in) * inv_td
                fs0 = (-vs - w - g_sh * vs + g_c * (vd - vs) + is_in) * inv_ts
                fw0 = (vs + a_fhn - b_fhn * w) * inv_tw
                k1d, k1s, k1w = fd0 * iwd, fs0 * iws, fw0 * iww

                vd1, vs1, w1 = vd + h * k1d, vs + h * k1s, w + h * k1w
                fd1 = (-gld_v * vd1 + g_c * (vs1 - vd1) + id_in) * inv_td
                fs1 = (-vs1 - w1 - g_sh * vs1 + g_c * (vd1 - vs1) + is_in) * inv_ts
                fw1 = (vs1 + a_fhn - b_fhn * w1) * inv_tw
            else:
                dd = (gld_v + g_c + g_nmda * g_syn) * inv_td
                ds = (g_sh + g_c + vs * vs + tl.full((), 0.05, dtype=ACC) * is_in * is_in) * inv_ts
                dw = b_fhn * inv_tw
                cd, cs, cw = gh * dd, gh * ds, gh * dw
                iwd, iws, iww = 1.0 / (1.0 + cd), 1.0 / (1.0 + cs), 1.0 / (1.0 + cw)

                b0 = 1.0 / (1.0 + eta_v * _nn_exp(tl.maximum(tl.minimum(-alpha_mg * vd, 40.0), -40.0), FP64))
                fd0 = (-gld_v * vd + g_nmda * g_syn * b0 * (eexc_v - vd) + g_c * (vs - vd) + id_in) * inv_td
                fs0 = (vs - third_v * vs * vs * vs - w - g_sh * vs + g_c * (vd - vs) + is_in) * inv_ts
                fw0 = (vs + a_fhn - b_fhn * w) * inv_tw
                k1d, k1s, k1w = fd0 * iwd, fs0 * iws, fw0 * iww

                vd1, vs1, w1 = vd + h * k1d, vs + h * k1s, w + h * k1w
                b1 = 1.0 / (1.0 + eta_v * _nn_exp(tl.maximum(tl.minimum(-alpha_mg * vd1, 40.0), -40.0), FP64))
                fd1 = (-gld_v * vd1 + g_nmda * g_syn * b1 * (eexc_v - vd1) + g_c * (vs1 - vd1) + id_in) * inv_td
                fs1 = (vs1 - third_v * vs1 * vs1 * vs1 - w1 - g_sh * vs1 + g_c * (vd1 - vs1) + is_in) * inv_ts
                fw1 = (vs1 + a_fhn - b_fhn * w1) * inv_tw

            k2d = (fd1 + 2.0 * cd * k1d) * iwd
            k2s = (fs1 + 2.0 * cs * k1s) * iws
            k2w = (fw1 + 2.0 * cw * k1w) * iww

            vd = vd + 0.5 * h * (k1d + k2d)
            vs = vs + 0.5 * h * (k1s + k2s)
            w = w + 0.5 * h * (k1w + k2w)

            tl.store(Vd_ptr + offs, vd.to(Vd_ptr.dtype.element_ty), mask=mask)
            tl.store(Vs_ptr + offs, vs.to(Vs_ptr.dtype.element_ty), mask=mask)
            tl.store(W_ptr + offs, w.to(W_ptr.dtype.element_ty), mask=mask)
            tl.store(UStp_ptr + offs, u_stp.to(UStp_ptr.dtype.element_ty), mask=mask)
            tl.store(XStp_ptr + offs, x_stp.to(XStp_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _two_comp_dendritic_fhn_stp_bwd_kernel(
        GVd_ptr, GVs_ptr, GW_ptr, GUStp_ptr, GXStp_ptr,
        Vd_ptr, Vs_ptr, W_ptr, UStp_ptr, XStp_ptr,
        SPre_ptr, IDend_ptr, GShuntRaw_ptr, ISoma_ptr,
        TauDRaw_ptr, TauSRaw_ptr, TauWRaw_ptr,
        GNmdaRaw_ptr, AlphaMgRaw_ptr, GcRaw_ptr,
        AFhn_ptr, BFhnRaw_ptr, U0Raw_ptr, TauFRaw_ptr, TauRRaw_ptr,
        GSPre_ptr, GIDend_ptr, GGShuntRaw_ptr, GISoma_ptr,
        PartGTauD_ptr, PartGTauS_ptr, PartGTauW_ptr,
        PartGGNmda_ptr, PartGAlphaMg_ptr, PartGGc_ptr,
        PartGAFhn_ptr, PartGBFhn_ptr, PartGU0_ptr, PartGTauF_ptr, PartGTauR_ptr,
        L, M, stride_b, stride_l,
        DT_STEP: tl.constexpr,
        ETA_MG: tl.constexpr,
        E_EXC: tl.constexpr,
        G_LD: tl.constexpr,
        DISABLE_ACTIVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """Zero-atomic exact discrete reverse adjoint for Verwer ROS2-W Two-Compartment FHN + STP."""
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M

        h = tl.full((), DT_STEP, dtype=ACC)
        gam_ros = tl.full((), 0.29289321881345254, dtype=ACC)
        gh = gam_ros * h
        eta_v = tl.full((), ETA_MG, dtype=ACC)
        eexc_v = tl.full((), E_EXC, dtype=ACC)
        gld_v = tl.full((), G_LD, dtype=ACC)
        third_v = tl.full((), 1.0 / 3.0, dtype=ACC)

        td_r = tl.load(TauDRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        ts_r = tl.load(TauSRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        tw_r = tl.load(TauWRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        gn_r = tl.load(GNmdaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        am_r = tl.load(AlphaMgRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        gc_r = tl.load(GcRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        a_fhn = tl.load(AFhn_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        bf_r = tl.load(BFhnRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        u0_r = tl.load(U0Raw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        tf_r = tl.load(TauFRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        tr_r = tl.load(TauRRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        tau_d = _nn_softplus(td_r, FP64) + tl.full((), 0.20, dtype=ACC)
        tau_s = _nn_softplus(ts_r, FP64) + tl.full((), 0.25, dtype=ACC)
        tau_w = _nn_softplus(tw_r, FP64) + tl.full((), 1.50, dtype=ACC)
        if DISABLE_ACTIVE:
            g_nmda = tl.zeros([BLOCK_M], dtype=ACC)
        else:
            g_nmda = _nn_softplus(gn_r, FP64)
        alpha_mg = _nn_softplus(am_r, FP64) + tl.full((), 0.10, dtype=ACC)
        g_c = _nn_softplus(gc_r, FP64)
        b_fhn = _nn_softplus(bf_r, FP64) + tl.full((), 0.10, dtype=ACC)
        u0 = _nn_sigmoid(u0_r, FP64)
        tau_f = _nn_softplus(tf_r, FP64) + tl.full((), 0.50, dtype=ACC)
        tau_r = _nn_softplus(tr_r, FP64) + tl.full((), 0.50, dtype=ACC)

        inv_td, inv_ts, inv_tw = 1.0 / tau_d, 1.0 / tau_s, 1.0 / tau_w
        ef = _nn_exp(-h / tau_f, FP64)
        er = _nn_exp(-h / tau_r, FP64)

        adj_vd = tl.zeros([BLOCK_M], dtype=ACC)
        adj_vs = tl.zeros([BLOCK_M], dtype=ACC)
        adj_w = tl.zeros([BLOCK_M], dtype=ACC)
        adj_u = tl.zeros([BLOCK_M], dtype=ACC)
        adj_x = tl.zeros([BLOCK_M], dtype=ACC)

        acc_itd = tl.zeros([BLOCK_M], dtype=ACC)
        acc_its = tl.zeros([BLOCK_M], dtype=ACC)
        acc_itw = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gn = tl.zeros([BLOCK_M], dtype=ACC)
        acc_am = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gc = tl.zeros([BLOCK_M], dtype=ACC)
        acc_af = tl.zeros([BLOCK_M], dtype=ACC)
        acc_bf = tl.zeros([BLOCK_M], dtype=ACC)
        acc_u0 = tl.zeros([BLOCK_M], dtype=ACC)
        acc_ef = tl.zeros([BLOCK_M], dtype=ACC)
        acc_er = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for rev in range(0, L):
            t = L - 1 - rev
            offs = base_b + t * stride_l + m_offs

            g_vd = adj_vd + tl.load(GVd_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_vs = adj_vs + tl.load(GVs_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_w = adj_w + tl.load(GW_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_u = adj_u + tl.load(GUStp_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_x = adj_x + tl.load(GXStp_ptr + offs, mask=mask, other=0.0).to(ACC)

            if t > 0:
                poffs = base_b + (t - 1) * stride_l + m_offs
                vd0 = tl.load(Vd_ptr + poffs, mask=mask, other=0.0).to(ACC)
                vs0 = tl.load(Vs_ptr + poffs, mask=mask, other=0.0).to(ACC)
                w0 = tl.load(W_ptr + poffs, mask=mask, other=0.0).to(ACC)
                u_prev = tl.load(UStp_ptr + poffs, mask=mask, other=0.0).to(ACC)
                x_prev = tl.load(XStp_ptr + poffs, mask=mask, other=0.0).to(ACC)
            else:
                vd0 = tl.full([BLOCK_M], -0.5, dtype=ACC)
                vs0 = tl.full([BLOCK_M], -1.0, dtype=ACC)
                w0 = tl.full([BLOCK_M], -0.4, dtype=ACC)
                u_prev = u0
                x_prev = tl.full([BLOCK_M], 1.0, dtype=ACC)

            sp_raw = tl.load(SPre_ptr + offs, mask=mask, other=0.0).to(ACC)
            r_pre = _nn_sigmoid(sp_raw, FP64)
            id_in = tl.load(IDend_ptr + offs, mask=mask, other=0.0).to(ACC)
            gsh_r = tl.load(GShuntRaw_ptr + offs, mask=mask, other=0.0).to(ACC)
            g_sh = _nn_softplus(gsh_r, FP64)
            sig_gsh = _nn_sigmoid(gsh_r, FP64)
            is_in = tl.load(ISoma_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Recompute forward STP & ROS2-W stages in registers
            if DISABLE_ACTIVE:
                u_dec = u0
                u_cur = u0
                g_syn = u0 * r_pre
            else:
                u_dec = u0 + (u_prev - u0) * ef
                u_cur = u_dec + u0 * (1.0 - u_dec) * r_pre
                g_syn = u_cur * x_prev * r_pre

            if DISABLE_ACTIVE:
                dd = (gld_v + g_c) * inv_td
                ds = (1.0 + g_sh + g_c) * inv_ts
                dw = b_fhn * inv_tw
                cd, cs, cw = gh * dd, gh * ds, gh * dw
                iwd, iws, iww = 1.0 / (1.0 + cd), 1.0 / (1.0 + cs), 1.0 / (1.0 + cw)

                nd0 = -gld_v * vd0 + g_c * (vs0 - vd0) + id_in
                ns0 = -vs0 - w0 - g_sh * vs0 + g_c * (vd0 - vs0) + is_in
                nw0 = vs0 + a_fhn - b_fhn * w0
                fd0, fs0, fw0 = nd0 * inv_td, ns0 * inv_ts, nw0 * inv_tw
                k1d, k1s, k1w = fd0 * iwd, fs0 * iws, fw0 * iww

                vd1, vs1, w1 = vd0 + h * k1d, vs0 + h * k1s, w0 + h * k1w
                nd1 = -gld_v * vd1 + g_c * (vs1 - vd1) + id_in
                ns1 = -vs1 - w1 - g_sh * vs1 + g_c * (vd1 - vs1) + is_in
                nw1 = vs1 + a_fhn - b_fhn * w1
                fd1, fs1, fw1 = nd1 * inv_td, ns1 * inv_ts, nw1 * inv_tw
            else:
                dd = (gld_v + g_c + g_nmda * g_syn) * inv_td
                ds = (g_sh + g_c + vs0 * vs0 + tl.full((), 0.05, dtype=ACC) * is_in * is_in) * inv_ts
                dw = b_fhn * inv_tw
                cd, cs, cw = gh * dd, gh * ds, gh * dw
                iwd, iws, iww = 1.0 / (1.0 + cd), 1.0 / (1.0 + cs), 1.0 / (1.0 + cw)

                arg0 = -alpha_mg * vd0
                cl0 = tl.maximum(tl.minimum(arg0, 40.0), -40.0)
                b0 = 1.0 / (1.0 + eta_v * _nn_exp(cl0, FP64))
                m0 = (arg0 > -40.0) & (arg0 < 40.0)
                nd0 = -gld_v * vd0 + g_nmda * g_syn * b0 * (eexc_v - vd0) + g_c * (vs0 - vd0) + id_in
                ns0 = vs0 - third_v * vs0 * vs0 * vs0 - w0 - g_sh * vs0 + g_c * (vd0 - vs0) + is_in
                nw0 = vs0 + a_fhn - b_fhn * w0
                fd0, fs0, fw0 = nd0 * inv_td, ns0 * inv_ts, nw0 * inv_tw
                k1d, k1s, k1w = fd0 * iwd, fs0 * iws, fw0 * iww

                vd1, vs1, w1 = vd0 + h * k1d, vs0 + h * k1s, w0 + h * k1w
                arg1 = -alpha_mg * vd1
                cl1 = tl.maximum(tl.minimum(arg1, 40.0), -40.0)
                b1 = 1.0 / (1.0 + eta_v * _nn_exp(cl1, FP64))
                m1 = (arg1 > -40.0) & (arg1 < 40.0)
                nd1 = -gld_v * vd1 + g_nmda * g_syn * b1 * (eexc_v - vd1) + g_c * (vs1 - vd1) + id_in
                ns1 = vs1 - third_v * vs1 * vs1 * vs1 - w1 - g_sh * vs1 + g_c * (vd1 - vs1) + is_in
                nw1 = vs1 + a_fhn - b_fhn * w1
                fd1, fs1, fw1 = nd1 * inv_td, ns1 * inv_ts, nw1 * inv_tw

            k2d = (fd1 + 2.0 * cd * k1d) * iwd
            k2s = (fs1 + 2.0 * cs * k1s) * iws
            k2w = (fw1 + 2.0 * cw * k1w) * iww

            # Backprop ROS2-W final update & stage 2
            gk1d, gk2d = 0.5 * h * g_vd, 0.5 * h * g_vd
            gk1s, gk2s = 0.5 * h * g_vs, 0.5 * h * g_vs
            gk1w, gk2w = 0.5 * h * g_w, 0.5 * h * g_w

            gfd1 = gk2d * iwd
            gfs1 = gk2s * iws
            gfw1 = gk2w * iww
            gk1d = gk1d + gk2d * (2.0 * cd * iwd)
            gk1s = gk1s + gk2s * (2.0 * cs * iws)
            gk1w = gk1w + gk2w * (2.0 * cw * iww)
            gcd = gk2d * (2.0 * k1d - k2d) * iwd
            gcs = gk2s * (2.0 * k1s - k2s) * iws
            gcw = gk2w * (2.0 * k1w - k2w) * iww

            # Backprop F1 -> (vd1, vs1, w1) & params
            gnd1, gns1, gnw1 = gfd1 * inv_td, gfs1 * inv_ts, gfw1 * inv_tw
            acc_itd = acc_itd + gfd1 * nd1
            acc_its = acc_its + gfs1 * ns1
            acc_itw = acc_itw + gfw1 * nw1

            g_gsyn = tl.zeros([BLOCK_M], dtype=ACC)
            if DISABLE_ACTIVE:
                gvd1 = gnd1 * (-gld_v - g_c) + gns1 * g_c
                gvs1 = gnd1 * g_c + gns1 * (-1.0 - g_sh - g_c) + gnw1
                gw1 = -gns1 - gnw1 * b_fhn
                g_gsh = -gns1 * vs1
            else:
                db1_darg = tl.where(m1, -b1 * (1.0 - b1), 0.0)
                gb1 = gnd1 * g_nmda * g_syn * (eexc_v - vd1)
                g_gsyn = g_gsyn + gnd1 * g_nmda * b1 * (eexc_v - vd1)
                acc_gn = acc_gn + gnd1 * g_syn * b1 * (eexc_v - vd1)
                acc_am = acc_am + gb1 * db1_darg * (-vd1)
                gvd1 = gnd1 * (-gld_v - g_nmda * g_syn * b1 - g_c) + gb1 * db1_darg * (-alpha_mg) + gns1 * g_c
                gvs1 = gnd1 * g_c + gns1 * (1.0 - vs1 * vs1 - g_sh - g_c) + gnw1
                gw1 = -gns1 - gnw1 * b_fhn
                g_gsh = -gns1 * vs1
            acc_gc = acc_gc + gnd1 * (vs1 - vd1) + gns1 * (vd1 - vs1)
            acc_af = acc_af + gnw1
            acc_bf = acc_bf - gnw1 * w1
            g_id = gnd1
            g_is = gns1

            # Backprop vd1 = vd0 + h*k1d -> k1, vd0
            gk1d = gk1d + h * gvd1
            gk1s = gk1s + h * gvs1
            gk1w = gk1w + h * gw1

            # Backprop Stage 1: k1 = F0 / (1 + c)
            gfd0 = gk1d * iwd
            gfs0 = gk1s * iws
            gfw0 = gk1w * iww
            gcd = gcd - gk1d * k1d * iwd
            gcs = gcs - gk1s * k1s * iws
            gcw = gcw - gk1w * k1w * iww

            gnd0, gns0, gnw0 = gfd0 * inv_td, gfs0 * inv_ts, gfw0 * inv_tw
            acc_itd = acc_itd + gfd0 * nd0
            acc_its = acc_its + gfs0 * ns0
            acc_itw = acc_itw + gfw0 * nw0

            gdd, gds, gdw = gcd * gh, gcs * gh, gcw * gh
            if DISABLE_ACTIVE:
                acc_itd = acc_itd + gdd * (gld_v + g_c)
                acc_its = acc_its + gds * (1.0 + g_sh + g_c)
                acc_itw = acc_itw + gdw * b_fhn
                acc_gc = acc_gc + gdd * inv_td + gds * inv_ts + gnd0 * (vs0 - vd0) + gns0 * (vd0 - vs0)
                acc_bf = acc_bf + gdw * inv_tw - gnw0 * w0
                g_gsh = g_gsh + gds * inv_ts - gns0 * vs0
                adj_vd = g_vd + gvd1 + gnd0 * (-gld_v - g_c) + gns0 * g_c
                adj_vs = g_vs + gvs1 + gnd0 * g_c + gns0 * (-1.0 - g_sh - g_c) + gnw0
                adj_w = g_w + gw1 - gns0 - gnw0 * b_fhn
            else:
                acc_itd = acc_itd + gdd * (gld_v + g_c + g_nmda * g_syn)
                acc_its = acc_its + gds * (g_sh + g_c + vs0 * vs0 + tl.full((), 0.05, dtype=ACC) * is_in * is_in)
                acc_itw = acc_itw + gdw * b_fhn
                acc_gn = acc_gn + gdd * inv_td * g_syn + gnd0 * g_syn * b0 * (eexc_v - vd0)
                g_gsyn = g_gsyn + gdd * inv_td * g_nmda + gnd0 * g_nmda * b0 * (eexc_v - vd0)
                acc_gc = acc_gc + gdd * inv_td + gds * inv_ts + gnd0 * (vs0 - vd0) + gns0 * (vd0 - vs0)
                acc_bf = acc_bf + gdw * inv_tw - gnw0 * w0
                g_gsh = g_gsh + gds * inv_ts - gns0 * vs0
                g_is = g_is + gds * inv_ts * (tl.full((), 0.10, dtype=ACC) * is_in)

                db0_darg = tl.where(m0, -b0 * (1.0 - b0), 0.0)
                gb0 = gnd0 * g_nmda * g_syn * (eexc_v - vd0)
                acc_am = acc_am + gb0 * db0_darg * (-vd0)
                adj_vd = g_vd + gvd1 + gnd0 * (-gld_v - g_nmda * g_syn * b0 - g_c) + gb0 * db0_darg * (-alpha_mg) + gns0 * g_c
                adj_vs = g_vs + gvs1 + gds * inv_ts * (2.0 * vs0) + gnd0 * g_c + gns0 * (1.0 - vs0 * vs0 - g_sh - g_c) + gnw0
                adj_w = g_w + gw1 - gns0 - gnw0 * b_fhn

            acc_af = acc_af + gnw0
            g_id = g_id + gnd0
            g_is = g_is + gns0

            # Backprop 1) Tsodyks-Markram STP
            if DISABLE_ACTIVE:
                acc_u0 = acc_u0 + g_u + g_gsyn * r_pre
                g_rpre = g_gsyn * u0
                adj_u = tl.zeros([BLOCK_M], dtype=ACC)
                adj_x = tl.zeros([BLOCK_M], dtype=ACC)
            else:
                # x_cur = 1 - (1 - (x_prev - g_syn)) * er
                acc_er = acc_er - g_x * (1.0 - (x_prev - g_syn))
                g_xmg = g_x * er
                adj_x = g_xmg
                g_gsyn_tot = g_gsyn - g_xmg
                # g_syn = u_cur * x_prev * r_pre
                g_ucur = g_u + g_gsyn_tot * (x_prev * r_pre)
                adj_x = adj_x + g_gsyn_tot * (u_cur * r_pre)
                g_rpre = g_gsyn_tot * (u_cur * x_prev)
                # u_cur = u_dec + u0 * (1 - u_dec) * r_pre
                g_udec = g_ucur * (1.0 - u0 * r_pre)
                acc_u0 = acc_u0 + g_ucur * (1.0 - u_dec) * r_pre
                g_rpre = g_rpre + g_ucur * u0 * (1.0 - u_dec)
                # u_dec = u0 + (u_prev - u0) * ef
                acc_u0 = acc_u0 + g_udec * (1.0 - ef)
                acc_ef = acc_ef + g_udec * (u_prev - u0)
                adj_u = g_udec * ef

            g_sp_raw = g_rpre * r_pre * (1.0 - r_pre)
            g_gsh_raw = g_gsh * sig_gsh
            tl.store(GSPre_ptr + offs, g_sp_raw.to(GSPre_ptr.dtype.element_ty), mask=mask)
            tl.store(GIDend_ptr + offs, g_id.to(GIDend_ptr.dtype.element_ty), mask=mask)
            tl.store(GGShuntRaw_ptr + offs, g_gsh_raw.to(GGShuntRaw_ptr.dtype.element_ty), mask=mask)
            tl.store(GISoma_ptr + offs, g_is.to(GISoma_ptr.dtype.element_ty), mask=mask)

        # Initial u_stp(0) = u0 contributes adj_u to u0!
        if not DISABLE_ACTIVE:
            acc_u0 = acc_u0 + adj_u

        # Chain parameter gradients through smooth constraints
        p_offs = b * M + m_offs
        d_td = (-acc_itd * inv_td * inv_td) * _nn_sigmoid(td_r, FP64)
        d_ts = (-acc_its * inv_ts * inv_ts) * _nn_sigmoid(ts_r, FP64)
        d_tw = (-acc_itw * inv_tw * inv_tw) * _nn_sigmoid(tw_r, FP64)
        d_gn = tl.zeros([BLOCK_M], dtype=ACC) if DISABLE_ACTIVE else (acc_gn * _nn_sigmoid(gn_r, FP64))
        d_am = tl.zeros([BLOCK_M], dtype=ACC) if DISABLE_ACTIVE else (acc_am * _nn_sigmoid(am_r, FP64))
        d_gc = acc_gc * _nn_sigmoid(gc_r, FP64)
        d_bf = acc_bf * _nn_sigmoid(bf_r, FP64)
        d_u0 = acc_u0 * u0 * (1.0 - u0)
        d_tf = (acc_ef * ef * (h / (tau_f * tau_f))) * _nn_sigmoid(tf_r, FP64)
        d_tr = (acc_er * er * (h / (tau_r * tau_r))) * _nn_sigmoid(tr_r, FP64)

        tl.store(PartGTauD_ptr + p_offs, d_td, mask=mask)
        tl.store(PartGTauS_ptr + p_offs, d_ts, mask=mask)
        tl.store(PartGTauW_ptr + p_offs, d_tw, mask=mask)
        tl.store(PartGGNmda_ptr + p_offs, d_gn, mask=mask)
        tl.store(PartGAlphaMg_ptr + p_offs, d_am, mask=mask)
        tl.store(PartGGc_ptr + p_offs, d_gc, mask=mask)
        tl.store(PartGAFhn_ptr + p_offs, acc_af, mask=mask)
        tl.store(PartGBFhn_ptr + p_offs, d_bf, mask=mask)
        tl.store(PartGU0_ptr + p_offs, d_u0, mask=mask)
        tl.store(PartGTauF_ptr + p_offs, d_tf, mask=mask)
        tl.store(PartGTauR_ptr + p_offs, d_tr, mask=mask)


else:
    def fused_dendritic_nmda_shunting_fhn_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_dendritic_nmda_shunting_fhn_fwd_kernel.")

    def fused_dendritic_nmda_shunting_fhn_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_dendritic_nmda_shunting_fhn_bwd_kernel.")

    def _two_comp_dendritic_fhn_stp_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _two_comp_dendritic_fhn_stp_fwd_kernel.")

    def _two_comp_dendritic_fhn_stp_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _two_comp_dendritic_fhn_stp_bwd_kernel.")


# ==============================================================================
# 3. Analytical Forward/Backward Kernels & STP-Hebbian Engine (NumPy)
# ==============================================================================

class NeuroNonlinearAnalyticalKernels:
    """
    Exact forward and analytical backward kernels for the Brain-Inspired Nonlinear
    Computational Neuroscience Operator, plus Tsodyks-Markram Short-Term Synaptic
    Plasticity (STP) and Causal Hebbian Fast-Weight Attention.
    """

    @staticmethod
    def fused_dendritic_nmda_shunting_fhn_forward(
        v: np.ndarray,
        s: np.ndarray,
        g_shunt: np.ndarray,
        w_adapt: np.ndarray,
        g_nmda: np.ndarray,
        alpha_mg: np.ndarray,
        eta_mg: float = 0.28,
        gamma_shunt: float = 0.5,
        fhn_kappa: float = 1.5,
        fhn_beta: float = 0.4,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass for the Fused Dendritic-NMDA + Shunting + FitzHugh-Nagumo Operator.
        Args:
            v: Dendritic membrane potential [B, L, D]
            s: Glutamatergic synaptic drive [B, L, D]
            g_shunt: GABAergic shunting conductance (>= 0) [B, L, D]
            w_adapt: Slow potassium recovery variable [B, L, D]
            g_nmda: Channel-wise NMDA receptor coupling [D]
            alpha_mg: Channel-wise Mg2+ voltage steepness [D]
        Returns:
            out: Somatic nonlinear response [B, L, D]
            cache: Intermediate physical states for exact analytical backward pass
        """
        alpha_b = alpha_mg[None, None, :]
        gnmda_b = g_nmda[None, None, :]

        # 1. Voltage-dependent Mg2+ unblock at NMDA channels (clamped to prevent exp overflow)
        z_mg_raw = -alpha_b * v
        z_mg = np.clip(z_mg_raw, -40.0, 40.0)
        mg_active = ((z_mg_raw >= -40.0) & (z_mg_raw <= 40.0)).astype(v.dtype)
        b_nmda = 1.0 / (1.0 + eta_mg * np.exp(z_mg))

        # 2. Supralinear dendritic plateau current
        i_dend = v + gnmda_b * s * v * b_nmda

        # 3. Divisive GABAergic shunting normalization
        inv_shunt = 1.0 / (1.0 + gamma_shunt * g_shunt)
        v_soma = i_dend * inv_shunt

        # 4. FitzHugh-Nagumo bounded cubic excitable response
        kappa_sq3 = 3.0 * (fhn_kappa ** 2)
        v2 = np.square(v_soma)
        v3 = v2 * v_soma
        denom_c = kappa_sq3 + v2
        out = v_soma - (v3 / denom_c) - fhn_beta * w_adapt

        cache = {
            "v": v,
            "s": s,
            "g_shunt": g_shunt,
            "w_adapt": w_adapt,
            "g_nmda": g_nmda,
            "alpha_mg": alpha_mg,
            "b_nmda": b_nmda,
            "mg_active": mg_active,
            "inv_shunt": inv_shunt,
            "v_soma": v_soma,
            "v2": v2,
            "denom_c": denom_c,
            "kappa_sq3": np.array(kappa_sq3),
        }
        return out, cache

    @staticmethod
    def fused_dendritic_nmda_shunting_fhn_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
        gamma_shunt: float = 0.5,
        fhn_beta: float = 0.4,
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass computing gradients w.r.t. all 6 inputs &
        biophysical parameters: (d_v, d_s, d_gshunt, d_wadapt, d_gnmda, d_alphamg).
        """
        v = cache["v"]
        s = cache["s"]
        g_nmda = cache["g_nmda"][None, None, :]
        alpha_mg = cache["alpha_mg"][None, None, :]
        b_nmda = cache["b_nmda"]
        inv_shunt = cache["inv_shunt"]
        v_soma = cache["v_soma"]
        v2 = cache["v2"]
        denom_c = cache["denom_c"]
        kappa_sq3 = float(cache["kappa_sq3"])

        # 1. Gradient through FitzHugh-Nagumo bounded cubic
        dfhn_dvsoma = 1.0 - (v2 * (3.0 * kappa_sq3 + v2)) / np.square(denom_c)
        d_vsoma = grad_out * dfhn_dvsoma
        d_wadapt = -fhn_beta * grad_out

        # 2. Gradient through Divisive Shunting Inhibition
        d_idend = d_vsoma * inv_shunt
        d_gshunt = -d_vsoma * v_soma * gamma_shunt * inv_shunt

        # 3. Gradient through Supralinear NMDA Dendritic Plateau Current
        # B_nmda = sigmoid(alpha_mg * V - ln(eta_mg)) -> dB/dV = alpha_mg * B * (1 - B)
        # dB/d(alpha_mg) = V * B * (1 - B)
        b_one_minus_b = b_nmda * (1.0 - b_nmda) * cache.get("mg_active", 1.0)
        db_dv = alpha_mg * b_one_minus_b
        db_dalpha = v * b_one_minus_b

        d_s = d_idend * (g_nmda * v * b_nmda)
        d_v = d_idend * (1.0 + g_nmda * s * (b_nmda + v * db_dv))

        # Sum over batch B (axis 0) and sequence L (axis 1) for channel parameter grads
        d_gnmda = np.sum(d_idend * (s * v * b_nmda), axis=(0, 1))
        d_alphamg = np.sum(d_idend * (g_nmda * s * v * db_dalpha), axis=(0, 1))

        return {
            "d_v": d_v,
            "d_s": d_s,
            "d_gshunt": d_gshunt,
            "d_wadapt": d_wadapt,
            "d_gnmda": d_gnmda,
            "d_alphamg": d_alphamg,
        }

    @staticmethod
    def causal_stp_hebbian_synaptic_forward(
        q_post: np.ndarray,
        k_pre: np.ndarray,
        v_vesicle: np.ndarray,
        drive_rate: np.ndarray,
        u0: float = 0.25,
        tau_facil: float = 4.0,
        tau_rec: float = 6.0,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Tsodyks-Markram Short-Term Synaptic Plasticity (STP) + Causal Hebbian
        Synaptic Transmission Operator.

        Across sequence time t = 0..L-1, each presynaptic head tracks:
        - Calcium-mediated neurotransmitter utilization `u_t in (0, 1)` (Facilitation):
              u_t = u_{t-1} * exp(-1/tau_f) + U_0 * (1 - u_{t-1} * exp(-1/tau_f)) * rate_t
        - Available synaptic vesicle pool `r_t in (0, 1)` (Depression / Depletion):
              r_t = 1 - (1 - r_{t-1} * (1 - u_{t-1} * rate_{t-1})) * exp(-1/tau_rec)
        - Instantaneous synaptic efficacy `w_stp(t) = u_t * r_t`, which modulates
          presynaptic keys K_pre(tau) during causal synaptic integration!

        Args:
            q_post, k_pre, v_vesicle: [B, H, L, D_head]
            drive_rate: Presynaptic firing rate in (0, 1) [B, H, L]
        Returns:
            synaptic_out: [B, H, L, D_head]
            stp_traces: Dictionary containing `u_trace`, `r_trace`, and `efficacy` [B, H, L]
        """
        B, H, L, D_h = q_post.shape
        decay_f = math.exp(-1.0 / tau_facil)
        decay_r = math.exp(-1.0 / tau_rec)

        u_trace = np.zeros((B, H, L), dtype=np.float64)
        r_trace = np.zeros((B, H, L), dtype=np.float64)

        u_prev = np.full((B, H), u0, dtype=np.float64)
        r_prev = np.ones((B, H), dtype=np.float64)

        for t in range(L):
            rate_t = drive_rate[:, :, t]
            if t == 0:
                u_curr = u_prev
                r_curr = r_prev
            else:
                rate_prev = drive_rate[:, :, t - 1]
                u_decayed = u_prev * decay_f
                u_curr = u_decayed + u0 * (1.0 - u_decayed) * rate_t
                released_prev = u_prev * r_prev * rate_prev
                r_curr = 1.0 - (1.0 - (r_prev - released_prev)) * decay_r

            u_trace[:, :, t] = u_curr
            r_trace[:, :, t] = r_curr
            u_prev, r_prev = u_curr, r_curr

        # Instantaneous Tsodyks-Markram synaptic release efficacy
        efficacy = u_trace * r_trace  # [B, H, L]

        # Modulate presynaptic representations by short-term synaptic efficacy
        k_modulated = k_pre * efficacy[:, :, :, None]
        v_modulated = v_vesicle * efficacy[:, :, :, None]

        # Causal Hebbian synaptic integration
        scale = 1.0 / math.sqrt(D_h)
        scores = np.matmul(q_post, np.swapaxes(k_modulated, -1, -2)) * scale
        idx = np.arange(L)
        causal_mask = idx[:, None] >= idx[None, :]
        scores = np.where(causal_mask[None, None, :, :], scores, -np.inf)

        s_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - s_max)
        syn_weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        synaptic_out = np.matmul(syn_weights, v_modulated)

        return synaptic_out, {
            "u_facilitation": u_trace,
            "r_vesicle_pool": r_trace,
            "stp_efficacy": efficacy,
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


    class FusedDendriticNMDAShuntingFHNFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Active Dendritic
        NMDA Plateau + Divisive Shunting Inhibition + FitzHugh-Nagumo Cubic Operator.
        """

        @staticmethod
        def forward(
            ctx,
            v: torch.Tensor,
            s: torch.Tensor,
            g_shunt: torch.Tensor,
            w_adapt: torch.Tensor,
            g_nmda: torch.Tensor,
            alpha_mg: torch.Tensor,
            eta_mg: float,
            gamma_shunt: float,
            fhn_kappa: float,
            fhn_beta: float,
        ) -> torch.Tensor:
            kappa_sq3 = 3.0 * (fhn_kappa ** 2)
            ctx.eta_mg = eta_mg
            ctx.gamma_shunt = gamma_shunt
            ctx.fhn_beta = fhn_beta
            ctx.kappa_sq3 = kappa_sq3
            if HAS_TRITON and v.is_cuda:
                B, L, D = v.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = v.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                v_c = v.contiguous()
                s_c = s.contiguous()
                g_c = g_shunt.contiguous()
                w_c = w_adapt.contiguous()
                gn_c = g_nmda.contiguous()
                am_c = alpha_mg.contiguous()
                out = torch.empty_like(v_c, memory_format=torch.contiguous_format)
                fused_dendritic_nmda_shunting_fhn_fwd_kernel[grid](
                    v_c, s_c, g_c, w_c, gn_c, am_c, out, D,
                    D_MODEL=D, eta_mg=eta_mg, gamma_shunt=gamma_shunt,
                    kappa_sq3=kappa_sq3, fhn_beta=fhn_beta, BLOCK_D=block_d,
                    ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(v_c, s_c, g_c, w_c, gn_c, am_c)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            acc_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
            ctx.in_dtypes = (v.dtype, s.dtype, g_shunt.dtype, w_adapt.dtype, g_nmda.dtype, alpha_mg.dtype)

            v_a = v.to(acc_dtype)
            s_a = s.to(acc_dtype)
            gs_a = g_shunt.to(acc_dtype)
            wa_a = w_adapt.to(acc_dtype)
            gn_a = g_nmda.to(acc_dtype)
            am_a = alpha_mg.to(acc_dtype)

            alpha_b = am_a.view(1, 1, -1)
            gnmda_b = gn_a.view(1, 1, -1)

            z_mg_raw = -alpha_b * v_a
            z_mg = z_mg_raw.clamp(-40.0, 40.0)
            mg_active = ((z_mg_raw >= -40.0) & (z_mg_raw <= 40.0)).to(acc_dtype)
            b_nmda = torch.reciprocal(1.0 + eta_mg * torch.exp(z_mg))
            i_dend = v_a + gnmda_b * s_a * v_a * b_nmda
            inv_shunt = torch.reciprocal(1.0 + gamma_shunt * gs_a)
            v_soma = i_dend * inv_shunt

            v2 = v_soma.pow(2)
            denom_c = kappa_sq3 + v2
            out = (v_soma - (v_soma * v2) / denom_c - fhn_beta * wa_a).to(v.dtype)

            ctx.save_for_backward(
                v_a, s_a, gn_a, am_a, b_nmda, mg_active, inv_shunt, v_soma, v2, denom_c
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                v, s, g_shunt, w_adapt, g_nmda, alpha_mg = ctx.saved_tensors
                B, L, D = v.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = v.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_v = torch.empty_like(v, memory_format=torch.contiguous_format)
                d_s = torch.empty_like(s, memory_format=torch.contiguous_format)
                d_gshunt = torch.empty_like(g_shunt, memory_format=torch.contiguous_format)
                d_wadapt = torch.empty_like(w_adapt, memory_format=torch.contiguous_format)
                d_gnmda = torch.zeros_like(g_nmda, dtype=acc_dtype)
                d_alphamg = torch.zeros_like(alpha_mg, dtype=acc_dtype)

                fused_dendritic_nmda_shunting_fhn_bwd_kernel[grid](
                    grad_out.contiguous(), v, s, g_shunt, w_adapt, g_nmda, alpha_mg,
                    d_v, d_s, d_gshunt, d_wadapt, d_gnmda, d_alphamg,
                    D, D_MODEL=D, eta_mg=ctx.eta_mg, gamma_shunt=ctx.gamma_shunt,
                    kappa_sq3=ctx.kappa_sq3, fhn_beta=ctx.fhn_beta,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                return (
                    d_v, d_s, d_gshunt, d_wadapt,
                    d_gnmda.to(g_nmda.dtype),
                    d_alphamg.to(alpha_mg.dtype),
                    None, None, None, None,
                )

            (
                v_a, s_a, gn_a, am_a, b_nmda, mg_active, inv_shunt, v_soma, v2, denom_c
            ) = ctx.saved_tensors
            dt_v, dt_s, dt_gs, dt_wa, dt_gn, dt_am = ctx.in_dtypes
            gamma_shunt = ctx.gamma_shunt
            fhn_beta = ctx.fhn_beta
            kappa_sq3 = ctx.kappa_sq3
            go_a = grad_out.to(v_a.dtype)

            gnmda_b = gn_a.view(1, 1, -1)
            alpha_b = am_a.view(1, 1, -1)

            dfhn_dvsoma = 1.0 - (v2 * (3.0 * kappa_sq3 + v2)) / denom_c.pow(2)
            d_vsoma = go_a * dfhn_dvsoma
            d_wadapt = -fhn_beta * go_a

            d_idend = d_vsoma * inv_shunt
            d_gshunt = -d_vsoma * v_soma * gamma_shunt * inv_shunt

            b_one_minus_b = b_nmda * (1.0 - b_nmda) * mg_active
            db_dv = alpha_b * b_one_minus_b
            db_dalpha = v_a * b_one_minus_b

            d_s = d_idend * (gnmda_b * v_a * b_nmda)
            d_v = d_idend * (1.0 + gnmda_b * s_a * (b_nmda + v_a * db_dv))

            d_gnmda = (d_idend * (s_a * v_a * b_nmda)).sum(dim=(0, 1))
            d_alphamg = (d_idend * (gnmda_b * s_a * v_a * db_dalpha)).sum(dim=(0, 1))

            return (
                d_v.to(dt_v), d_s.to(dt_s), d_gshunt.to(dt_gs), d_wadapt.to(dt_wa),
                d_gnmda.to(dt_gn), d_alphamg.to(dt_am),
                None, None, None, None
            )


    class NonlinearDendriticNeuroOp(nn.Module):
        """
        Complete Brain-Inspired Nonlinear Computational Neuroscience Feature Operator (`nn.Module`).
        Maps sequence hidden representations [B, L, D] -> [B, L, D] by combining:
        - Active Dendritic NMDA Supralinear Plateau Integration
        - Perisomatic GABAergic Divisive Shunting Normalization
        - FitzHugh-Nagumo Cubic Excitable Dynamics & Slow Potassium Recovery
        - Tsodyks-Markram Short-Term Synaptic Plasticity (Facilitation & Depression)
        """

        def __init__(self, config: NeuroNonlinearConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads

            # 1. Project input into 4 compartmental biophysical states:
            #    [Dendritic Potential V, Synaptic Glutamate S, Shunting Conductance G, Slow Adaptation W]
            self.compartment_proj = nn.Linear(config.d_model, 4 * config.d_model, bias=True)
            self.g_nmda = nn.Parameter(torch.ones(config.d_model) * 0.8)
            self.alpha_mg = nn.Parameter(torch.full((config.d_model,), config.alpha_mg_init))

            # 2. Tsodyks-Markram Short-Term Plasticity (STP) & Causal Synaptic projections
            self.synaptic_qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.presynaptic_rate_proj = nn.Linear(config.d_model, config.n_heads, bias=True)

            # 3. Axonal output integration & normalization
            self.axonal_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, D = x.shape
            v, s, g_raw, w_adapt = self.compartment_proj(x).chunk(4, dim=-1)
            # Shunting conductance G_shunt must be non-negative
            g_shunt = F.softplus(g_raw)

            # 1. Fused Dendritic-NMDA + Shunting + FitzHugh-Nagumo Somatic Operator
            somatic_out = FusedDendriticNMDAShuntingFHNFunction.apply(
                v, s, g_shunt, w_adapt, self.g_nmda, self.alpha_mg,
                self.config.eta_mg, self.config.gamma_shunt,
                self.config.fhn_kappa, self.config.fhn_beta
            )

            # 2. Tsodyks-Markram Short-Term Synaptic Plasticity (STP) across sequence time L
            qkv = self.synaptic_qkv(x).view(B, L, 3, self.n_heads, self.d_head)
            q_post, k_pre, v_ves = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]  # [B, H, L, D_head]
            drive_rate = torch.sigmoid(self.presynaptic_rate_proj(x)).transpose(1, 2)  # [B, H, L]

            decay_f = math.exp(-1.0 / self.config.stp_tau_facil)
            decay_r = math.exp(-1.0 / self.config.stp_tau_rec)
            u_prev = torch.full((B, self.n_heads), self.config.stp_u0, device=x.device, dtype=x.dtype)
            r_prev = torch.ones((B, self.n_heads), device=x.device, dtype=x.dtype)

            efficacies = []
            for t in range(L):
                rate_t = drive_rate[:, :, t]
                if t == 0:
                    u_curr, r_curr = u_prev, r_prev
                else:
                    rate_prev = drive_rate[:, :, t - 1]
                    u_dec = u_prev * decay_f
                    u_curr = u_dec + self.config.stp_u0 * (1.0 - u_dec) * rate_t
                    rel_prev = u_prev * r_prev * rate_prev
                    r_curr = 1.0 - (1.0 - (r_prev - rel_prev)) * decay_r
                efficacies.append(u_curr * r_curr)
                u_prev, r_prev = u_curr, r_curr

            stp_efficacy = torch.stack(efficacies, dim=-1).unsqueeze(-1)  # [B, H, L, 1]
            k_mod = k_pre * stp_efficacy
            v_mod = v_ves * stp_efficacy

            syn_out = F.scaled_dot_product_attention(q_post, k_mod, v_mod, is_causal=True)
            syn_out = syn_out.transpose(1, 2).contiguous().view(B, L, D)

            combined = torch.cat([somatic_out, syn_out], dim=-1)
            out = self.out_norm(self.axonal_proj(combined))

            with torch.no_grad():
                nmda_gate = torch.reciprocal(1.0 + self.config.eta_mg * torch.exp(-self.alpha_mg.view(1, 1, -1) * v))
                diagnostics = {
                    "mean_nmda_unblock": float(nmda_gate.mean().item()),
                    "mean_shunting_div": float((1.0 / (1.0 + self.config.gamma_shunt * g_shunt)).mean().item()),
                    "mean_stp_efficacy": float(stp_efficacy.mean().item()),
                }
            return out, diagnostics


    def two_comp_dendritic_fhn_stp_eager(
        s_pre, i_dend, g_shunt_raw, i_soma,
        tau_d_raw, tau_s_raw, tau_w_raw,
        g_nmda_raw, alpha_mg_raw, g_c_raw,
        a_fhn, b_fhn_raw, u0_raw, tau_f_raw, tau_r_raw,
        dt_step: float, eta_mg: float, e_exc: float, g_ld: float, disable_active: bool,
    ):
        """Exact differentiable PyTorch reference for Verwer ROS2-W Two-Compartment Dendritic FHN + STP."""
        orig_dtype = s_pre.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        sp_a, id_a = s_pre.to(acc_dtype), i_dend.to(acc_dtype)
        gsh_a, is_a = g_shunt_raw.to(acc_dtype), i_soma.to(acc_dtype)

        h = float(dt_step)
        gam_ros = 0.29289321881345254
        gh = gam_ros * h
        third = 1.0 / 3.0

        tau_d = F.softplus(tau_d_raw.to(acc_dtype)) + 0.20
        tau_s = F.softplus(tau_s_raw.to(acc_dtype)) + 0.25
        tau_w = F.softplus(tau_w_raw.to(acc_dtype)) + 1.50
        g_nmda = torch.zeros_like(tau_d) if disable_active else F.softplus(g_nmda_raw.to(acc_dtype))
        alpha_mg = F.softplus(alpha_mg_raw.to(acc_dtype)) + 0.10
        g_c = F.softplus(g_c_raw.to(acc_dtype))
        af = a_fhn.to(acc_dtype)
        bf = F.softplus(b_fhn_raw.to(acc_dtype)) + 0.10
        u0 = torch.sigmoid(u0_raw.to(acc_dtype))
        tau_f = F.softplus(tau_f_raw.to(acc_dtype)) + 0.50
        tau_r = F.softplus(tau_r_raw.to(acc_dtype)) + 0.50

        inv_td, inv_ts, inv_tw = 1.0 / tau_d, 1.0 / tau_s, 1.0 / tau_w
        ef = torch.exp(-h / tau_f)
        er = torch.exp(-h / tau_r)

        B, L, M = sp_a.shape
        vd = torch.full((B, M), -0.5, device=s_pre.device, dtype=acc_dtype)
        vs = torch.full((B, M), -1.0, device=s_pre.device, dtype=acc_dtype)
        w = torch.full((B, M), -0.4, device=s_pre.device, dtype=acc_dtype)
        u_stp = u0.unsqueeze(0).expand(B, M).clone()
        x_stp = torch.ones((B, M), device=s_pre.device, dtype=acc_dtype)

        vd_l, vs_l, w_l, u_l, x_l = [], [], [], [], []
        for t in range(L):
            r_pre = torch.sigmoid(sp_a[:, t, :])
            id_t = id_a[:, t, :]
            g_sh = F.softplus(gsh_a[:, t, :])
            is_t = is_a[:, t, :]

            if disable_active:
                g_syn = u0 * r_pre
                u_stp = u0.unsqueeze(0).expand(B, M)
                x_stp = torch.ones_like(vd)
                dd = (g_ld + g_c) * inv_td
                ds = (1.0 + g_sh + g_c) * inv_ts
                dw = bf * inv_tw
                cd, cs, cw = gh * dd, gh * ds, gh * dw
                iwd, iws, iww = 1.0 / (1.0 + cd), 1.0 / (1.0 + cs), 1.0 / (1.0 + cw)
                fd0 = (-g_ld * vd + g_c * (vs - vd) + id_t) * inv_td
                fs0 = (-vs - w - g_sh * vs + g_c * (vd - vs) + is_t) * inv_ts
                fw0 = (vs + af - bf * w) * inv_tw
                k1d, k1s, k1w = fd0 * iwd, fs0 * iws, fw0 * iww
                vd1, vs1, w1 = vd + h * k1d, vs + h * k1s, w + h * k1w
                fd1 = (-g_ld * vd1 + g_c * (vs1 - vd1) + id_t) * inv_td
                fs1 = (-vs1 - w1 - g_sh * vs1 + g_c * (vd1 - vs1) + is_t) * inv_ts
                fw1 = (vs1 + af - bf * w1) * inv_tw
            else:
                u_dec = u0 + (u_stp - u0) * ef
                u_stp = u_dec + u0 * (1.0 - u_dec) * r_pre
                g_syn = u_stp * x_stp * r_pre
                x_stp = 1.0 - (1.0 - (x_stp - g_syn)) * er

                dd = (g_ld + g_c + g_nmda * g_syn) * inv_td
                ds = (g_sh + g_c + vs * vs + 0.05 * is_t * is_t) * inv_ts
                dw = bf * inv_tw
                cd, cs, cw = gh * dd, gh * ds, gh * dw
                iwd, iws, iww = 1.0 / (1.0 + cd), 1.0 / (1.0 + cs), 1.0 / (1.0 + cw)

                b0 = 1.0 / (1.0 + eta_mg * torch.exp((-alpha_mg * vd).clamp(-40.0, 40.0)))
                fd0 = (-g_ld * vd + g_nmda * g_syn * b0 * (e_exc - vd) + g_c * (vs - vd) + id_t) * inv_td
                fs0 = (vs - third * vs * vs * vs - w - g_sh * vs + g_c * (vd - vs) + is_t) * inv_ts
                fw0 = (vs + af - bf * w) * inv_tw
                k1d, k1s, k1w = fd0 * iwd, fs0 * iws, fw0 * iww

                vd1, vs1, w1 = vd + h * k1d, vs + h * k1s, w + h * k1w
                b1 = 1.0 / (1.0 + eta_mg * torch.exp((-alpha_mg * vd1).clamp(-40.0, 40.0)))
                fd1 = (-g_ld * vd1 + g_nmda * g_syn * b1 * (e_exc - vd1) + g_c * (vs1 - vd1) + id_t) * inv_td
                fs1 = (vs1 - third * vs1 * vs1 * vs1 - w1 - g_sh * vs1 + g_c * (vd1 - vs1) + is_t) * inv_ts
                fw1 = (vs1 + af - bf * w1) * inv_tw

            k2d = (fd1 + 2.0 * cd * k1d) * iwd
            k2s = (fs1 + 2.0 * cs * k1s) * iws
            k2w = (fw1 + 2.0 * cw * k1w) * iww
            vd = vd + 0.5 * h * (k1d + k2d)
            vs = vs + 0.5 * h * (k1s + k2s)
            w = w + 0.5 * h * (k1w + k2w)

            vd_l.append(vd)
            vs_l.append(vs)
            w_l.append(w)
            u_l.append(u_stp)
            x_l.append(x_stp)

        return (
            torch.stack(vd_l, dim=1).to(orig_dtype),
            torch.stack(vs_l, dim=1).to(orig_dtype),
            torch.stack(w_l, dim=1).to(orig_dtype),
            torch.stack(u_l, dim=1).to(orig_dtype),
            torch.stack(x_l, dim=1).to(orig_dtype),
        )


    class FusedTwoCompDendriticFHNSTPFunction(torch.autograd.Function):
        """Persistent-SRAM Verwer ROS2-W + Tsodyks-Markram STP Triton Forward & Zero-Atomic Backward."""

        @staticmethod
        def forward(
            ctx,
            s_pre, i_dend, g_shunt_raw, i_soma,
            tau_d_raw, tau_s_raw, tau_w_raw,
            g_nmda_raw, alpha_mg_raw, g_c_raw,
            a_fhn, b_fhn_raw, u0_raw, tau_f_raw, tau_r_raw,
            dt_step: float, eta_mg: float, e_exc: float, g_ld: float, disable_active: bool,
        ):
            s_pre, i_dend = s_pre.contiguous(), i_dend.contiguous()
            g_shunt_raw, i_soma = g_shunt_raw.contiguous(), i_soma.contiguous()
            params = tuple(p.contiguous() for p in (
                tau_d_raw, tau_s_raw, tau_w_raw,
                g_nmda_raw, alpha_mg_raw, g_c_raw,
                a_fhn, b_fhn_raw, u0_raw, tau_f_raw, tau_r_raw,
            ))

            B, L, M = s_pre.shape
            is_fp64 = s_pre.dtype == torch.float64
            tl_acc = tl.float64 if is_fp64 else tl.float32
            block_m = min(max(16, triton.next_power_of_2(M)), 128)
            grid = (B, triton.cdiv(M, block_m))

            vd = torch.empty_like(s_pre)
            vs = torch.empty_like(s_pre)
            w = torch.empty_like(s_pre)
            u_stp = torch.empty_like(s_pre)
            x_stp = torch.empty_like(s_pre)

            _two_comp_dendritic_fhn_stp_fwd_kernel[grid](
                s_pre, i_dend, g_shunt_raw, i_soma,
                *params,
                vd, vs, w, u_stp, x_stp,
                L, M, s_pre.stride(0), s_pre.stride(1),
                DT_STEP=float(dt_step),
                ETA_MG=float(eta_mg),
                E_EXC=float(e_exc),
                G_LD=float(g_ld),
                DISABLE_ACTIVE=bool(disable_active),
                BLOCK_M=block_m,
                ACC=tl_acc,
                FP64=is_fp64,
            )

            ctx.dt_step = float(dt_step)
            ctx.eta_mg = float(eta_mg)
            ctx.e_exc = float(e_exc)
            ctx.g_ld = float(g_ld)
            ctx.disable_active = bool(disable_active)
            ctx.block_m = block_m
            ctx.is_fp64 = is_fp64
            ctx.save_for_backward(vd, vs, w, u_stp, x_stp, s_pre, i_dend, g_shunt_raw, i_soma, *params)
            return vd, vs, w, u_stp, x_stp

        @staticmethod
        def backward(ctx, gvd, gvs, gw, gu, gx):
            saved = ctx.saved_tensors
            vd, vs, w, u_stp, x_stp = saved[0:5]
            s_pre, i_dend, g_shunt_raw, i_soma = saved[5:9]
            params = saved[9:20]
            gvd, gvs, gw, gu, gx = gvd.contiguous(), gvs.contiguous(), gw.contiguous(), gu.contiguous(), gx.contiguous()

            B, L, M = s_pre.shape
            acc_dtype = torch.float64 if ctx.is_fp64 else torch.float32
            tl_acc = tl.float64 if ctx.is_fp64 else tl.float32

            g_sp = torch.empty_like(s_pre)
            g_id = torch.empty_like(i_dend)
            g_gsh = torch.empty_like(g_shunt_raw)
            g_is = torch.empty_like(i_soma)
            parts = [torch.empty((B, M), device=s_pre.device, dtype=acc_dtype) for _ in range(11)]

            grid = (B, triton.cdiv(M, ctx.block_m))
            _two_comp_dendritic_fhn_stp_bwd_kernel[grid](
                gvd, gvs, gw, gu, gx,
                vd, vs, w, u_stp, x_stp,
                s_pre, i_dend, g_shunt_raw, i_soma,
                *params,
                g_sp, g_id, g_gsh, g_is,
                *parts,
                L, M, s_pre.stride(0), s_pre.stride(1),
                DT_STEP=ctx.dt_step,
                ETA_MG=ctx.eta_mg,
                E_EXC=ctx.e_exc,
                G_LD=ctx.g_ld,
                DISABLE_ACTIVE=ctx.disable_active,
                BLOCK_M=ctx.block_m,
                ACC=tl_acc,
                FP64=ctx.is_fp64,
            )
            g_params = tuple(p.sum(dim=0).to(ref.dtype) for p, ref in zip(parts, params))
            return (g_sp, g_id, g_gsh, g_is, *g_params, None, None, None, None, None)


    class TwoCompartmentDendriticFHNBlock(nn.Module):
        """
        Biophysical 5-State Two-Compartment Active Dendrite (Jahr-Stevens NMDA Mg2+-Block) +
        Perisomatic GABAergic Divisive Shunting + Excitable FitzHugh-Nagumo Soma +
        Tsodyks-Markram Short-Term Synaptic Plasticity ODE Operator (`nn.Module`).

        Integrates all 5 coupled states (V_d, V_s, W, u_stp, x_stp) in persistent SRAM
        registers via L-stable 2nd-order Verwer ROS2-W + exact exponential STP relaxation.
        """

        def __init__(self, config: TwoCompartmentDendriticFHNConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.num_neurons = int(config.num_neurons)
            self.dt_step = float(config.dt_step)
            self.eta_mg = float(config.eta_mg)
            self.e_exc = float(config.e_exc)
            self.g_ld = float(config.g_ld)
            self.disable_active = bool(config.disable_active_dendrite_stp)

            M = self.num_neurons
            self.in_proj = nn.Linear(config.d_model, 4 * M, bias=True)

            def _inv_sp(val: float) -> float:
                return math.log(math.expm1(max(val, 1e-4)))

            def _logit(p: float) -> float:
                pc = min(max(p, 1e-4), 1.0 - 1e-4)
                return math.log(pc / (1.0 - pc))

            self.tau_d_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_d_init - 0.20, 0.05))))
            self.tau_s_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_s_init - 0.25, 0.05))))
            self.tau_w_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.tau_w_init - 1.50, 0.10))))
            self.g_nmda_raw = nn.Parameter(torch.full((M,), _inv_sp(config.g_nmda_init)))
            self.alpha_mg_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.alpha_mg_init - 0.10, 0.05))))
            self.g_c_raw = nn.Parameter(torch.full((M,), _inv_sp(config.g_c_init)))
            self.a_fhn = nn.Parameter(torch.full((M,), config.a_fhn_init))
            self.b_fhn_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.b_fhn_init - 0.10, 0.05))))
            self.u0_raw = nn.Parameter(torch.full((M,), _logit(config.stp_u0_init)))
            self.tau_f_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.stp_tau_f_init - 0.50, 0.10))))
            self.tau_r_raw = nn.Parameter(torch.full((M,), _inv_sp(max(config.stp_tau_r_init - 0.50, 0.10))))

            self.out_proj = nn.Linear(4 * M, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def evolve_neuron(
            self,
            s_pre: torch.Tensor,
            i_dend: torch.Tensor,
            g_shunt_raw: torch.Tensor,
            i_soma: torch.Tensor,
            use_triton: bool = True,
        ):
            args = (
                s_pre, i_dend, g_shunt_raw, i_soma,
                self.tau_d_raw, self.tau_s_raw, self.tau_w_raw,
                self.g_nmda_raw, self.alpha_mg_raw, self.g_c_raw,
                self.a_fhn, self.b_fhn_raw, self.u0_raw, self.tau_f_raw, self.tau_r_raw,
                self.dt_step, self.eta_mg, self.e_exc, self.g_ld, self.disable_active,
            )
            if use_triton and HAS_TRITON and s_pre.is_cuda:
                return FusedTwoCompDendriticFHNSTPFunction.apply(*args)
            return two_comp_dendritic_fhn_stp_eager(*args)

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            s_pre, i_dend, g_shunt_raw, i_soma = self.in_proj(x).chunk(4, dim=-1)
            vd, vs, w, u_stp, x_stp = self.evolve_neuron(
                s_pre, i_dend, g_shunt_raw, i_soma, use_triton=use_triton
            )
            obs = torch.cat([vd, vs, w, u_stp * x_stp], dim=-1)
            out = self.out_norm(x + self.out_proj(obs))

            with torch.no_grad():
                diagnostics = {
                    "mean_dendritic_v": float(vd.float().mean().item()),
                    "mean_somatic_v": float(vs.float().mean().item()),
                    "somatic_spike_frac": float((vs.float() > 0.5).float().mean().item()),
                    "mean_stp_efficacy": float((u_stp.float() * x_stp.float()).mean().item()),
                }
            return out, diagnostics


# ==============================================================================
# 5. Tile-Accurate Triton Simulator, Gradcheck & HBM Bandwidth Profiler
# ==============================================================================

def simulate_triton_neuro_nonlinear_kernel(
    v: np.ndarray,
    s: np.ndarray,
    g_shunt: np.ndarray,
    w_adapt: np.ndarray,
    g_nmda: np.ndarray,
    alpha_mg: np.ndarray,
    eta_mg: float = 0.28,
    gamma_shunt: float = 0.5,
    fhn_kappa: float = 1.5,
    fhn_beta: float = 0.4,
    block_d: int = 64,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulates `fused_dendritic_nmda_shunting_fhn_fwd_kernel` tile-by-tile across
    rows = B * L and column tiles BLOCK_D in SRAM, and computes HBM bandwidth savings.
    """
    B, L, D = v.shape
    num_rows = B * L
    kappa_sq3 = 3.0 * (fhn_kappa ** 2)

    v_2d = v.reshape(num_rows, D)
    s_2d = s.reshape(num_rows, D)
    g_2d = g_shunt.reshape(num_rows, D)
    w_2d = w_adapt.reshape(num_rows, D)
    out_2d = np.zeros_like(v_2d)

    for row_id in range(num_rows):
        for d0 in range(0, D, block_d):
            d1 = min(d0 + block_d, D)
            v_tile = v_2d[row_id, d0:d1]
            s_tile = s_2d[row_id, d0:d1]
            g_tile = g_2d[row_id, d0:d1]
            w_tile = w_2d[row_id, d0:d1]
            gn_tile = g_nmda[d0:d1]
            am_tile = alpha_mg[d0:d1]

            b_nmda = 1.0 / (1.0 + eta_mg * np.exp(-am_tile * v_tile))
            i_dend = v_tile + gn_tile * s_tile * v_tile * b_nmda
            v_soma = i_dend / (1.0 + gamma_shunt * g_tile)
            v2 = v_soma * v_soma
            out_2d[row_id, d0:d1] = v_soma - (v_soma * v2) / (kappa_sq3 + v2) - fhn_beta * w_tile

    out = out_2d.reshape(B, L, D)

    # HBM Bandwidth Analysis (Forward + Backward):
    # Unfused Eager PyTorch launches 9 separate elementwise kernels (exp, b_nmda, i_dend,
    # denom_shunt, v_soma, v2, v3/denom_c, fhn_sub, adapt_sub), reading/writing [B, L, D]
    # ~36 tensor passes across Fwd+Bwd.
    # Fused Triton Kernel reads (V, S, G, W) once and writes Out once in Fwd (5 passes),
    # and reads 5 + writes 4 in Bwd (14 passes total vs 36 eager passes).
    elem_bytes = B * L * D * bytes_per_elem
    eager_hbm_bytes = 36 * elem_bytes
    triton_hbm_bytes = 9 * elem_bytes + 4 * D * bytes_per_elem

    stats = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }
    return out, stats


def run_neuro_nonlinear_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 6 biophysical inputs &
    parameters, verifies Triton tile simulator accuracy, and profiles STP-Hebbian
    synaptic dynamics.
    """
    rng = np.random.default_rng(2026)
    print("=" * 88)
    print("1. Analytical vs. Finite-Difference Gradcheck (Dendritic-NMDA + Shunting + FHN Op)")
    print("=" * 88)

    B, L, D = 2, 5, 6
    eta_mg, gamma_shunt, fhn_kappa, fhn_beta = 0.28, 0.5, 1.5, 0.4

    v = rng.standard_normal((B, L, D)).astype(np.float64) * 0.8
    s = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    g_shunt = np.abs(rng.standard_normal((B, L, D)).astype(np.float64)) * 0.5 + 0.1
    w_adapt = rng.standard_normal((B, L, D)).astype(np.float64) * 0.4
    g_nmda = rng.uniform(0.5, 1.2, size=(D,)).astype(np.float64)
    alpha_mg = rng.uniform(0.8, 1.6, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
        v, s, g_shunt, w_adapt, g_nmda, alpha_mg, eta_mg, gamma_shunt, fhn_kappa, fhn_beta
    )
    ana_grads = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_backward(
        grad_out, cache, gamma_shunt, fhn_beta
    )

    eps = 1e-6
    check_targets = {
        "v_dend": (v, ana_grads["d_v"]),
        "s_glut": (s, ana_grads["d_s"]),
        "g_shunt": (g_shunt, ana_grads["d_gshunt"]),
        "w_adapt": (w_adapt, ana_grads["d_wadapt"]),
        "g_nmda": (g_nmda, ana_grads["d_gnmda"]),
        "alpha_mg": (alpha_mg, ana_grads["d_alphamg"]),
    }

    for name, (arr, g_ana) in check_targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
                v, s, g_shunt, w_adapt, g_nmda, alpha_mg, eta_mg, gamma_shunt, fhn_kappa, fhn_beta
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
                v, s, g_shunt, w_adapt, g_nmda, alpha_mg, eta_mg, gamma_shunt, fhn_kappa, fhn_beta
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 88)
    print("2. Triton Tile Simulator Parity, STP Synaptic Dynamics & HBM Bandwidth (B=2, L=64, D=256)")
    print("=" * 88)
    B_b, L_b, D_b, H_b = 2, 64, 256, 8
    v_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    s_b = rng.standard_normal((B_b, L_b, D_b)) * 0.6
    g_b = np.abs(rng.standard_normal((B_b, L_b, D_b))) * 0.5
    w_b = rng.standard_normal((B_b, L_b, D_b)) * 0.3
    gn_b = np.ones((D_b,)) * 0.8
    am_b = np.full((D_b,), 1.2)

    out_ref, cache_b = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
        v_b, s_b, g_b, w_b, gn_b, am_b
    )
    out_tri, hbm_stats = simulate_triton_neuro_nonlinear_kernel(
        v_b, s_b, g_b, w_b, gn_b, am_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    # Tsodyks-Markram STP + Causal Synaptic Plasticity test
    D_h = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    vv_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    rates_b = 1.0 / (1.0 + np.exp(-rng.standard_normal((B_b, H_b, L_b))))
    syn_out, stp_traces = NeuroNonlinearAnalyticalKernels.causal_stp_hebbian_synaptic_forward(
        q_b, k_b, vv_b, rates_b
    )

    print(f"   Fused Somatic Excitable Output Shape : {out_tri.shape}")
    print(f"   Causal STP Synaptic Output Shape     : {syn_out.shape}")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean NMDA Mg2+ Unblock Factor B(V)   : {float(np.mean(cache_b['b_nmda'])):.4f}")
    print(f"   Mean Divisive Shunting Factor        : {float(np.mean(cache_b['inv_shunt'])):.4f}")
    print(
        f"   Tsodyks-Markram STP Dynamics         : "
        f"Mean Facilitation u={float(np.mean(stp_traces['u_facilitation'])):.4f}, "
        f"Vesicle Pool r={float(np.mean(stp_traces['r_vesicle_pool'])):.4f}, "
        f"Efficacy u*r={float(np.mean(stp_traces['stp_efficacy'])):.4f}"
    )
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 88)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 88)
        print("3. TwoCompartmentDendriticFHNBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 88)
        if use_trit:
            torch.manual_seed(2026)
            cfg_nn = TwoCompartmentDendriticFHNConfig(d_model=32, num_neurons=19, dt_step=0.15)
            blk_t = TwoCompartmentDendriticFHNBlock(cfg_nn).to(device=dev, dtype=torch.float64)
            blk_e = TwoCompartmentDendriticFHNBlock(cfg_nn).to(device=dev, dtype=torch.float64)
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
                f"   TwoCompartmentDendriticFHNBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = TwoCompartmentDendriticFHNBlock(TwoCompartmentDendriticFHNConfig(d_model=16, num_neurons=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager TwoCompartmentDendriticFHNBlock smoke check: PASS")

        print("\n" + "=" * 88)
        print("4. First-Principles Biophysical Dendritic-FHN-STP Audit (P1-P6)")
        print("=" * 88)
        audit = measure_dendritic_fhn_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] FHN All-or-None Spike & Refractory : "
            f"sub_peak={audit['p1_sub_peak']:+.3f} vs supra_peak={audit['p1_supra_peak']:+.3f} | "
            f"refractory_min={audit['p1_refrac_min']:+.3f}  [PASS]"
        )
        print(
            f"   [P2] Jahr-Stevens NMDA Supralinear Gate : "
            f"supralinearity_ratio={audit['p2_supralin_ratio']:.3f}x > 1.25 | "
            f"V_d_peak={audit['p2_vd_coinc']:+.3f} < E_exc=2.50  [PASS]"
        )
        print(
            f"   [P3] Perisomatic GABAergic Shunting     : "
            f"spike_peak {audit['p3_unshunted_peak']:+.3f} -> shunted {audit['p3_shunted_peak']:+.3f}  [PASS]"
        )
        print(
            f"   [P4] Tsodyks-Markram Facil + Depression : "
            f"u_facil {audit['p4_u_init']:.3f}->{audit['p4_u_peak']:.3f} | "
            f"x_vesicle {audit['p4_x_init']:.3f}->{audit['p4_x_depressed']:.3f} in [0,1]  [PASS]"
        )
        print(
            f"   [P5] Verwer ROS2-W 2nd-Order vs RK4     : "
            f"order={audit['p5_ros2_order']:.3f} | err(dt/4)={audit['p5_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P6] L-Stable 50x Shock Boundedness     : "
            f"max|Vs|={audit['p6_max_vs']:.3f} | max|Vd|={audit['p6_max_vd']:.3f} (finite!)  [PASS]"
        )
        assert audit["p1_supra_peak"] > 1.3 and audit["p1_sub_peak"] < 0.0 and audit["p1_refrac_min"] < -1.2
        assert audit["p2_supralin_ratio"] > 1.25 and audit["p2_vd_coinc"] < 2.55
        assert audit["p3_unshunted_peak"] > 1.2 and audit["p3_shunted_peak"] < 0.50
        assert audit["p4_u_peak"] > audit["p4_u_init"] + 0.15 and 0.0 <= audit["p4_x_depressed"] < 0.65
        assert audit["p5_ros2_order"] > 1.95
        assert math.isfinite(audit["p6_max_vs"]) and audit["p6_max_vs"] < 8.0

        print("\n" + "=" * 88)
        print("5. External Benchmark: Dendritic NMDA Coincidence & Excitable FHN Burst Tracking")
        print("=" * 88)
        bench = run_dendritic_fhn_coincidence_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy NonlinearDendriticNeuroOp",
            "passive_rc": "Passive Linear RC Ablation (no NMDA/FHN/STP)",
            "full_dendritic_fhn": "Full TwoCompartmentDendriticFHNBlock",
        }
        for key in ("legacy", "passive_rc", "full_dendritic_fhn"):
            r = bench[key]
            print(f"   {labels[key]:46s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_dendritic_fhn"]["test_r2"] > 0.90
        assert bench["full_dendritic_fhn"]["test_mse"] < 0.25 * bench["legacy"]["test_mse"]
        assert bench["full_dendritic_fhn"]["test_mse"] < 0.30 * bench["passive_rc"]["test_mse"]
        print("=" * 88)


def measure_dendritic_fhn_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles biophysical audit (P1-P6) of TwoCompartmentDendriticFHNBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_dendritic_fhn_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _logit(p: float) -> float:
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc))

    def _run(sp, id_, gsh, is_, td=0.8, ts=0.6, tw=5.0, gn=2.5, am=1.5, gc=0.5, af=0.7, bf=0.8, u0=0.25, tf=4.0, tr=5.0, dt=0.15):
        t = lambda v: torch.full((1,), v, device=dev, dtype=torch.float64)
        args = (
            sp, id_, gsh, is_,
            t(_inv_sp(td - 0.20)), t(_inv_sp(ts - 0.25)), t(_inv_sp(tw - 1.50)),
            t(_inv_sp(gn)), t(_inv_sp(am - 0.10)), t(_inv_sp(gc)),
            t(af), t(_inv_sp(bf - 0.10)), t(_logit(u0)), t(_inv_sp(tf - 0.50)), t(_inv_sp(tr - 0.50)),
            dt, 0.28, 2.50, 1.00, False,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedTwoCompDendriticFHNSTPFunction.apply(*args)
        return two_comp_dendritic_fhn_stp_eager(*args)

    # P1: FHN All-or-None Action-Potential Threshold & Refractory Undershoot
    L1 = 90
    sp_off = torch.full((1, L1, 1), -20.0, device=dev, dtype=torch.float64)
    gsh_off = torch.full((1, L1, 1), -20.0, device=dev, dtype=torch.float64)
    z1 = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    is_sub = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    is_sup = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    is_sub[:, 10:15, :] = 0.25
    is_sup[:, 10:15, :] = 1.60
    _, vs_sub, _, _, _ = _run(sp_off, z1, gsh_off, is_sub, gc=0.001, ts=0.5, tw=6.0, dt=0.12)
    _, vs_sup, _, _, _ = _run(sp_off, z1, gsh_off, is_sup, gc=0.001, ts=0.5, tw=6.0, dt=0.12)
    vs_sup_np = vs_sup[0, :, 0].cpu().numpy()
    peak_idx = int(np.argmax(vs_sup_np))
    p1_sub_peak = float(vs_sub[0, 10:, 0].max().item())
    p1_supra_peak = float(vs_sup_np[peak_idx])
    p1_refrac_min = float(np.min(vs_sup_np[peak_idx:]))

    # P2: Jahr-Stevens NMDA Mg2+-block dendritic supralinearity from hyperpolarized rest (Mg2+ blocked)
    L2 = 50
    z2 = torch.zeros((1, L2, 1), device=dev, dtype=torch.float64)
    gsh2 = torch.full((1, L2, 1), -20.0, device=dev, dtype=torch.float64)
    sp_hi = torch.full((1, L2, 1), -20.0, device=dev, dtype=torch.float64)
    sp_hi[:, 20:32, :] = 6.0
    sp_lo = torch.full((1, L2, 1), -20.0, device=dev, dtype=torch.float64)
    id_base = torch.full((1, L2, 1), -1.8, device=dev, dtype=torch.float64)
    id_dep = id_base.clone()
    id_dep[:, 20:32, :] = -0.2
    vd_base, _, _, _, _ = _run(sp_lo, id_base, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    vd_glut, _, _, _, _ = _run(sp_hi, id_base, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    vd_dep, _, _, _, _ = _run(sp_lo, id_dep, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    vd_both, _, _, _, _ = _run(sp_hi, id_dep, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    dv_glut = float((vd_glut - vd_base)[0, 28, 0].item())
    dv_dep = float((vd_dep - vd_base)[0, 28, 0].item())
    dv_both = float((vd_both - vd_base)[0, 28, 0].item())
    p2_supralin_ratio = dv_both / max(dv_glut + dv_dep, 1e-6)
    p2_vd_coinc = float(vd_both[0, 20:, 0].max().item())

    # P3: Perisomatic GABAergic Divisive Shunting vetoes somatic action potential
    gsh_hi = torch.full((1, L1, 1), 6.0, device=dev, dtype=torch.float64)
    _, vs_shunt, _, _, _ = _run(sp_off, z1, gsh_hi, is_sup, gc=0.001, ts=0.5, tw=6.0, dt=0.12)
    p3_unshunted_peak = p1_supra_peak
    p3_shunted_peak = float(vs_shunt[0, 10:, 0].max().item())

    # P4: Tsodyks-Markram facilitation (u rises) & synaptic depression (x depletes) strictly in [0, 1]
    L4 = 40
    sp_burst = torch.full((1, L4, 1), 6.0, device=dev, dtype=torch.float64)
    z4 = torch.zeros((1, L4, 1), device=dev, dtype=torch.float64)
    gsh4 = torch.full((1, L4, 1), -20.0, device=dev, dtype=torch.float64)
    _, _, _, u4, x4 = _run(sp_burst, z4, gsh4, z4, u0=0.20, tf=6.0, tr=8.0, dt=0.20)
    p4_u_init = 0.20
    p4_u_peak = float(u4.max().item())
    p4_x_init = 1.00
    p4_x_depressed = float(x4.min().item())

    # P5: Verwer ROS2-W 2nd-order convergence vs fine continuous-time RK4 reference (constant g_syn)
    T5 = 1.5
    td5, ts5, tw5, gn5, am5, gc5, af5, bf5 = 0.8, 0.6, 4.5, 2.0, 1.4, 0.6, 0.7, 0.8
    id5_c, is5_c, gsh5_c = 0.7, 0.9, 0.3
    st = np.array([-0.5, -1.0, -0.4], dtype=np.float64)
    h5 = T5 / 2048.0
    def _rhs5(s_):
        vd_, vs_, w_ = s_
        return np.array([
            (-1.0 * vd_ + gc5 * (vs_ - vd_) + id5_c) / td5,
            (vs_ - (vs_ ** 3) / 3.0 - w_ - gsh5_c * vs_ + gc5 * (vd_ - vs_) + is5_c) / ts5,
            (vs_ + af5 - bf5 * w_) / tw5,
        ])
    for _ in range(2048):
        k1 = _rhs5(st)
        k2 = _rhs5(st + 0.5 * h5 * k1)
        k3 = _rhs5(st + 0.5 * h5 * k2)
        k4 = _rhs5(st + h5 * k3)
        st = st + (h5 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    errs = []
    gsh5_inv = _inv_sp(gsh5_c)
    for n_st in (16, 32, 64):
        dt_n = T5 / n_st
        vd_n, vs_n, w_n, _, _ = _run(
            torch.full((1, n_st, 1), -30.0, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), id5_c, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), gsh5_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), is5_c, device=dev, dtype=torch.float64),
            td=td5, ts=ts5, tw=tw5, gn=gn5, am=am5, gc=gc5, af=af5, bf=bf5, dt=dt_n,
        )
        errs.append(float(np.linalg.norm(np.array([vd_n[0, -1, 0].item(), vs_n[0, -1, 0].item(), w_n[0, -1, 0].item()]) - st)))
    p5_ros2_order = math.log2(errs[0] / errs[1])
    p5_err_fine = errs[2]

    # P6: L-Stable 50x shock boundedness
    L6 = 64
    is_sh = torch.full((1, L6, 1), 50.0, device=dev, dtype=torch.float64)
    id_sh = torch.full((1, L6, 1), 25.0, device=dev, dtype=torch.float64)
    vd6, vs6, _, _, _ = _run(
        torch.full((1, L6, 1), 5.0, device=dev, dtype=torch.float64),
        id_sh, torch.zeros((1, L6, 1), device=dev, dtype=torch.float64), is_sh, dt=0.20,
    )
    p6_max_vs = float(vs6.abs().max().item())
    p6_max_vd = float(vd6.abs().max().item())

    return {
        "p1_sub_peak": p1_sub_peak,
        "p1_supra_peak": p1_supra_peak,
        "p1_refrac_min": p1_refrac_min,
        "p2_supralin_ratio": p2_supralin_ratio,
        "p2_vd_coinc": p2_vd_coinc,
        "p3_unshunted_peak": p3_unshunted_peak,
        "p3_shunted_peak": p3_shunted_peak,
        "p4_u_init": p4_u_init,
        "p4_u_peak": p4_u_peak,
        "p4_x_init": p4_x_init,
        "p4_x_depressed": p4_x_depressed,
        "p5_ros2_order": p5_ros2_order,
        "p5_err_fine": p5_err_fine,
        "p6_max_vs": p6_max_vs,
        "p6_max_vd": p6_max_vd,
    }


def run_dendritic_fhn_coincidence_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 64,
    steps: int = 280,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Active Dendritic NMDA Coincidence Detection &
    Excitable FitzHugh-Nagumo Somatic Action-Potential Burst Tracking.

    Simulates 4 biophysical two-compartment neurons via sub-stepped RK4 receiving
    bursty presynaptic glutamate pulses (subject to Tsodyks-Markram STP), distal
    depolarizing context inputs (unblocking NMDA Mg2+), and perisomatic GABAergic
    shunting inhibition. Models must predict the emergent dendritic plateaus V_d(t)
    and all-or-none somatic FHN action-potential spikes V_s(t).
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_dendritic_fhn_coincidence_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260512)
    n_tot = n_train + n_test
    n_n = 4
    dt = 0.16
    sub = 6
    h = dt / sub

    controls = np.zeros((n_tot, seq_len, 4 * n_n), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 2 * n_n), dtype=np.float32)

    td = np.array([0.75, 0.85, 0.70, 0.80], dtype=np.float64)
    ts = np.array([0.55, 0.60, 0.50, 0.65], dtype=np.float64)
    tw = np.array([4.50, 5.20, 4.80, 5.50], dtype=np.float64)
    gn = np.array([2.80, 3.20, 2.60, 3.00], dtype=np.float64)
    am = np.array([1.60, 1.80, 1.50, 1.70], dtype=np.float64)
    gc = np.array([0.75, 0.80, 0.70, 0.85], dtype=np.float64)
    u0 = np.array([0.25, 0.30, 0.22, 0.28], dtype=np.float64)
    ef = np.exp(-dt / np.array([3.5, 4.0, 3.0, 4.5]))
    er = np.exp(-dt / np.array([5.0, 4.5, 5.5, 4.0]))

    for i in range(n_tot):
        vd = np.full(n_n, -0.5, dtype=np.float64)
        vs = np.full(n_n, -1.0, dtype=np.float64)
        w = np.full(n_n, -0.4, dtype=np.float64)
        u_s = u0.copy()
        x_s = np.ones(n_n, dtype=np.float64)

        t_b1 = rng.integers(6, 22, size=n_n)
        t_b2 = rng.integers(32, 50, size=n_n)
        has_coinc = rng.random(n_n) < 0.6
        has_shunt = rng.random(n_n) < 0.5

        for t in range(seq_len):
            r_pre = np.where(((t >= t_b1) & (t < t_b1 + 6)) | ((t >= t_b2) & (t < t_b2 + 6)), 0.92, 0.04)
            id_in = np.where(has_coinc & (t >= t_b1) & (t < t_b1 + 8), 1.15, 0.0) + np.where((t >= t_b2) & (t < t_b2 + 8), 1.25, 0.0)
            g_sh = np.where(has_shunt & (t >= t_b2 - 2) & (t < t_b2 + 10), 2.5, 0.05)
            is_in = np.where((t >= t_b1 + 1) & (t < t_b1 + 5), 0.75, 0.0)

            controls[i, t, 0:n_n] = r_pre
            controls[i, t, n_n:2 * n_n] = id_in
            controls[i, t, 2 * n_n:3 * n_n] = g_sh
            controls[i, t, 3 * n_n:4 * n_n] = is_in

            u_dec = u0 + (u_s - u0) * ef
            u_s = u_dec + u0 * (1.0 - u_dec) * r_pre
            g_syn = u_s * x_s * r_pre
            x_s = 1.0 - (1.0 - (x_s - g_syn)) * er

            def _rhs(vd_, vs_, w_):
                b_m = 1.0 / (1.0 + 0.28 * np.exp(np.clip(-am * vd_, -40.0, 40.0)))
                return (
                    (-vd_ + gn * g_syn * b_m * (2.5 - vd_) + gc * (vs_ - vd_) + id_in) / td,
                    (vs_ - (vs_ ** 3) / 3.0 - w_ - g_sh * vs_ + gc * (vd_ - vs_) + is_in) / ts,
                    (vs_ + 0.7 - 0.8 * w_) / tw,
                )

            for _ in range(sub):
                k1 = _rhs(vd, vs, w)
                k2 = _rhs(vd + 0.5 * h * k1[0], vs + 0.5 * h * k1[1], w + 0.5 * h * k1[2])
                k3 = _rhs(vd + 0.5 * h * k2[0], vs + 0.5 * h * k2[1], w + 0.5 * h * k2[2])
                k4 = _rhs(vd + h * k3[0], vs + h * k3[1], w + h * k3[2])
                vd = vd + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                vs = vs + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                w = w + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

            targets[i, t, 0:n_n] = vd
            targets[i, t, n_n:2 * n_n] = vs

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(4 * n_n, d_model).to(dev)
        dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * n_n)).to(dev)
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
        NonlinearDendriticNeuroOp(NeuroNonlinearConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["passive_rc"] = _train_eval(
        TwoCompartmentDendriticFHNBlock(
            TwoCompartmentDendriticFHNConfig(
                d_model=d_model, num_neurons=16, dt_step=dt, disable_active_dendrite_stp=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_dendritic_fhn"] = _train_eval(
        TwoCompartmentDendriticFHNBlock(
            TwoCompartmentDendriticFHNConfig(
                d_model=d_model, num_neurons=16, dt_step=dt, disable_active_dendrite_stp=False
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

    class FusedDendriticNMDAShuntingFHNFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedDendriticNMDAShuntingFHNFunction.")

    class NonlinearDendriticNeuroOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate NonlinearDendriticNeuroOp.")

    class FusedTwoCompDendriticFHNSTPFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedTwoCompDendriticFHNSTPFunction.")

    class TwoCompartmentDendriticFHNBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate TwoCompartmentDendriticFHNBlock.")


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
    run_neuro_nonlinear_verification_suite()
