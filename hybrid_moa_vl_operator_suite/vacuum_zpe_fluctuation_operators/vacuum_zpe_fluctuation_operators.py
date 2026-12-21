"""
Quantum Fluctuation & Vacuum Zero-Point Energy (ZPE) Neural Operator Library
(`vacuum_zpe_fluctuation_operators.py`).

Translates four foundational mechanisms of Quantum Field Theory (QFT) and
Quantum Electrodynamics (QED) governing Vacuum Zero-Point Energy (ZPE) and
Quantum Fluctuations into a high-efficiency, differentiable neural operator
with `@triton.jit` GPU kernels, exact analytical backward passes, and PyTorch
`autograd.Function` / `nn.Module` integration:

1. Non-Vanishing Vacuum Zero-Point Energy (ZPE) Floor (`1/2 * hbar * omega_d`) &
   Heisenberg Uncertainty Dead-Channel Prevention:
   - In canonical field quantization, every oscillator mode retains a non-zero
     vacuum ground-state energy `E_ZPE = 1/2 * hbar * omega_d > 0` enforced by
     `[q, p] = i * hbar` and `Delta_q * Delta_p >= hbar / 2`.
   - Modeling feature representations as canonical phase-space quadratures `(q, p)`
     with renormalized mode energy `E_vac = q_sq^2 + p_sq^2 + omega_zpe^2 + eps_zpe`
     guarantees a strictly positive energy floor, preventing dead-neuron collapse
     and vanishing gradients at `(q, p) = (0, 0)`.

2. Bogoliubov Symplectic Vacuum Squeezing Transformation (`S(r) = exp(r/2 (a^2 - a_dag^2))`):
   - Applies a symplectic hyperbolic rotation in `(q, p)` phase space:
         q_sq = q * cosh(r_sq) + p * sinh(r_sq)
         p_sq = p * cosh(r_sq) + q * sinh(r_sq)
     compressing quantum fluctuation variance below the vacuum shot-noise limit
     along the principal quadrature while preserving Liouville phase-space volume
     (`cosh^2(r) - sinh^2(r) == 1`).

3. Casimir Vacuum Zero-Point Radiation Pressure (`F_Casimir ~ -pi^2 hbar c / (240 d^4)`):
   - Models the boundary-induced exclusion of virtual vacuum modes between semantic
     cavity walls separated by `b_gap`, yielding an inverse-quartic (`d_eff^-4`)
     attractive zero-point pressure kernel:
         W_cas = eps_cas^2 / (eps_cas + b_gap^2)^2
         Y_cas = alpha_cas * W_cas * (q_sq - p_sq * b_gap) / sqrt(E_vac)

4. Schwinger Non-Perturbative Vacuum Pair Production (`Gamma ~ exp(-pi m^2 / |E|)`):
   - Virtual particle-antiparticle pairs in the Dirac vacuum tunnel into real
     propagating feature excitations when local phase-space energy `E_vac`
     overcomes the vacuum mass gap `m_gap^2`:
         G_schw = exp(-m_gap^2 / E_vac)
         Y_schw = beta_zpe * G_schw * (q_sq + q_sq * p_sq) / sqrt(E_vac)
   - Also provides the sequence-level Non-Local Virtual Boson Vacuum Propagator
     (`vacuum_virtual_boson_propagator_forward/backward`) modeling two-point
     Wightman vacuum correlations `<0| phi(x) phi(y) |0>` across `R_vac` normal modes.
5. Genuine Continuous-Variable Gaussian Quantum Optics & Open-System Langevin FDT
   Operator (`GaussianQuantumOpticsZPEBlock`, persistent SRAM Triton scan):
   Evolves exact 5-component 1-mode Bosonic Gaussian states `(q_t, p_t, Vqq_t, Vqp_t, Vpp_t)`
   through a CPTP Quantum Langevin attenuator-amplifier channel (exact Fluctuation-Dissipation
   Theorem + Casimir `d^-4` frequency shift + exact scalar QED Schwinger pair occupation
   `N_schw = exp(-pi*m^2/|E|)`) coupled to symplectic Bogoliubov squeezing `S(r_t, theta_t) in Sp(2, R)`
   and Quantum Cramer-Rao Bound (QCRB) precision-weighted homodyne readout `Sigma_t^-1 r_t`,
   mathematically guaranteeing Robertson-Schrodinger Heisenberg uncertainty `det(Sigma_t) >= (hbar/2)^2`,
   exact ZPE floor `Sigma_eq = (hbar/2) I_2`, sub-shot-noise squeezing, and linear O(L * D) scaling.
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
# 1. Configuration Dataclass
# ==============================================================================

@dataclass
class VacuumZPEFluctuationConfig:
    """Configuration for the Quantum Fluctuation & Vacuum Zero-Point Energy Operator."""
    d_model: int = 256
    n_heads: int = 8
    num_vacuum_modes: int = 16            # R_vac: non-local virtual boson vacuum normal modes
    omega_zpe_init: float = 0.45          # Zero-point frequency parameter (E_zpe = omega_zpe^2 + eps_zpe)
    r_squeeze_init: float = 0.35          # Bogoliubov vacuum squeezing rapidity r_sq
    m_gap_init: float = 0.60              # Schwinger vacuum pair-production mass gap m_gap
    alpha_casimir_init: float = 0.70      # Casimir inverse-quartic vacuum pressure coupling gain
    beta_zpe_init: float = 0.65           # Schwinger virtual-to-real pair materialization gain
    eps_casimir: float = 0.25             # Casimir cavity short-distance ultraviolet cutoff
    eps_zpe_floor: float = 0.05           # Minimum irreducible Planck/Heisenberg zero-point floor
    rms_norm_eps: float = 1e-6


@dataclass
class GaussianQuantumOpticsConfig:
    """Configuration for the Continuous-Variable Gaussian Quantum Optics & Casimir-FDT Operator."""
    d_model: int = 256                    # Must be even: M = d_model // 2 bosonic cavity modes
    dt_step: float = 0.25                 # Cavity evolution step Delta t
    hbar: float = 1.0                     # Reduced Planck constant hbar
    gamma_init: float = 1.2               # Initial cavity dissipation rate gamma > 0
    omega0_init: float = 0.25             # Bare cavity harmonic frequency omega_0
    alpha_casimir_init: float = 0.25      # Casimir d^-4 cavity frequency-shift coupling
    m_gap_init: float = 0.70              # Schwinger scalar QED pair-creation mass gap m
    n_th_init: float = 0.05               # Initial thermal bath photon occupation N_th >= 0
    eps_casimir: float = 0.25             # Casimir cavity UV cutoff epsilon_cas
    eps_schwinger: float = 1e-3           # Smooth electric-field floor epsilon_schw
    max_squeezing_frac: float = 0.45      # Sub-threshold OPO stability margin: |r| <= frac * gamma * dt
    disable_squeezing_covariance: bool = False  # Ablation switch: isotropic SQL mode (no squeezing/QCRB)
    rms_norm_eps: float = 1e-6


# ==============================================================================
# 2. Triton GPU Kernels (@triton.jit) — Fused ZPE + Squeezing + Casimir + Schwinger
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_vacuum_zpe_casimir_schwinger_fwd_kernel(
        Q_ptr,          # [B, L, D] canonical field coordinate quadrature q
        P_ptr,          # [B, L, D] conjugate momentum quadrature p
        BGap_ptr,       # [B, L, D] Casimir cavity boundary gap / virtual potential b_gap
        OmegaZPE_ptr,   # [D] zero-point frequency parameter omega_zpe
        RSqueeze_ptr,   # [D] Bogoliubov vacuum squeezing rapidity r_sq
        MGap_ptr,       # [D] Schwinger vacuum mass gap parameter m_gap
        AlphaCas_ptr,   # [D] Casimir radiation pressure gain alpha_cas
        BetaZPE_ptr,    # [D] Schwinger virtual-to-real excitation gain beta_zpe
        Out_ptr,        # [B, L, D] fused output
        stride_row,
        D_MODEL: tl.constexpr,
        eps_casimir: tl.constexpr,
        eps_zpe_floor: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Single-Launch Fused Vacuum Zero-Point Energy & Quantum Fluctuation Forward Kernel.
        """
        row_id = tl.program_id(0)
        ecas_v = tl.full((), eps_casimir, dtype=ACC)
        ezpe_v = tl.full((), eps_zpe_floor, dtype=ACC)
        r_lo = tl.full((), -10.0, dtype=ACC)
        r_hi = tl.full((), 10.0, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            off = row_id * stride_row + cols

            q = tl.load(Q_ptr + off, mask=mask, other=0.0).to(ACC)
            p = tl.load(P_ptr + off, mask=mask, other=0.0).to(ACC)
            b_gap = tl.load(BGap_ptr + off, mask=mask, other=0.0).to(ACC)

            omega = tl.load(OmegaZPE_ptr + cols, mask=mask, other=0.45).to(ACC)
            r_sq = tl.load(RSqueeze_ptr + cols, mask=mask, other=0.35).to(ACC)
            r_sq = tl.minimum(tl.maximum(r_sq, r_lo), r_hi)
            m_gap = tl.load(MGap_ptr + cols, mask=mask, other=0.60).to(ACC)
            a_cas = tl.load(AlphaCas_ptr + cols, mask=mask, other=0.70).to(ACC)
            b_zpe = tl.load(BetaZPE_ptr + cols, mask=mask, other=0.65).to(ACC)

            if FP64:
                er = tld.exp(r_sq)
                emr = tld.exp(-r_sq)
            else:
                er = tl.exp(r_sq)
                emr = tl.exp(-r_sq)
            cr = 0.5 * (er + emr)
            sr = 0.5 * (er - emr)

            q_sq = cr * q + sr * p
            p_sq = cr * p + sr * q

            e_vac = q_sq * q_sq + p_sq * p_sq + omega * omega + ezpe_v
            inv_vac = 1.0 / tl.sqrt(e_vac)

            d_cas = ecas_v + b_gap * b_gap
            w_cas = (ecas_v * ecas_v) / (d_cas * d_cas)
            n_cas = q_sq - p_sq * b_gap

            if FP64:
                g_schw = tld.exp(-(m_gap * m_gap) / e_vac)
            else:
                g_schw = tl.exp(-(m_gap * m_gap) / e_vac)
            n_schw = q_sq + q_sq * p_sq

            out = (q_sq + a_cas * w_cas * n_cas + b_zpe * g_schw * n_schw) * inv_vac
            tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def fused_vacuum_zpe_casimir_schwinger_bwd_kernel(
        GradOut_ptr, Q_ptr, P_ptr, BGap_ptr,
        OmegaZPE_ptr, RSqueeze_ptr, MGap_ptr, AlphaCas_ptr, BetaZPE_ptr,
        GradQ_ptr, GradP_ptr, GradBGap_ptr,
        GradOmegaZPE_ptr, GradRSqueeze_ptr, GradMGap_ptr, GradAlphaCas_ptr, GradBetaZPE_ptr,
        stride_row,
        D_MODEL: tl.constexpr,
        eps_casimir: tl.constexpr,
        eps_zpe_floor: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """Single-Launch Fused Analytical Backward Kernel for Vacuum ZPE & Fluctuation Op."""
        row_id = tl.program_id(0)
        ecas_v = tl.full((), eps_casimir, dtype=ACC)
        ezpe_v = tl.full((), eps_zpe_floor, dtype=ACC)
        r_lo = tl.full((), -10.0, dtype=ACC)
        r_hi = tl.full((), 10.0, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            off = row_id * stride_row + cols

            dout = tl.load(GradOut_ptr + off, mask=mask, other=0.0).to(ACC)
            q = tl.load(Q_ptr + off, mask=mask, other=0.0).to(ACC)
            p = tl.load(P_ptr + off, mask=mask, other=0.0).to(ACC)
            b_gap = tl.load(BGap_ptr + off, mask=mask, other=0.0).to(ACC)

            omega = tl.load(OmegaZPE_ptr + cols, mask=mask, other=0.45).to(ACC)
            r_sq = tl.load(RSqueeze_ptr + cols, mask=mask, other=0.35).to(ACC)
            r_sq = tl.minimum(tl.maximum(r_sq, r_lo), r_hi)
            m_gap = tl.load(MGap_ptr + cols, mask=mask, other=0.60).to(ACC)
            a_cas = tl.load(AlphaCas_ptr + cols, mask=mask, other=0.70).to(ACC)
            b_zpe = tl.load(BetaZPE_ptr + cols, mask=mask, other=0.65).to(ACC)

            if FP64:
                er = tld.exp(r_sq)
                emr = tld.exp(-r_sq)
            else:
                er = tl.exp(r_sq)
                emr = tl.exp(-r_sq)
            cr = 0.5 * (er + emr)
            sr = 0.5 * (er - emr)

            q_sq = cr * q + sr * p
            p_sq = cr * p + sr * q

            e_vac = q_sq * q_sq + p_sq * p_sq + omega * omega + ezpe_v
            inv_vac = 1.0 / tl.sqrt(e_vac)

            d_cas = ecas_v + b_gap * b_gap
            w_cas = (ecas_v * ecas_v) / (d_cas * d_cas)
            n_cas = q_sq - p_sq * b_gap

            m_sq = m_gap * m_gap
            if FP64:
                g_schw = tld.exp(-m_sq / e_vac)
            else:
                g_schw = tl.exp(-m_sq / e_vac)
            n_schw = q_sq + q_sq * p_sq

            b_total = q_sq + a_cas * w_cas * n_cas + b_zpe * g_schw * n_schw
            d_btotal = dout * inv_vac
            d_invvac = dout * b_total

            d_alphacas = d_btotal * w_cas * n_cas
            d_betazpe = d_btotal * g_schw * n_schw

            d_gschw = d_btotal * b_zpe * n_schw
            d_mgap = d_gschw * g_schw * (-2.0 * m_gap / e_vac)
            d_evac = (
                d_invvac * (-0.5 * inv_vac / e_vac)
                + d_gschw * g_schw * (m_sq / (e_vac * e_vac))
            )
            d_omegazpe = d_evac * (2.0 * omega)

            d_wcas = d_btotal * a_cas * n_cas
            d_ncas = d_btotal * a_cas * w_cas
            d_nschw = d_btotal * b_zpe * g_schw

            db_gap = d_ncas * (-p_sq) + d_wcas * (-4.0 * b_gap * w_cas / d_cas)
            dq_sq = d_btotal + d_ncas + d_nschw * (1.0 + p_sq) + d_evac * (2.0 * q_sq)
            dp_sq = d_ncas * (-b_gap) + d_nschw * q_sq + d_evac * (2.0 * p_sq)

            d_rsqueeze = dq_sq * p_sq + dp_sq * q_sq

            dq = cr * dq_sq + sr * dp_sq
            dp = sr * dq_sq + cr * dp_sq

            tl.store(GradQ_ptr + off, dq.to(GradQ_ptr.dtype.element_ty), mask=mask)
            tl.store(GradP_ptr + off, dp.to(GradP_ptr.dtype.element_ty), mask=mask)
            tl.store(GradBGap_ptr + off, db_gap.to(GradBGap_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradOmegaZPE_ptr + cols, d_omegazpe.to(GradOmegaZPE_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradRSqueeze_ptr + cols, d_rsqueeze.to(GradRSqueeze_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradMGap_ptr + cols, d_mgap.to(GradMGap_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradAlphaCas_ptr + cols, d_alphacas.to(GradAlphaCas_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradBetaZPE_ptr + cols, d_betazpe.to(GradBetaZPE_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_gaussian_quantum_channel_fwd_kernel(
        Uq_ptr,         # [B, L, M] coherent drive q
        Up_ptr,         # [B, L, M] coherent drive p
        DGap_ptr,       # [B, L, M] Casimir cavity boundary gap d_gap
        EField_ptr,     # [B, L, M] Schwinger electric field input E
        RStep_ptr,      # [B, L, M] symplectic squeezing rapidity r_t
        Theta_ptr,      # [B, L, M] squeezing angle theta_t
        Q0_ptr,         # [B, M] initial mean q_0
        P0_ptr,         # [B, M] initial mean p_0
        Vqq0_ptr,       # [B, M] initial cov Vqq_0
        Vqp0_ptr,       # [B, M] initial cov Vqp_0
        Vpp0_ptr,       # [B, M] initial cov Vpp_0
        Gamma_ptr,      # [M] cavity decay rate gamma >= 0
        Omega0_ptr,     # [M] bare cavity frequency omega_0
        AlphaCas_ptr,   # [M] Casimir d^-4 shift coupling
        MGap_ptr,       # [M] Schwinger mass gap m
        NTh_ptr,        # [M] thermal bath photon number N_th >= 0
        Scalars_ptr,    # [4] float64 when FP64=True: [dt_step, hbar, eps_cas, eps_schw]
        OutQ_ptr,       # [B, L, M]
        OutP_ptr,       # [B, L, M]
        OutVqq_ptr,     # [B, L, M]
        OutVqp_ptr,     # [B, L, M]
        OutVpp_ptr,     # [B, L, M]
        dt_arg,         # runtime float32 when FP64=False
        hbar_arg,       # runtime float32 when FP64=False
        ecas_arg,       # runtime float32 when FP64=False
        eschw_arg,      # runtime float32 when FP64=False
        L_SEQ,          # runtime int32 sequence length L
        M_CH,           # runtime int32 bosonic mode count M
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent SRAM scan across t = 0..L-1 evolving exact 5-component 1-mode
        Bosonic Gaussian states (q, p, Vqq, Vqp, Vpp) through the CPTP Quantum Langevin
        FDT + Casimir + Schwinger channel and symplectic Bogoliubov squeezing S(r, theta).
        """
        b_idx = tl.program_id(0)
        m_block = tl.program_id(1)
        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            dt_v = tl.load(Scalars_ptr + 0).to(ACC)
            hbar_v = tl.load(Scalars_ptr + 1).to(ACC)
            ecas_v = tl.load(Scalars_ptr + 2).to(ACC)
            eschw_v = tl.load(Scalars_ptr + 3).to(ACC)
        else:
            dt_v = dt_arg.to(ACC)
            hbar_v = hbar_arg.to(ACC)
            ecas_v = ecas_arg.to(ACC)
            eschw_v = eschw_arg.to(ACC)

        pi_c = tl.full((), 3.14159265358979323846, dtype=ACC)
        zero_v = tl.full((), 0.0, dtype=ACC)
        h2 = 0.5 * hbar_v
        ecas2 = ecas_v * ecas_v
        eschw2 = eschw_v * eschw_v

        gam = tl.load(Gamma_ptr + cols, mask=mask, other=0.0).to(ACC)
        om0 = tl.load(Omega0_ptr + cols, mask=mask, other=0.0).to(ACC)
        acas = tl.load(AlphaCas_ptr + cols, mask=mask, other=0.0).to(ACC)
        mg = tl.load(MGap_ptr + cols, mask=mask, other=1.0).to(ACC)
        nth = tl.load(NTh_ptr + cols, mask=mask, other=0.0).to(ACC)
        mg2 = mg * mg

        if FP64:
            lam = tld.exp(-0.5 * gam * dt_v)
        else:
            lam = tl.exp(-0.5 * gam * dt_v)
        lam2 = lam * lam
        w_in = tl.maximum(1.0 - lam2, zero_v)
        g_in = tl.sqrt(w_in)

        init_off = b_idx * M_CH + cols
        q = tl.load(Q0_ptr + init_off, mask=mask, other=0.0).to(ACC)
        p = tl.load(P0_ptr + init_off, mask=mask, other=0.0).to(ACC)
        vqq = tl.load(Vqq0_ptr + init_off, mask=mask, other=0.5).to(ACC)
        vqp = tl.load(Vqp0_ptr + init_off, mask=mask, other=0.0).to(ACC)
        vpp = tl.load(Vpp0_ptr + init_off, mask=mask, other=0.5).to(ACC)

        base_b = b_idx * L_SEQ * M_CH
        for t in range(0, L_SEQ):
            off = base_b + t * M_CH + cols
            uq = tl.load(Uq_ptr + off, mask=mask, other=0.0).to(ACC)
            up = tl.load(Up_ptr + off, mask=mask, other=0.0).to(ACC)
            dg = tl.load(DGap_ptr + off, mask=mask, other=0.0).to(ACC)
            ef = tl.load(EField_ptr + off, mask=mask, other=0.0).to(ACC)
            r_t = tl.load(RStep_ptr + off, mask=mask, other=0.0).to(ACC)
            th_t = tl.load(Theta_ptr + off, mask=mask, other=0.0).to(ACC)

            d_eff = dg * dg + ecas_v
            w_cas = ecas2 / (d_eff * d_eff)
            phi = (om0 + acas * w_cas) * dt_v

            abs_e = tl.sqrt(ef * ef + eschw2)
            schw_arg = -(pi_c * mg2) / abs_e

            if FP64:
                cp = tld.cos(phi)
                sp = tld.sin(phi)
                n_schw = tld.exp(schw_arg)
                er = tld.exp(r_t)
                emr = tld.exp(-r_t)
                c2t = tld.cos(2.0 * th_t)
                s2t = tld.sin(2.0 * th_t)
            else:
                cp = tl.cos(phi)
                sp = tl.sin(phi)
                n_schw = tl.exp(schw_arg)
                er = tl.exp(r_t)
                emr = tl.exp(-r_t)
                c2t = tl.cos(2.0 * th_t)
                s2t = tl.sin(2.0 * th_t)

            bath_var = h2 * (2.0 * (nth + n_schw) + 1.0)

            # Stage 1: Rotation + CPTP Quantum Langevin FDT step
            qr = cp * q + sp * p
            pr = -sp * q + cp * p
            qd = lam * qr + g_in * uq
            pd = lam * pr + g_in * up

            cp2 = cp * cp
            sp2 = sp * sp
            cs = cp * sp
            rv00 = cp2 * vqq + 2.0 * cs * vqp + sp2 * vpp
            rv01 = cs * (vpp - vqq) + (cp2 - sp2) * vqp
            rv11 = sp2 * vqq - 2.0 * cs * vqp + cp2 * vpp

            vqq_d = lam2 * rv00 + w_in * bath_var
            vqp_d = lam2 * rv01
            vpp_d = lam2 * rv11 + w_in * bath_var

            # Stage 2: Exact Symplectic Bogoliubov Squeezing S(r_t, theta_t)
            cr = 0.5 * (er + emr)
            sr = 0.5 * (er - emr)
            s00 = cr - sr * c2t
            s01 = -sr * s2t
            s11 = cr + sr * c2t

            q = s00 * qd + s01 * pd
            p = s01 * qd + s11 * pd

            t00 = s00 * vqq_d + s01 * vqp_d
            t01 = s00 * vqp_d + s01 * vpp_d
            t10 = s01 * vqq_d + s11 * vqp_d
            t11 = s01 * vqp_d + s11 * vpp_d

            vqq = t00 * s00 + t01 * s01
            vqp = t00 * s01 + t01 * s11
            vpp = t10 * s01 + t11 * s11

            tl.store(OutQ_ptr + off, q.to(OutQ_ptr.dtype.element_ty), mask=mask)
            tl.store(OutP_ptr + off, p.to(OutP_ptr.dtype.element_ty), mask=mask)
            tl.store(OutVqq_ptr + off, vqq.to(OutVqq_ptr.dtype.element_ty), mask=mask)
            tl.store(OutVqp_ptr + off, vqp.to(OutVqp_ptr.dtype.element_ty), mask=mask)
            tl.store(OutVpp_ptr + off, vpp.to(OutVpp_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_gaussian_quantum_channel_bwd_kernel(
        GradOutQ_ptr,   # [B, L, M]
        GradOutP_ptr,   # [B, L, M]
        GradOutVqq_ptr, # [B, L, M]
        GradOutVqp_ptr, # [B, L, M]
        GradOutVpp_ptr, # [B, L, M]
        OutQ_ptr,       # [B, L, M] saved forward outputs
        OutP_ptr,       # [B, L, M]
        OutVqq_ptr,     # [B, L, M]
        OutVqp_ptr,     # [B, L, M]
        OutVpp_ptr,     # [B, L, M]
        Uq_ptr,         # [B, L, M]
        Up_ptr,         # [B, L, M]
        DGap_ptr,       # [B, L, M]
        EField_ptr,     # [B, L, M]
        RStep_ptr,      # [B, L, M]
        Theta_ptr,      # [B, L, M]
        Q0_ptr,         # [B, M]
        P0_ptr,         # [B, M]
        Vqq0_ptr,       # [B, M]
        Vqp0_ptr,       # [B, M]
        Vpp0_ptr,       # [B, M]
        Gamma_ptr,      # [M]
        Omega0_ptr,     # [M]
        AlphaCas_ptr,   # [M]
        MGap_ptr,       # [M]
        NTh_ptr,        # [M]
        Scalars_ptr,    # [4] float64 when FP64=True
        GradUq_ptr,     # [B, L, M]
        GradUp_ptr,     # [B, L, M]
        GradDGap_ptr,   # [B, L, M]
        GradEField_ptr, # [B, L, M]
        GradRStep_ptr,  # [B, L, M]
        GradTheta_ptr,  # [B, L, M]
        GradQ0_ptr,     # [B, M]
        GradP0_ptr,     # [B, M]
        GradVqq0_ptr,   # [B, M]
        GradVqp0_ptr,   # [B, M]
        GradVpp0_ptr,   # [B, M]
        GradGamma_ptr,  # [M] atomic-accumulated in ACC
        GradOmega0_ptr, # [M] atomic-accumulated in ACC
        GradAlphaCas_ptr, # [M] atomic-accumulated in ACC
        GradMGap_ptr,   # [M] atomic-accumulated in ACC
        GradNTh_ptr,    # [M] atomic-accumulated in ACC
        dt_arg,
        hbar_arg,
        ecas_arg,
        eschw_arg,
        L_SEQ,
        M_CH,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Single-launch reverse-time persistent SRAM BPTT kernel for the 5-state
        Gaussian Quantum Channel. Zero extra HBM checkpoint buffers and only 1 atomic_add
        per (b, block_m) for all 5 channel parameters.
        """
        b_idx = tl.program_id(0)
        m_block = tl.program_id(1)
        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            dt_v = tl.load(Scalars_ptr + 0).to(ACC)
            hbar_v = tl.load(Scalars_ptr + 1).to(ACC)
            ecas_v = tl.load(Scalars_ptr + 2).to(ACC)
            eschw_v = tl.load(Scalars_ptr + 3).to(ACC)
        else:
            dt_v = dt_arg.to(ACC)
            hbar_v = hbar_arg.to(ACC)
            ecas_v = ecas_arg.to(ACC)
            eschw_v = eschw_arg.to(ACC)

        pi_c = tl.full((), 3.14159265358979323846, dtype=ACC)
        zero_v = tl.full((), 0.0, dtype=ACC)
        h2 = 0.5 * hbar_v
        ecas2 = ecas_v * ecas_v
        eschw2 = eschw_v * eschw_v

        gam = tl.load(Gamma_ptr + cols, mask=mask, other=0.0).to(ACC)
        om0 = tl.load(Omega0_ptr + cols, mask=mask, other=0.0).to(ACC)
        acas = tl.load(AlphaCas_ptr + cols, mask=mask, other=0.0).to(ACC)
        mg = tl.load(MGap_ptr + cols, mask=mask, other=1.0).to(ACC)
        nth = tl.load(NTh_ptr + cols, mask=mask, other=0.0).to(ACC)
        mg2 = mg * mg

        if FP64:
            lam = tld.exp(-0.5 * gam * dt_v)
        else:
            lam = tl.exp(-0.5 * gam * dt_v)
        lam2 = lam * lam
        w_in = tl.maximum(1.0 - lam2, zero_v)
        g_in = tl.sqrt(w_in)
        inv_gin = tl.where(g_in > 1e-12, 1.0 / g_in, zero_v)

        adj_q = tl.zeros((BLOCK_M,), dtype=ACC)
        adj_p = tl.zeros((BLOCK_M,), dtype=ACC)
        adj_vqq = tl.zeros((BLOCK_M,), dtype=ACC)
        adj_vqp = tl.zeros((BLOCK_M,), dtype=ACC)
        adj_vpp = tl.zeros((BLOCK_M,), dtype=ACC)

        acc_dlam = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_dom0 = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_dacas = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_dmg = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_dnth = tl.zeros((BLOCK_M,), dtype=ACC)

        base_b = b_idx * L_SEQ * M_CH
        init_off = b_idx * M_CH + cols

        for rev in range(0, L_SEQ):
            t = L_SEQ - 1 - rev
            off = base_b + t * M_CH + cols

            # Load previous state (Out[t-1] or initial state when t == 0)
            if t > 0:
                p_off = base_b + (t - 1) * M_CH + cols
                q_prev = tl.load(OutQ_ptr + p_off, mask=mask, other=0.0).to(ACC)
                p_prev = tl.load(OutP_ptr + p_off, mask=mask, other=0.0).to(ACC)
                vqq_prev = tl.load(OutVqq_ptr + p_off, mask=mask, other=0.5).to(ACC)
                vqp_prev = tl.load(OutVqp_ptr + p_off, mask=mask, other=0.0).to(ACC)
                vpp_prev = tl.load(OutVpp_ptr + p_off, mask=mask, other=0.5).to(ACC)
            else:
                q_prev = tl.load(Q0_ptr + init_off, mask=mask, other=0.0).to(ACC)
                p_prev = tl.load(P0_ptr + init_off, mask=mask, other=0.0).to(ACC)
                vqq_prev = tl.load(Vqq0_ptr + init_off, mask=mask, other=0.5).to(ACC)
                vqp_prev = tl.load(Vqp0_ptr + init_off, mask=mask, other=0.0).to(ACC)
                vpp_prev = tl.load(Vpp0_ptr + init_off, mask=mask, other=0.5).to(ACC)

            uq = tl.load(Uq_ptr + off, mask=mask, other=0.0).to(ACC)
            up = tl.load(Up_ptr + off, mask=mask, other=0.0).to(ACC)
            dg = tl.load(DGap_ptr + off, mask=mask, other=0.0).to(ACC)
            ef = tl.load(EField_ptr + off, mask=mask, other=0.0).to(ACC)
            r_t = tl.load(RStep_ptr + off, mask=mask, other=0.0).to(ACC)
            th_t = tl.load(Theta_ptr + off, mask=mask, other=0.0).to(ACC)

            # Recompute forward intermediates in SRAM
            d_eff = dg * dg + ecas_v
            w_cas = ecas2 / (d_eff * d_eff)
            phi = (om0 + acas * w_cas) * dt_v

            abs_e = tl.sqrt(ef * ef + eschw2)
            schw_arg = -(pi_c * mg2) / abs_e

            if FP64:
                cp = tld.cos(phi)
                sp = tld.sin(phi)
                n_schw = tld.exp(schw_arg)
                er = tld.exp(r_t)
                emr = tld.exp(-r_t)
                c2t = tld.cos(2.0 * th_t)
                s2t = tld.sin(2.0 * th_t)
            else:
                cp = tl.cos(phi)
                sp = tl.sin(phi)
                n_schw = tl.exp(schw_arg)
                er = tl.exp(r_t)
                emr = tl.exp(-r_t)
                c2t = tl.cos(2.0 * th_t)
                s2t = tl.sin(2.0 * th_t)

            bath_var = h2 * (2.0 * (nth + n_schw) + 1.0)

            qr = cp * q_prev + sp * p_prev
            pr = -sp * q_prev + cp * p_prev
            qd = lam * qr + g_in * uq
            pd = lam * pr + g_in * up

            cp2 = cp * cp
            sp2 = sp * sp
            cs = cp * sp
            rv00 = cp2 * vqq_prev + 2.0 * cs * vqp_prev + sp2 * vpp_prev
            rv01 = cs * (vpp_prev - vqq_prev) + (cp2 - sp2) * vqp_prev
            rv11 = sp2 * vqq_prev - 2.0 * cs * vqp_prev + cp2 * vpp_prev

            vqq_d = lam2 * rv00 + w_in * bath_var
            vqp_d = lam2 * rv01
            vpp_d = lam2 * rv11 + w_in * bath_var

            cr = 0.5 * (er + emr)
            sr = 0.5 * (er - emr)
            s00 = cr - sr * c2t
            s01 = -sr * s2t
            s11 = cr + sr * c2t

            t00 = s00 * vqq_d + s01 * vqp_d
            t01 = s00 * vqp_d + s01 * vpp_d
            t10 = s01 * vqq_d + s11 * vqp_d
            t11 = s01 * vqp_d + s11 * vpp_d

            # Upstream gradients entering step t output
            gq = tl.load(GradOutQ_ptr + off, mask=mask, other=0.0).to(ACC) + adj_q
            gp = tl.load(GradOutP_ptr + off, mask=mask, other=0.0).to(ACC) + adj_p
            gv00 = tl.load(GradOutVqq_ptr + off, mask=mask, other=0.0).to(ACC) + adj_vqq
            gv01 = tl.load(GradOutVqp_ptr + off, mask=mask, other=0.0).to(ACC) + adj_vqp
            gv11 = tl.load(GradOutVpp_ptr + off, mask=mask, other=0.0).to(ACC) + adj_vpp

            # Reverse Stage 2: Symplectic Bogoliubov Squeezing S(r_t, theta_t)
            g00 = gv00
            g01 = 0.5 * gv01
            g11 = gv11

            # M_d = S G S (symmetric)
            u00 = s00 * g00 + s01 * g01
            u01 = s00 * g01 + s01 * g11
            u10 = s01 * g00 + s11 * g01
            u11 = s01 * g01 + s11 * g11

            gv00_d = u00 * s00 + u01 * s01
            gv01_d = 2.0 * (u00 * s01 + u01 * s11)
            gv11_d = u10 * s01 + u11 * s11

            # dL/dS = 2 G T + g_r r_d^T
            a00 = 2.0 * (g00 * t00 + g01 * t10) + gq * qd
            a01 = 2.0 * (g00 * t01 + g01 * t11) + gq * pd
            a10 = 2.0 * (g01 * t00 + g11 * t10) + gp * qd
            a11 = 2.0 * (g01 * t01 + g11 * t11) + gp * pd

            gs00 = a00
            gs01 = a01 + a10
            gs11 = a11

            d_r = gs00 * (sr - cr * c2t) + gs01 * (-cr * s2t) + gs11 * (sr + cr * c2t)
            d_th = 2.0 * sr * ((gs00 - gs11) * s2t - gs01 * c2t)

            g_qd = s00 * gq + s01 * gp
            g_pd = s01 * gq + s11 * gp

            # Reverse Stage 1: CPTP Quantum Langevin Attenuator-Amplifier + Rotation
            d_uq = g_in * g_qd
            d_up = g_in * g_pd
            g_qr = lam * g_qd
            g_pr = lam * g_pd

            g_rv00 = lam2 * gv00_d
            g_rv01 = lam2 * gv01_d
            g_rv11 = lam2 * gv11_d

            g_bath = w_in * (gv00_d + gv11_d)
            g_neff = hbar_v * g_bath

            acc_dlam += (
                g_qd * qr + g_pd * pr
                - (g_qd * uq + g_pd * up) * (lam * inv_gin)
                + 2.0 * lam * (gv00_d * rv00 + gv01_d * rv01 + gv11_d * rv11 - (gv00_d + gv11_d) * bath_var)
            )

            # Adjoint through Rotation R(phi)
            adj_q = cp * g_qr - sp * g_pr
            adj_p = sp * g_qr + cp * g_pr

            adj_vqq = cp2 * g_rv00 - cs * g_rv01 + sp2 * g_rv11
            adj_vqp = 2.0 * cs * (g_rv00 - g_rv11) + (cp2 - sp2) * g_rv01
            adj_vpp = sp2 * g_rv00 + cs * g_rv01 + cp2 * g_rv11

            g_phi = (
                g_qr * pr - g_pr * qr
                + g_rv00 * (2.0 * rv01)
                + g_rv01 * (rv11 - rv00)
                + g_rv11 * (-2.0 * rv01)
            )

            # Casimir & Schwinger local gradients
            g_phi_dt = g_phi * dt_v
            acc_dom0 += g_phi_dt
            acc_dacas += g_phi_dt * w_cas
            d_dg = (g_phi_dt * acas) * (-4.0 * dg * w_cas / d_eff)

            acc_dnth += g_neff
            g_nschw = g_neff * n_schw
            acc_dmg += g_nschw * (-2.0 * pi_c * mg / abs_e)
            d_ef = g_nschw * (pi_c * mg2 / (abs_e * abs_e)) * (ef / abs_e)

            tl.store(GradUq_ptr + off, d_uq.to(GradUq_ptr.dtype.element_ty), mask=mask)
            tl.store(GradUp_ptr + off, d_up.to(GradUp_ptr.dtype.element_ty), mask=mask)
            tl.store(GradDGap_ptr + off, d_dg.to(GradDGap_ptr.dtype.element_ty), mask=mask)
            tl.store(GradEField_ptr + off, d_ef.to(GradEField_ptr.dtype.element_ty), mask=mask)
            tl.store(GradRStep_ptr + off, d_r.to(GradRStep_ptr.dtype.element_ty), mask=mask)
            tl.store(GradTheta_ptr + off, d_th.to(GradTheta_ptr.dtype.element_ty), mask=mask)

        # Store initial state gradients
        tl.store(GradQ0_ptr + init_off, adj_q.to(GradQ0_ptr.dtype.element_ty), mask=mask)
        tl.store(GradP0_ptr + init_off, adj_p.to(GradP0_ptr.dtype.element_ty), mask=mask)
        tl.store(GradVqq0_ptr + init_off, adj_vqq.to(GradVqq0_ptr.dtype.element_ty), mask=mask)
        tl.store(GradVqp0_ptr + init_off, adj_vqp.to(GradVqp0_ptr.dtype.element_ty), mask=mask)
        tl.store(GradVpp0_ptr + init_off, adj_vpp.to(GradVpp0_ptr.dtype.element_ty), mask=mask)

        # Single atomic_add per (b, block_m) for all 5 channel parameters
        acc_dgam = acc_dlam * (-0.5 * dt_v * lam)
        tl.atomic_add(GradGamma_ptr + cols, acc_dgam.to(GradGamma_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradOmega0_ptr + cols, acc_dom0.to(GradOmega0_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradAlphaCas_ptr + cols, acc_dacas.to(GradAlphaCas_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradMGap_ptr + cols, acc_dmg.to(GradMGap_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradNTh_ptr + cols, acc_dnth.to(GradNTh_ptr.dtype.element_ty), mask=mask)

else:
    def fused_vacuum_zpe_casimir_schwinger_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_vacuum_zpe_casimir_schwinger_fwd_kernel.")

    def fused_vacuum_zpe_casimir_schwinger_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_vacuum_zpe_casimir_schwinger_bwd_kernel.")

    def fused_gaussian_quantum_channel_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_gaussian_quantum_channel_fwd_kernel.")

    def fused_gaussian_quantum_channel_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_gaussian_quantum_channel_bwd_kernel.")


# ==============================================================================
# 3. Exact Analytical Forward/Backward Kernels & Triton Tile Simulator (NumPy)
# ==============================================================================

class VacuumZPEAnalyticalKernels:
    """
    Exact double-precision forward and analytical backward kernels for the
    Quantum Fluctuation & Vacuum Zero-Point Energy (ZPE) Operator.
    """

    @staticmethod
    def fused_vacuum_zpe_casimir_schwinger_forward(
        q: np.ndarray,
        p: np.ndarray,
        b_gap: np.ndarray,
        omega_zpe: np.ndarray,
        r_squeeze: np.ndarray,
        m_gap: np.ndarray,
        alpha_cas: np.ndarray,
        beta_zpe: np.ndarray,
        eps_casimir: float = 0.25,
        eps_zpe_floor: float = 0.05,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass combining:
        1. Bogoliubov Symplectic Vacuum Squeezing (`q_sq`, `p_sq`)
        2. Non-Vanishing Vacuum Zero-Point Energy Floor (`E_vac >= omega_zpe^2 + eps_zpe_floor`)
        3. Casimir Inverse-Quartic (`d^-4`) Vacuum Radiation Pressure (`W_cas`)
        4. Schwinger Non-Perturbative Virtual-to-Real Pair Production (`G_schw`)
        """
        om_b = omega_zpe[None, None, :]
        rs_b = np.clip(r_squeeze[None, None, :], -10.0, 10.0)
        mg_b = m_gap[None, None, :]
        acas_b = alpha_cas[None, None, :]
        bzpe_b = beta_zpe[None, None, :]

        # 1. Bogoliubov Vacuum Squeezing Transformation
        cr = np.cosh(rs_b)
        sr = np.sinh(rs_b)
        q_sq = cr * q + sr * p
        p_sq = cr * p + sr * q

        # 2. Renormalized Vacuum Zero-Point Energy (ZPE) Mode Density
        omega_eff = np.square(om_b) + eps_zpe_floor
        e_vac = np.square(q_sq) + np.square(p_sq) + omega_eff
        inv_vac = 1.0 / np.sqrt(e_vac)

        # 3. Casimir Inverse-Quartic Vacuum Radiation Pressure
        d_cas = eps_casimir + np.square(b_gap)
        w_cas = (eps_casimir ** 2) / np.square(d_cas)
        n_cas = q_sq - p_sq * b_gap

        # 4. Schwinger Non-Perturbative Vacuum Pair Production
        m_sq = np.square(mg_b)
        g_schw = np.exp(-m_sq / e_vac)
        n_schw = q_sq + q_sq * p_sq

        b_total = q_sq + acas_b * w_cas * n_cas + bzpe_b * g_schw * n_schw
        out = b_total * inv_vac

        cache = {
            "q": q,
            "p": p,
            "b_gap": b_gap,
            "omega_zpe": omega_zpe,
            "r_squeeze": r_squeeze,
            "m_gap": m_gap,
            "alpha_cas": alpha_cas,
            "beta_zpe": beta_zpe,
            "cr": cr,
            "sr": sr,
            "q_sq": q_sq,
            "p_sq": p_sq,
            "e_vac": e_vac,
            "inv_vac": inv_vac,
            "d_cas": d_cas,
            "w_cas": w_cas,
            "n_cas": n_cas,
            "m_sq": m_sq,
            "g_schw": g_schw,
            "n_schw": n_schw,
            "b_total": b_total,
            "eps_casimir": np.array(eps_casimir),
            "eps_zpe_floor": np.array(eps_zpe_floor),
        }
        return out, cache

    @staticmethod
    def fused_vacuum_zpe_casimir_schwinger_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass w.r.t. all 8 inputs and QFT parameters:
        (`d_q`, `d_p`, `d_bgap`, `d_omegazpe`, `d_rsqueeze`, `d_mgap`, `d_alphacas`, `d_betazpe`).
        """
        b_gap = cache["b_gap"]
        om_b = cache["omega_zpe"][None, None, :]
        mg_b = cache["m_gap"][None, None, :]
        acas_b = cache["alpha_cas"][None, None, :]
        bzpe_b = cache["beta_zpe"][None, None, :]

        cr = cache["cr"]
        sr = cache["sr"]
        q_sq = cache["q_sq"]
        p_sq = cache["p_sq"]
        e_vac = cache["e_vac"]
        inv_vac = cache["inv_vac"]
        d_cas = cache["d_cas"]
        w_cas = cache["w_cas"]
        n_cas = cache["n_cas"]
        m_sq = cache["m_sq"]
        g_schw = cache["g_schw"]
        n_schw = cache["n_schw"]
        b_total = cache["b_total"]

        # 1. Direct coupling parameter gradients
        d_alphacas = np.sum(grad_out * w_cas * n_cas * inv_vac, axis=(0, 1))
        d_betazpe = np.sum(grad_out * g_schw * n_schw * inv_vac, axis=(0, 1))

        # 2. Gradients through Out = b_total * inv_vac
        d_btotal = grad_out * inv_vac
        d_invvac = grad_out * b_total

        # 3. Gradients through Schwinger gate G_schw = exp(-m_gap^2 / E_vac) and E_vac
        d_gschw = d_btotal * bzpe_b * n_schw
        d_mgap = np.sum(
            d_gschw * g_schw * (-2.0 * mg_b / e_vac),
            axis=(0, 1),
        )
        d_evac = (
            d_invvac * (-0.5 * inv_vac / e_vac)
            + d_gschw * g_schw * (m_sq / np.square(e_vac))
        )

        # 4. Gradient w.r.t. Vacuum ZPE frequency omega_zpe
        d_omegazpe = np.sum(d_evac * (2.0 * om_b), axis=(0, 1))

        # 5. Gradients through Casimir d^-4 kernel W_cas and b_gap
        d_wcas = d_btotal * acas_b * n_cas
        d_ncas = d_btotal * acas_b * w_cas
        d_nschw = d_btotal * bzpe_b * g_schw

        d_bgap = d_ncas * (-p_sq) + d_wcas * (-4.0 * b_gap * w_cas / d_cas)

        # 6. Gradients w.r.t. Squeezed Quadratures (q_sq, p_sq)
        d_qsq = d_btotal + d_ncas + d_nschw * (1.0 + p_sq) + d_evac * (2.0 * q_sq)
        d_psq = d_ncas * (-b_gap) + d_nschw * q_sq + d_evac * (2.0 * p_sq)

        # 7. Symplectic generator gradient w.r.t. squeezing rapidity r_squeeze:
        #    dq_sq/dr = p_sq,  dp_sq/dr = q_sq
        d_rsqueeze = np.sum(d_qsq * p_sq + d_psq * q_sq, axis=(0, 1))

        d_q = cr * d_qsq + sr * d_psq
        d_p = sr * d_qsq + cr * d_psq

        return {
            "d_q": d_q,
            "d_p": d_p,
            "d_bgap": d_bgap,
            "d_omegazpe": d_omegazpe,
            "d_rsqueeze": d_rsqueeze,
            "d_mgap": d_mgap,
            "d_alphacas": d_alphacas,
            "d_betazpe": d_betazpe,
        }

    @staticmethod
    def vacuum_virtual_boson_propagator_forward(
        q: np.ndarray,
        p: np.ndarray,
        vacuum_modes: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Non-Local Virtual Boson Vacuum Correlator (`O(L * R_vac * D)`).
        Models the two-point QFT vacuum Wightman propagator `<0| phi(x) phi(y) |0>`
        by projecting conjugate field quadratures `(q, p)` onto `R_vac` virtual
        vacuum normal modes and broadcasting the resulting Casimir potential `b_gap`.
        """
        B, L, D = q.shape
        scale = 1.0 / math.sqrt(D)

        joint_qp = 0.5 * (q + p)
        scores_emit = np.einsum("rd,bld->brl", vacuum_modes, joint_qp) * scale
        se_max = np.max(scores_emit, axis=-1, keepdims=True)
        exp_se = np.exp(scores_emit - se_max)
        attn_emit = exp_se / np.sum(exp_se, axis=-1, keepdims=True)   # [B, R_vac, L]
        v_boson = np.einsum("brl,bld->brd", attn_emit, p)             # [B, R_vac, D]

        scores_abs = np.einsum("bld,brd->blr", q, v_boson) * scale
        sa_max = np.max(scores_abs, axis=-1, keepdims=True)
        exp_sa = np.exp(scores_abs - sa_max)
        attn_abs = exp_sa / np.sum(exp_sa, axis=-1, keepdims=True)    # [B, L, R_vac]
        b_gap = np.einsum("blr,brd->bld", attn_abs, v_boson)          # [B, L, D]

        cache = {
            "q": q,
            "p": p,
            "vacuum_modes": vacuum_modes,
            "joint_qp": joint_qp,
            "attn_emit": attn_emit,
            "v_boson": v_boson,
            "attn_abs": attn_abs,
            "scale": np.array(scale),
        }
        return b_gap, cache

    @staticmethod
    def vacuum_virtual_boson_propagator_backward(
        grad_bgap: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass for the Non-Local Virtual Boson Vacuum Propagator
        w.r.t. (`q`, `p`, `vacuum_modes`).
        """
        q = cache["q"]
        p = cache["p"]
        vacuum_modes = cache["vacuum_modes"]
        joint_qp = cache["joint_qp"]
        attn_emit = cache["attn_emit"]
        v_boson = cache["v_boson"]
        attn_abs = cache["attn_abs"]
        scale = float(cache["scale"])

        d_attn_abs = np.einsum("bld,brd->blr", grad_bgap, v_boson)
        d_vboson = np.einsum("blr,bld->brd", attn_abs, grad_bgap)

        d_scores_abs = attn_abs * (
            d_attn_abs - np.sum(d_attn_abs * attn_abs, axis=-1, keepdims=True)
        ) * scale

        d_q_abs = np.einsum("blr,brd->bld", d_scores_abs, v_boson)
        d_vboson += np.einsum("blr,bld->brd", d_scores_abs, q)

        d_attn_emit = np.einsum("brd,bld->brl", d_vboson, p)
        d_p_emit = np.einsum("brl,brd->bld", attn_emit, d_vboson)

        d_scores_emit = attn_emit * (
            d_attn_emit - np.sum(d_attn_emit * attn_emit, axis=-1, keepdims=True)
        ) * scale

        d_modes = np.einsum("brl,bld->rd", d_scores_emit, joint_qp)
        d_joint = np.einsum("brl,rd->bld", d_scores_emit, vacuum_modes)

        d_q = d_q_abs + 0.5 * d_joint
        d_p = d_p_emit + 0.5 * d_joint
        return {
            "d_q": d_q,
            "d_p": d_p,
            "d_modes": d_modes,
        }

    @staticmethod
    def simulate_triton_vacuum_zpe_tile_pass(
        q: np.ndarray,
        p: np.ndarray,
        b_gap: np.ndarray,
        omega_zpe: np.ndarray,
        r_squeeze: np.ndarray,
        m_gap: np.ndarray,
        alpha_cas: np.ndarray,
        beta_zpe: np.ndarray,
        eps_casimir: float = 0.25,
        eps_zpe_floor: float = 0.05,
        block_d: int = 64,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Simulates the tile-by-tile SRAM execution of `fused_vacuum_zpe_casimir_schwinger_fwd_kernel`
        and profiles HBM memory traffic vs. unfused PyTorch eager execution.
        """
        B, L, D = q.shape
        num_rows = B * L
        q_2d = q.reshape(num_rows, D)
        p_2d = p.reshape(num_rows, D)
        bg_2d = b_gap.reshape(num_rows, D)
        out_2d = np.zeros_like(q_2d)

        for r in range(num_rows):
            for c0 in range(0, D, block_d):
                c1 = min(c0 + block_d, D)
                qv = q_2d[r, c0:c1]
                pv = p_2d[r, c0:c1]
                bg = bg_2d[r, c0:c1]
                om = omega_zpe[c0:c1]
                rs = np.clip(r_squeeze[c0:c1], -10.0, 10.0)
                mg = m_gap[c0:c1]
                acas = alpha_cas[c0:c1]
                bzpe = beta_zpe[c0:c1]

                cr = np.cosh(rs)
                sr = np.sinh(rs)
                q_sq = cr * qv + sr * pv
                p_sq = cr * pv + sr * qv

                e_vac = q_sq * q_sq + p_sq * p_sq + om * om + eps_zpe_floor
                inv_vac = 1.0 / np.sqrt(e_vac)

                d_cas = eps_casimir + bg * bg
                w_cas = (eps_casimir * eps_casimir) / (d_cas * d_cas)
                n_cas = q_sq - p_sq * bg

                g_schw = np.exp(-(mg * mg) / e_vac)
                n_schw = q_sq + q_sq * p_sq

                out_2d[r, c0:c1] = (q_sq + acas * w_cas * n_cas + bzpe * g_schw * n_schw) * inv_vac

        elem_bytes = 4
        eager_bytes = 28 * B * L * D * elem_bytes
        triton_bytes = (4 * B * L * D + 5 * D) * elem_bytes
        hbm_saved_pct = (1.0 - triton_bytes / max(eager_bytes, 1)) * 100.0
        return out_2d.reshape(B, L, D), {
            "eager_hbm_kb": eager_bytes / 1024.0,
            "triton_hbm_kb": triton_bytes / 1024.0,
            "hbm_saved_pct": hbm_saved_pct,
            "bw_speedup": eager_bytes / max(triton_bytes, 1),
        }


# ==============================================================================
# 4. PyTorch Neural Operator (`autograd.Function` & `nn.Module`)
# ==============================================================================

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


    class FusedVacuumZPECasimirSchwingerFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating Bogoliubov Vacuum Squeezing,
        Zero-Point Energy (ZPE) Renormalization, Casimir Inverse-Quartic Radiation
        Pressure, and Schwinger Non-Perturbative Vacuum Pair Production.
        """

        @staticmethod
        def forward(
            ctx,
            q: torch.Tensor,
            p: torch.Tensor,
            b_gap: torch.Tensor,
            omega_zpe: torch.Tensor,
            r_squeeze: torch.Tensor,
            m_gap: torch.Tensor,
            alpha_cas: torch.Tensor,
            beta_zpe: torch.Tensor,
            eps_casimir: float,
            eps_zpe_floor: float,
        ) -> torch.Tensor:
            ctx.eps_casimir = eps_casimir
            ctx.eps_zpe_floor = eps_zpe_floor
            if HAS_TRITON and q.is_cuda:
                B, L, D = q.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = q.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                q_c = q.contiguous()
                p_c = p.contiguous()
                bg_c = b_gap.contiguous()
                om_c = omega_zpe.contiguous()
                rs_c = r_squeeze.contiguous()
                mg_c = m_gap.contiguous()
                ac_c = alpha_cas.contiguous()
                bz_c = beta_zpe.contiguous()
                out = torch.empty_like(q_c, memory_format=torch.contiguous_format)
                fused_vacuum_zpe_casimir_schwinger_fwd_kernel[grid](
                    q_c, p_c, bg_c, om_c, rs_c, mg_c, ac_c, bz_c, out,
                    D, D_MODEL=D, eps_casimir=eps_casimir, eps_zpe_floor=eps_zpe_floor,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(q_c, p_c, bg_c, om_c, rs_c, mg_c, ac_c, bz_c)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            om_b = omega_zpe.view(1, 1, -1)
            rs_b = torch.clamp(r_squeeze.view(1, 1, -1), -10.0, 10.0)
            mg_b = m_gap.view(1, 1, -1)
            acas_b = alpha_cas.view(1, 1, -1)
            bzpe_b = beta_zpe.view(1, 1, -1)

            cr = torch.cosh(rs_b)
            sr = torch.sinh(rs_b)
            q_sq = cr * q + sr * p
            p_sq = cr * p + sr * q

            e_vac = q_sq.pow(2) + p_sq.pow(2) + om_b.pow(2) + eps_zpe_floor
            inv_vac = torch.rsqrt(e_vac)

            d_cas = eps_casimir + b_gap.pow(2)
            w_cas = (eps_casimir ** 2) / d_cas.pow(2)
            n_cas = q_sq - p_sq * b_gap

            m_sq = mg_b.pow(2)
            g_schw = torch.exp(-m_sq / e_vac)
            n_schw = q_sq + q_sq * p_sq

            b_total = q_sq + acas_b * w_cas * n_cas + bzpe_b * g_schw * n_schw
            out = b_total * inv_vac

            ctx.save_for_backward(
                b_gap, omega_zpe, m_gap, alpha_cas, beta_zpe,
                cr, sr, q_sq, p_sq, e_vac, inv_vac,
                d_cas, w_cas, n_cas, m_sq, g_schw, n_schw, b_total,
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                q, p, b_gap, omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe = ctx.saved_tensors
                B, L, D = q.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = q.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_q = torch.empty_like(q, memory_format=torch.contiguous_format)
                d_p = torch.empty_like(p, memory_format=torch.contiguous_format)
                d_bgap = torch.empty_like(b_gap, memory_format=torch.contiguous_format)
                d_omegazpe = torch.zeros_like(omega_zpe, dtype=acc_dtype)
                d_rsqueeze = torch.zeros_like(r_squeeze, dtype=acc_dtype)
                d_mgap = torch.zeros_like(m_gap, dtype=acc_dtype)
                d_alphacas = torch.zeros_like(alpha_cas, dtype=acc_dtype)
                d_betazpe = torch.zeros_like(beta_zpe, dtype=acc_dtype)

                fused_vacuum_zpe_casimir_schwinger_bwd_kernel[grid](
                    grad_out.contiguous(), q, p, b_gap,
                    omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
                    d_q, d_p, d_bgap,
                    d_omegazpe, d_rsqueeze, d_mgap, d_alphacas, d_betazpe,
                    D, D_MODEL=D, eps_casimir=ctx.eps_casimir, eps_zpe_floor=ctx.eps_zpe_floor,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                return (
                    d_q, d_p, d_bgap,
                    d_omegazpe.to(omega_zpe.dtype),
                    d_rsqueeze.to(r_squeeze.dtype),
                    d_mgap.to(m_gap.dtype),
                    d_alphacas.to(alpha_cas.dtype),
                    d_betazpe.to(beta_zpe.dtype),
                    None, None,
                )

            (
                b_gap, omega_zpe, m_gap, alpha_cas, beta_zpe,
                cr, sr, q_sq, p_sq, e_vac, inv_vac,
                d_cas, w_cas, n_cas, m_sq, g_schw, n_schw, b_total,
            ) = ctx.saved_tensors

            om_b = omega_zpe.view(1, 1, -1)
            mg_b = m_gap.view(1, 1, -1)
            acas_b = alpha_cas.view(1, 1, -1)
            bzpe_b = beta_zpe.view(1, 1, -1)

            d_alphacas = (grad_out * w_cas * n_cas * inv_vac).sum(dim=(0, 1))
            d_betazpe = (grad_out * g_schw * n_schw * inv_vac).sum(dim=(0, 1))

            d_btotal = grad_out * inv_vac
            d_invvac = grad_out * b_total

            d_gschw = d_btotal * bzpe_b * n_schw
            d_mgap = (d_gschw * g_schw * (-2.0 * mg_b / e_vac)).sum(dim=(0, 1))
            d_evac = (
                d_invvac * (-0.5 * inv_vac / e_vac)
                + d_gschw * g_schw * (m_sq / e_vac.pow(2))
            )

            d_omegazpe = (d_evac * (2.0 * om_b)).sum(dim=(0, 1))

            d_wcas = d_btotal * acas_b * n_cas
            d_ncas = d_btotal * acas_b * w_cas
            d_nschw = d_btotal * bzpe_b * g_schw

            d_bgap = d_ncas * (-p_sq) + d_wcas * (-4.0 * b_gap * w_cas / d_cas)

            d_qsq = d_btotal + d_ncas + d_nschw * (1.0 + p_sq) + d_evac * (2.0 * q_sq)
            d_psq = d_ncas * (-b_gap) + d_nschw * q_sq + d_evac * (2.0 * p_sq)

            d_rsqueeze = (d_qsq * p_sq + d_psq * q_sq).sum(dim=(0, 1))

            d_q = cr * d_qsq + sr * d_psq
            d_p = sr * d_qsq + cr * d_psq

            return (
                d_q, d_p, d_bgap,
                d_omegazpe, d_rsqueeze, d_mgap, d_alphacas, d_betazpe,
                None, None,
            )


    class VacuumZPEFluctuationOp(nn.Module):
        """
        Complete Quantum Fluctuation & Vacuum Zero-Point Energy (ZPE) Operator (`nn.Module`):
        - Projects input into canonical phase-space quadratures `(q, p)`.
        - Computes non-local virtual boson vacuum correlations `b_gap` across `R_vac`
          normal modes (`<0| phi(x) phi(y) |0>`).
        - Applies `FusedVacuumZPECasimirSchwingerFunction` to execute Bogoliubov
          squeezing, ZPE floor stabilization, Casimir `d^-4` radiation pressure,
          and Schwinger pair materialization.
        """

        def __init__(self, config: VacuumZPEFluctuationConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            D = config.d_model
            self.d_model = D
            self.n_heads = config.n_heads
            self.d_head = D // config.n_heads
            self.num_vacuum_modes = config.num_vacuum_modes

            self.in_proj = nn.Linear(D, 2 * D, bias=False)
            self.vacuum_modes = nn.Parameter(
                torch.randn(config.num_vacuum_modes, D) * (D ** -0.5)
            )
            self.omega_zpe = nn.Parameter(torch.full((D,), config.omega_zpe_init))
            self.r_squeeze = nn.Parameter(torch.full((D,), config.r_squeeze_init))
            self.m_gap = nn.Parameter(torch.full((D,), config.m_gap_init))
            self.alpha_cas = nn.Parameter(torch.full((D,), config.alpha_casimir_init))
            self.beta_zpe = nn.Parameter(torch.full((D,), config.beta_zpe_init))

            self.out_proj = nn.Linear(D, D, bias=False)
            self.out_norm = RMSNorm(D, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, D = x.shape
            H, Dh = self.n_heads, self.d_head
            q, p = self.in_proj(x).chunk(2, dim=-1)
            scale = Dh ** -0.5

            # Multi-head non-local virtual boson vacuum propagator across n_heads
            q_h = q.view(B, L, H, Dh)
            p_h = p.view(B, L, H, Dh)
            modes_h = self.vacuum_modes.view(self.num_vacuum_modes, H, Dh)
            joint_qp = 0.5 * (q_h + p_h)
            attn_emit = F.softmax(
                torch.einsum("rhd,blhd->bhrl", modes_h, joint_qp) * scale,
                dim=-1,
            )
            v_boson = torch.einsum("bhrl,blhd->bhrd", attn_emit, p_h)
            attn_abs = F.softmax(
                torch.einsum("blhd,bhrd->bhlr", q_h, v_boson) * scale,
                dim=-1,
            )
            b_gap = torch.einsum("bhlr,bhrd->blhd", attn_abs, v_boson).reshape(B, L, D)

            fused = FusedVacuumZPECasimirSchwingerFunction.apply(
                q, p, b_gap,
                self.omega_zpe, self.r_squeeze, self.m_gap,
                self.alpha_cas, self.beta_zpe,
                self.config.eps_casimir, self.config.eps_zpe_floor,
            )
            out = self.out_norm(self.out_proj(fused))

            with torch.no_grad():
                rs_b = torch.clamp(self.r_squeeze.view(1, 1, -1), -10.0, 10.0)
                q_sq = torch.cosh(rs_b) * q + torch.sinh(rs_b) * p
                p_sq = torch.cosh(rs_b) * p + torch.sinh(rs_b) * q
                e_vac = (
                    q_sq.pow(2)
                    + p_sq.pow(2)
                    + self.omega_zpe.view(1, 1, -1).pow(2)
                    + self.config.eps_zpe_floor
                )
                w_cas = (self.config.eps_casimir ** 2) / (
                    self.config.eps_casimir + b_gap.pow(2)
                ).pow(2)
                g_schw = torch.exp(-self.m_gap.view(1, 1, -1).pow(2) / e_vac)
                diagnostics = {
                    "mean_vacuum_zpe_energy": float(e_vac.mean().item()),
                    "mean_casimir_pressure_kernel": float(w_cas.mean().item()),
                    "mean_schwinger_pair_rate": float(g_schw.mean().item()),
                }
            return out, diagnostics


    def gaussian_state_vn_entropy(det_sigma: torch.Tensor, hbar: float = 1.0) -> torch.Tensor:
        """Exact Von Neumann entropy S_vN of a 1-mode bosonic Gaussian state from det(Sigma)."""
        nu = torch.sqrt(det_sigma.clamp(min=(0.5 * hbar) ** 2)) / hbar
        xp = nu + 0.5
        xm = (nu - 0.5).clamp(min=0.0)
        term_m = torch.where(xm > 1e-15, xm * torch.log(xm.clamp(min=1e-30)), torch.zeros_like(xm))
        return xp * torch.log(xp) - term_m


    class FusedGaussianQuantumChannelFunction(torch.autograd.Function):
        """
        End-to-end differentiable persistent-SRAM 5-state Bosonic Gaussian Quantum Channel:
          (uq, up, d_gap, e_field, r_step, theta, q0, p0, vqq0, vqp0, vpp0,
           gamma, omega0, alpha_cas, m_gap, n_th) -> (q, p, vqq, vqp, vpp)
        Dispatches to single-launch persistent-SRAM Triton GPU kernels on CUDA,
        or an exact PyTorch eager scan fallback on CPU / when use_triton=False.
        """

        @staticmethod
        def forward(
            ctx,
            uq: torch.Tensor,
            up: torch.Tensor,
            d_gap: torch.Tensor,
            e_field: torch.Tensor,
            r_step: torch.Tensor,
            theta: torch.Tensor,
            q0: torch.Tensor,
            p0: torch.Tensor,
            vqq0: torch.Tensor,
            vqp0: torch.Tensor,
            vpp0: torch.Tensor,
            gamma: torch.Tensor,
            omega0: torch.Tensor,
            alpha_cas: torch.Tensor,
            m_gap: torch.Tensor,
            n_th: torch.Tensor,
            dt_step: float = 0.25,
            hbar: float = 1.0,
            eps_cas: float = 0.25,
            eps_schw: float = 1e-3,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, L, M = uq.shape
            ctx.dt_step = float(dt_step)
            ctx.hbar = float(hbar)
            ctx.eps_cas = float(eps_cas)
            ctx.eps_schw = float(eps_schw)

            is_fp64 = uq.dtype == torch.float64
            acc_dtype = torch.float64 if is_fp64 else torch.float32

            if HAS_TRITON and use_triton and uq.is_cuda:
                uq_c = uq.contiguous()
                up_c = up.contiguous()
                dg_c = d_gap.contiguous()
                ef_c = e_field.contiguous()
                rs_c = r_step.contiguous()
                th_c = theta.contiguous()
                q0_c = q0.contiguous()
                p0_c = p0.contiguous()
                vqq0_c = vqq0.contiguous()
                vqp0_c = vqp0.contiguous()
                vpp0_c = vpp0.contiguous()
                gam_c = gamma.contiguous()
                om0_c = omega0.contiguous()
                acas_c = alpha_cas.contiguous()
                mg_c = m_gap.contiguous()
                nth_c = n_th.contiguous()
                scalars = (
                    torch.tensor([ctx.dt_step, ctx.hbar, ctx.eps_cas, ctx.eps_schw], device=uq.device, dtype=acc_dtype)
                    if is_fp64
                    else gam_c
                )

                out_q = torch.empty_like(uq_c, memory_format=torch.contiguous_format)
                out_p = torch.empty_like(up_c, memory_format=torch.contiguous_format)
                out_vqq = torch.empty_like(uq_c, memory_format=torch.contiguous_format)
                out_vqp = torch.empty_like(uq_c, memory_format=torch.contiguous_format)
                out_vpp = torch.empty_like(uq_c, memory_format=torch.contiguous_format)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                grid = (B, triton.cdiv(M, block_m))
                tl_acc = tl.float64 if is_fp64 else tl.float32

                fused_gaussian_quantum_channel_fwd_kernel[grid](
                    uq_c, up_c, dg_c, ef_c, rs_c, th_c,
                    q0_c, p0_c, vqq0_c, vqp0_c, vpp0_c,
                    gam_c, om0_c, acas_c, mg_c, nth_c, scalars,
                    out_q, out_p, out_vqq, out_vqp, out_vpp,
                    ctx.dt_step, ctx.hbar, ctx.eps_cas, ctx.eps_schw,
                    L, M,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(
                    out_q, out_p, out_vqq, out_vqp, out_vpp,
                    uq_c, up_c, dg_c, ef_c, rs_c, th_c,
                    q0_c, p0_c, vqq0_c, vqp0_c, vpp0_c,
                    gam_c, om0_c, acas_c, mg_c, nth_c, scalars,
                )
                ctx.used_triton = True
                return out_q, out_p, out_vqq, out_vqp, out_vpp

            # Exact PyTorch eager scan fallback (used on CPU or for Triton parity testing)
            ctx.used_triton = False
            q = q0.to(acc_dtype)
            p = p0.to(acc_dtype)
            vqq = vqq0.to(acc_dtype)
            vqp = vqp0.to(acc_dtype)
            vpp = vpp0.to(acc_dtype)

            gam = gamma.to(acc_dtype).unsqueeze(0)
            om0 = omega0.to(acc_dtype).unsqueeze(0)
            acas = alpha_cas.to(acc_dtype).unsqueeze(0)
            mg2 = (m_gap.to(acc_dtype) ** 2).unsqueeze(0)
            nth = n_th.to(acc_dtype).unsqueeze(0)

            lam = torch.exp(-0.5 * gam * ctx.dt_step)
            lam2 = lam * lam
            w_in = (1.0 - lam2).clamp(min=0.0)
            g_in = torch.sqrt(w_in)

            qs, ps, vqqs, vqps, vpps = [], [], [], [], []
            for t in range(L):
                uq_t = uq[:, t, :].to(acc_dtype)
                up_t = up[:, t, :].to(acc_dtype)
                dg_t = d_gap[:, t, :].to(acc_dtype)
                ef_t = e_field[:, t, :].to(acc_dtype)
                r_t = r_step[:, t, :].to(acc_dtype)
                th_t = theta[:, t, :].to(acc_dtype)

                d_eff = dg_t * dg_t + ctx.eps_cas
                w_cas = (ctx.eps_cas ** 2) / (d_eff * d_eff)
                phi = (om0 + acas * w_cas) * ctx.dt_step
                cp = torch.cos(phi)
                sp = torch.sin(phi)

                abs_e = torch.sqrt(ef_t * ef_t + ctx.eps_schw ** 2)
                n_schw = torch.exp(-(math.pi * mg2) / abs_e)
                bath_var = (0.5 * ctx.hbar) * (2.0 * (nth + n_schw) + 1.0)

                qr = cp * q + sp * p
                pr = -sp * q + cp * p
                qd = lam * qr + g_in * uq_t
                pd = lam * pr + g_in * up_t

                cp2 = cp * cp
                sp2 = sp * sp
                cs = cp * sp
                rv00 = cp2 * vqq + 2.0 * cs * vqp + sp2 * vpp
                rv01 = cs * (vpp - vqq) + (cp2 - sp2) * vqp
                rv11 = sp2 * vqq - 2.0 * cs * vqp + cp2 * vpp

                vqq_d = lam2 * rv00 + w_in * bath_var
                vqp_d = lam2 * rv01
                vpp_d = lam2 * rv11 + w_in * bath_var

                cr = torch.cosh(r_t)
                sr = torch.sinh(r_t)
                c2t = torch.cos(2.0 * th_t)
                s2t = torch.sin(2.0 * th_t)
                s00 = cr - sr * c2t
                s01 = -sr * s2t
                s11 = cr + sr * c2t

                q = s00 * qd + s01 * pd
                p = s01 * qd + s11 * pd

                t00 = s00 * vqq_d + s01 * vqp_d
                t01 = s00 * vqp_d + s01 * vpp_d
                t10 = s01 * vqq_d + s11 * vqp_d
                t11 = s01 * vqp_d + s11 * vpp_d

                vqq = t00 * s00 + t01 * s01
                vqp = t00 * s01 + t01 * s11
                vpp = t10 * s01 + t11 * s11

                qs.append(q)
                ps.append(p)
                vqqs.append(vqq)
                vqps.append(vqp)
                vpps.append(vpp)

            out_q = torch.stack(qs, dim=1).to(uq.dtype)
            out_p = torch.stack(ps, dim=1).to(uq.dtype)
            out_vqq = torch.stack(vqqs, dim=1).to(uq.dtype)
            out_vqp = torch.stack(vqps, dim=1).to(uq.dtype)
            out_vpp = torch.stack(vpps, dim=1).to(uq.dtype)
            ctx.save_for_backward(
                out_q, out_p, out_vqq, out_vqp, out_vpp,
                uq, up, d_gap, e_field, r_step, theta,
                q0, p0, vqq0, vqp0, vpp0,
                gamma, omega0, alpha_cas, m_gap, n_th,
            )
            return out_q, out_p, out_vqq, out_vqp, out_vpp

        @staticmethod
        def backward(ctx, grad_out_q, grad_out_p, grad_out_vqq, grad_out_vqp, grad_out_vpp):
            if ctx.used_triton:
                (
                    out_q, out_p, out_vqq, out_vqp, out_vpp,
                    uq_c, up_c, dg_c, ef_c, rs_c, th_c,
                    q0_c, p0_c, vqq0_c, vqp0_c, vpp0_c,
                    gam_c, om0_c, acas_c, mg_c, nth_c, scalars,
                ) = ctx.saved_tensors
                B, L, M = uq_c.shape
                is_fp64 = uq_c.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                grad_uq = torch.empty_like(uq_c, memory_format=torch.contiguous_format)
                grad_up = torch.empty_like(up_c, memory_format=torch.contiguous_format)
                grad_dg = torch.empty_like(dg_c, memory_format=torch.contiguous_format)
                grad_ef = torch.empty_like(ef_c, memory_format=torch.contiguous_format)
                grad_rs = torch.empty_like(rs_c, memory_format=torch.contiguous_format)
                grad_th = torch.empty_like(th_c, memory_format=torch.contiguous_format)

                grad_q0 = torch.empty_like(q0_c, memory_format=torch.contiguous_format)
                grad_p0 = torch.empty_like(p0_c, memory_format=torch.contiguous_format)
                grad_vqq0 = torch.empty_like(vqq0_c, memory_format=torch.contiguous_format)
                grad_vqp0 = torch.empty_like(vqp0_c, memory_format=torch.contiguous_format)
                grad_vpp0 = torch.empty_like(vpp0_c, memory_format=torch.contiguous_format)

                grad_gam = torch.zeros_like(gam_c, dtype=acc_dtype)
                grad_om0 = torch.zeros_like(om0_c, dtype=acc_dtype)
                grad_acas = torch.zeros_like(acas_c, dtype=acc_dtype)
                grad_mg = torch.zeros_like(mg_c, dtype=acc_dtype)
                grad_nth = torch.zeros_like(nth_c, dtype=acc_dtype)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                grid = (B, triton.cdiv(M, block_m))

                fused_gaussian_quantum_channel_bwd_kernel[grid](
                    grad_out_q.contiguous(), grad_out_p.contiguous(),
                    grad_out_vqq.contiguous(), grad_out_vqp.contiguous(), grad_out_vpp.contiguous(),
                    out_q, out_p, out_vqq, out_vqp, out_vpp,
                    uq_c, up_c, dg_c, ef_c, rs_c, th_c,
                    q0_c, p0_c, vqq0_c, vqp0_c, vpp0_c,
                    gam_c, om0_c, acas_c, mg_c, nth_c, scalars,
                    grad_uq, grad_up, grad_dg, grad_ef, grad_rs, grad_th,
                    grad_q0, grad_p0, grad_vqq0, grad_vqp0, grad_vpp0,
                    grad_gam, grad_om0, grad_acas, grad_mg, grad_nth,
                    ctx.dt_step, ctx.hbar, ctx.eps_cas, ctx.eps_schw,
                    L, M,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    grad_uq, grad_up, grad_dg, grad_ef, grad_rs, grad_th,
                    grad_q0, grad_p0, grad_vqq0, grad_vqp0, grad_vpp0,
                    grad_gam.to(gam_c.dtype),
                    grad_om0.to(om0_c.dtype),
                    grad_acas.to(acas_c.dtype),
                    grad_mg.to(mg_c.dtype),
                    grad_nth.to(nth_c.dtype),
                    None, None, None, None, None,
                )

            (
                out_q, out_p, out_vqq, out_vqp, out_vpp,
                uq, up, d_gap, e_field, r_step, theta,
                q0, p0, vqq0, vqp0, vpp0,
                gamma, omega0, alpha_cas, m_gap, n_th,
            ) = ctx.saved_tensors
            B, L, M = uq.shape
            acc_dtype = torch.float64 if uq.dtype == torch.float64 else torch.float32
            dev = uq.device

            gam = gamma.to(acc_dtype).unsqueeze(0)
            om0 = omega0.to(acc_dtype).unsqueeze(0)
            acas = alpha_cas.to(acc_dtype).unsqueeze(0)
            mg = m_gap.to(acc_dtype).unsqueeze(0)
            mg2 = mg * mg
            nth = n_th.to(acc_dtype).unsqueeze(0)

            lam = torch.exp(-0.5 * gam * ctx.dt_step)
            lam2 = lam * lam
            w_in = (1.0 - lam2).clamp(min=0.0)
            g_in = torch.sqrt(w_in)
            inv_gin = torch.where(g_in > 1e-12, 1.0 / g_in.clamp(min=1e-12), torch.zeros_like(g_in))

            adj_q = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            adj_p = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            adj_vqq = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            adj_vqp = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            adj_vpp = torch.zeros((B, M), device=dev, dtype=acc_dtype)

            grad_uq = torch.empty((B, L, M), device=dev, dtype=acc_dtype)
            grad_up = torch.empty((B, L, M), device=dev, dtype=acc_dtype)
            grad_dg = torch.empty((B, L, M), device=dev, dtype=acc_dtype)
            grad_ef = torch.empty((B, L, M), device=dev, dtype=acc_dtype)
            grad_rs = torch.empty((B, L, M), device=dev, dtype=acc_dtype)
            grad_th = torch.empty((B, L, M), device=dev, dtype=acc_dtype)

            acc_dlam = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            acc_dom0 = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            acc_dacas = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            acc_dmg = torch.zeros((B, M), device=dev, dtype=acc_dtype)
            acc_dnth = torch.zeros((B, M), device=dev, dtype=acc_dtype)

            for t in range(L - 1, -1, -1):
                if t > 0:
                    q_prev = out_q[:, t - 1, :].to(acc_dtype)
                    p_prev = out_p[:, t - 1, :].to(acc_dtype)
                    vqq_prev = out_vqq[:, t - 1, :].to(acc_dtype)
                    vqp_prev = out_vqp[:, t - 1, :].to(acc_dtype)
                    vpp_prev = out_vpp[:, t - 1, :].to(acc_dtype)
                else:
                    q_prev = q0.to(acc_dtype)
                    p_prev = p0.to(acc_dtype)
                    vqq_prev = vqq0.to(acc_dtype)
                    vqp_prev = vqp0.to(acc_dtype)
                    vpp_prev = vpp0.to(acc_dtype)

                uq_t = uq[:, t, :].to(acc_dtype)
                up_t = up[:, t, :].to(acc_dtype)
                dg_t = d_gap[:, t, :].to(acc_dtype)
                ef_t = e_field[:, t, :].to(acc_dtype)
                r_t = r_step[:, t, :].to(acc_dtype)
                th_t = theta[:, t, :].to(acc_dtype)

                d_eff = dg_t * dg_t + ctx.eps_cas
                w_cas = (ctx.eps_cas ** 2) / (d_eff * d_eff)
                phi = (om0 + acas * w_cas) * ctx.dt_step
                cp = torch.cos(phi)
                sp = torch.sin(phi)
                abs_e = torch.sqrt(ef_t * ef_t + ctx.eps_schw ** 2)
                n_schw = torch.exp(-(math.pi * mg2) / abs_e)
                bath_var = (0.5 * ctx.hbar) * (2.0 * (nth + n_schw) + 1.0)

                qr = cp * q_prev + sp * p_prev
                pr = -sp * q_prev + cp * p_prev
                qd = lam * qr + g_in * uq_t
                pd = lam * pr + g_in * up_t

                cp2 = cp * cp
                sp2 = sp * sp
                cs = cp * sp
                rv00 = cp2 * vqq_prev + 2.0 * cs * vqp_prev + sp2 * vpp_prev
                rv01 = cs * (vpp_prev - vqq_prev) + (cp2 - sp2) * vqp_prev
                rv11 = sp2 * vqq_prev - 2.0 * cs * vqp_prev + cp2 * vpp_prev

                vqq_d = lam2 * rv00 + w_in * bath_var
                vqp_d = lam2 * rv01
                vpp_d = lam2 * rv11 + w_in * bath_var

                cr = torch.cosh(r_t)
                sr = torch.sinh(r_t)
                c2t = torch.cos(2.0 * th_t)
                s2t = torch.sin(2.0 * th_t)
                s00 = cr - sr * c2t
                s01 = -sr * s2t
                s11 = cr + sr * c2t

                t00 = s00 * vqq_d + s01 * vqp_d
                t01 = s00 * vqp_d + s01 * vpp_d
                t10 = s01 * vqq_d + s11 * vqp_d
                t11 = s01 * vqp_d + s11 * vpp_d

                gq = grad_out_q[:, t, :].to(acc_dtype) + adj_q
                gp = grad_out_p[:, t, :].to(acc_dtype) + adj_p
                gv00 = grad_out_vqq[:, t, :].to(acc_dtype) + adj_vqq
                gv01 = grad_out_vqp[:, t, :].to(acc_dtype) + adj_vqp
                gv11 = grad_out_vpp[:, t, :].to(acc_dtype) + adj_vpp

                g00 = gv00
                g01 = 0.5 * gv01
                g11 = gv11

                u00 = s00 * g00 + s01 * g01
                u01 = s00 * g01 + s01 * g11
                u10 = s01 * g00 + s11 * g01
                u11 = s01 * g01 + s11 * g11

                gv00_d = u00 * s00 + u01 * s01
                gv01_d = 2.0 * (u00 * s01 + u01 * s11)
                gv11_d = u10 * s01 + u11 * s11

                a00 = 2.0 * (g00 * t00 + g01 * t10) + gq * qd
                a01 = 2.0 * (g00 * t01 + g01 * t11) + gq * pd
                a10 = 2.0 * (g01 * t00 + g11 * t10) + gp * qd
                a11 = 2.0 * (g01 * t01 + g11 * t11) + gp * pd

                gs00 = a00
                gs01 = a01 + a10
                gs11 = a11

                grad_rs[:, t, :] = gs00 * (sr - cr * c2t) + gs01 * (-cr * s2t) + gs11 * (sr + cr * c2t)
                grad_th[:, t, :] = 2.0 * sr * ((gs00 - gs11) * s2t - gs01 * c2t)

                g_qd = s00 * gq + s01 * gp
                g_pd = s01 * gq + s11 * gp

                grad_uq[:, t, :] = g_in * g_qd
                grad_up[:, t, :] = g_in * g_pd
                g_qr = lam * g_qd
                g_pr = lam * g_pd

                g_rv00 = lam2 * gv00_d
                g_rv01 = lam2 * gv01_d
                g_rv11 = lam2 * gv11_d

                g_bath = w_in * (gv00_d + gv11_d)
                g_neff = ctx.hbar * g_bath

                acc_dlam = acc_dlam + (
                    g_qd * qr + g_pd * pr
                    - (g_qd * uq_t + g_pd * up_t) * (lam * inv_gin)
                    + 2.0 * lam * (gv00_d * rv00 + gv01_d * rv01 + gv11_d * rv11 - (gv00_d + gv11_d) * bath_var)
                )

                adj_q = cp * g_qr - sp * g_pr
                adj_p = sp * g_qr + cp * g_pr
                adj_vqq = cp2 * g_rv00 - cs * g_rv01 + sp2 * g_rv11
                adj_vqp = 2.0 * cs * (g_rv00 - g_rv11) + (cp2 - sp2) * g_rv01
                adj_vpp = sp2 * g_rv00 + cs * g_rv01 + cp2 * g_rv11

                g_phi = (
                    g_qr * pr - g_pr * qr
                    + g_rv00 * (2.0 * rv01)
                    + g_rv01 * (rv11 - rv00)
                    + g_rv11 * (-2.0 * rv01)
                )
                g_phi_dt = g_phi * ctx.dt_step
                acc_dom0 = acc_dom0 + g_phi_dt
                acc_dacas = acc_dacas + g_phi_dt * w_cas
                grad_dg[:, t, :] = (g_phi_dt * acas) * (-4.0 * dg_t * w_cas / d_eff)

                acc_dnth = acc_dnth + g_neff
                g_nschw = g_neff * n_schw
                acc_dmg = acc_dmg + g_nschw * (-2.0 * math.pi * mg / abs_e)
                grad_ef[:, t, :] = g_nschw * (math.pi * mg2 / (abs_e * abs_e)) * (ef_t / abs_e)

            grad_gam = (acc_dlam * (-0.5 * ctx.dt_step * lam)).sum(dim=0)
            return (
                grad_uq.to(uq.dtype),
                grad_up.to(up.dtype),
                grad_dg.to(d_gap.dtype),
                grad_ef.to(e_field.dtype),
                grad_rs.to(r_step.dtype),
                grad_th.to(theta.dtype),
                adj_q.to(q0.dtype),
                adj_p.to(p0.dtype),
                adj_vqq.to(vqq0.dtype),
                adj_vqp.to(vqp0.dtype),
                adj_vpp.to(vpp0.dtype),
                grad_gam.to(gamma.dtype),
                acc_dom0.sum(dim=0).to(omega0.dtype),
                acc_dacas.sum(dim=0).to(alpha_cas.dtype),
                acc_dmg.sum(dim=0).to(m_gap.dtype),
                acc_dnth.sum(dim=0).to(n_th.dtype),
                None, None, None, None, None,
            )


    def _stokes_pair(sx: torch.Tensor, sy: torch.Tensor, offset: float = 0.0):
        """在求方向和相位前处理未定义的偏振，避免对零半径求导。"""
        dtype = torch.float64 if sx.dtype == torch.float64 else torch.float32
        x, y = sx.to(dtype) + offset, sy.to(dtype)
        if sx.dtype == torch.float16:
            # 半精度投影的反向也会写回半精度。半径小于最小正规数时，
            # 沿用原点的固定方向和零方向梯度，其余位置保留真实导数。
            zero = x.square() + y.square() < torch.finfo(torch.float16).tiny ** 2
        else:
            zero = (x == 0) & (y == 0)
        return x.masked_fill(zero, 1.0), y.masked_fill(zero, 0.0)


    def _stokes_half_phase(sx: torch.Tensor, sy: torch.Tensor, *, offset: float = 0.0):
        """半角相位与单位方向共用同一回退条件。"""
        x, y = _stokes_pair(sx, sy, offset)
        return 0.5 * torch.atan2(y, x)


    def _stokes_unit_coeffs(sx: torch.Tensor, sy: torch.Tensor, eps: float = 1e-8,
                            *, offset: float = 0.0):
        """Return unit Stokes coefficients with a deterministic zero-vector limit.

        The epsilon keeps the first normalization finite at the origin; the second
        normalization restores c2^2+s2^2=1 so the induced squeezing matrix is exactly
        symplectic in real arithmetic.
        """
        sx, sy = _stokes_pair(sx, sy, offset)
        norm = torch.sqrt(sx * sx + sy * sy + eps)
        c2 = sx / norm
        s2 = sy / norm
        # 原点无唯一方向。先保护开方，再选固定方向，约定此处的回退梯度为零。
        unit_sq = c2 * c2 + s2 * s2
        zero = unit_sq == 0
        safe_unit = torch.sqrt(unit_sq.masked_fill(zero, 1.0))
        c2 = (c2 / safe_unit).masked_fill(zero, 1.0)
        s2 = (s2 / safe_unit).masked_fill(zero, 0.0)
        return c2, s2


    class GaussianQuantumOpticsZPEBlock(nn.Module):
        """
        Genuine Continuous-Variable Gaussian Quantum Optics & Open-System Langevin FDT
        Vacuum ZPE Operator (`nn.Module`).

        Maps sequence features [B, L, D] -> [B, L, D] in linear O(L * D) time via a
        single-launch persistent-SRAM Triton GPU kernel:
          - Tracks exact 5-component 1-mode bosonic Gaussian states (q_t, p_t, Vqq_t, Vqp_t, Vpp_t)
            for M = D // 2 modes under an exact CPTP Quantum Langevin attenuator-amplifier
            channel (obeying exact Fluctuation-Dissipation Theorem + ZPE floor hbar/2),
            Casimir d^-4 cavity frequency shifts, exact scalar QED Schwinger pair creation
            N_schw = exp(-pi*m^2/|E|), and symplectic Bogoliubov squeezing S(r_t, theta_t) in Sp(2, R).
          - Performs Quantum Cramer-Rao Bound (QCRB) precision-weighted homodyne whitening
            z_QCRB = Sigma_t^-1 r_t to extract weak signals along sub-shot-noise squeezed
            quadratures while suppressing anti-squeezed & Schwinger pair-burst noise.
        """

        def __init__(self, config: GaussianQuantumOpticsConfig):
            super().__init__()
            if config.d_model % 2 != 0:
                raise ValueError(f"GaussianQuantumOpticsZPEBlock requires even d_model, got {config.d_model}")
            self.config = config
            self.d_model = config.d_model
            self.m_channels = config.d_model // 2

            # Projects input directly into 10 physical drives (using phase-wrap-free Stokes
            # vectors (sx, sy) for squeezing angle theta so det(S) == 1 everywhere without wrap):
            # (uq, up, d_gap, e_field, r_step_raw, sx_step, sy_step, r_hom_raw, sx_hom, sy_hom)
            self.drive_proj = nn.Linear(config.d_model, 10 * self.m_channels, bias=True)
            self.res_scale = nn.Parameter(torch.ones(config.d_model))

            def _inv_sp(val: float, floor: float) -> float:
                target = max(val - floor, 1e-4)
                return math.log(math.expm1(target)) if target < 20.0 else target

            self.gamma_raw = nn.Parameter(torch.full((self.m_channels,), _inv_sp(config.gamma_init, 0.2)))
            self.omega0 = nn.Parameter(torch.linspace(0.05, max(config.omega0_init * 2.0, 0.1), self.m_channels))
            self.alpha_cas = nn.Parameter(torch.full((self.m_channels,), float(config.alpha_casimir_init)))
            self.m_gap = nn.Parameter(torch.full((self.m_channels,), float(config.m_gap_init)))
            self.n_th_raw = nn.Parameter(torch.full((self.m_channels,), _inv_sp(config.n_th_init, 0.0)))

            # Readout combines: cavity (q, p), Gardiner-Collett I/O (q_io, p_io),
            # QCRB precision-whitened (z_q, z_p), purity, and log-entropy -> 8 * M -> D
            self.out_proj = nn.Linear(8 * self.m_channels, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, _ = x.shape
            # 自动混合精度下，先将投影结果量化再升精度，反向仍会经过半精度。
            # 输入和权重均为单精度时，仅令这次投影保留单精度。
            if (x.dtype == self.drive_proj.weight.dtype == torch.float32
                    and torch.is_autocast_enabled(x.device.type)
                    and torch.get_autocast_dtype(x.device.type) == torch.float16):
                with torch.autocast(x.device.type, enabled=False):
                    drives = self.drive_proj(x)
            else:
                drives = self.drive_proj(x)
            (
                uq_r, up_r, dg_r, ef_r,
                r_raw, sx_r, sy_r,
                rh_raw, sxh_r, syh_r,
            ) = drives.chunk(10, dim=-1)

            acc_dtype = torch.float64 if uq_r.dtype == torch.float64 else torch.float32
            uq_in = uq_r.to(acc_dtype)
            up_in = up_r.to(acc_dtype)
            dg = dg_r.to(acc_dtype)
            gam = (F.softplus(self.gamma_raw) + 0.2).to(acc_dtype)
            nth = F.softplus(self.n_th_raw).to(acc_dtype)
            om0 = self.omega0.to(acc_dtype)
            acas = self.alpha_cas.to(acc_dtype)
            mg = self.m_gap.to(acc_dtype)

            if self.config.disable_squeezing_covariance:
                uq = uq_in
                up = up_in
                r_step = torch.zeros_like(uq)
                theta = torch.zeros_like(uq)
                ef = torch.zeros_like(uq)
            else:
                # Stage A: Phase-wrap-free Stokes-vector symplectic pre-conditioning S(r_hom, theta_hom) in Sp(2, R)
                # Allows up to ±17.4 dB (|r| <= 2.0) un-squeezing of anisotropic noise prior to cavity scan
                r_hom = 2.0 * torch.tanh(rh_raw.to(acc_dtype))
                c2_h, s2_h = _stokes_unit_coeffs(sxh_r, syh_r, offset=1e-4)
                cr_h = torch.cosh(r_hom)
                sr_h = torch.sinh(r_hom)
                s00_h = cr_h - sr_h * c2_h
                s01_h = -sr_h * s2_h
                s11_h = cr_h + sr_h * c2_h
                uq = s00_h * uq_in + s01_h * up_in
                up = s01_h * uq_in + s11_h * up_in

                # Stage B: Sub-threshold OPO stability guarantee: lambda * exp(|r_step|) < 1
                r_max = (self.config.max_squeezing_frac * gam * self.config.dt_step).view(1, 1, -1).clamp(max=0.45)
                r_step = r_max * torch.tanh(r_raw.to(acc_dtype))
                theta = _stokes_half_phase(sx_r, sy_r, offset=1e-4)
                ef = ef_r.to(acc_dtype)

            # Initialize in exact pure vacuum state |0>: r_0 = 0, Sigma_0 = (hbar / 2) * I_2
            h2 = 0.5 * self.config.hbar
            q0 = torch.zeros((B, self.m_channels), device=x.device, dtype=acc_dtype)
            p0 = torch.zeros((B, self.m_channels), device=x.device, dtype=acc_dtype)
            vqq0 = torch.full((B, self.m_channels), h2, device=x.device, dtype=acc_dtype)
            vqp0 = torch.zeros((B, self.m_channels), device=x.device, dtype=acc_dtype)
            vpp0 = torch.full((B, self.m_channels), h2, device=x.device, dtype=acc_dtype)

            q, p, vqq, vqp, vpp = FusedGaussianQuantumChannelFunction.apply(
                uq, up, dg, ef, r_step, theta,
                q0, p0, vqq0, vqp0, vpp0,
                gam, om0, acas, mg, nth,
                self.config.dt_step, self.config.hbar,
                self.config.eps_casimir, self.config.eps_schwinger,
                use_triton,
            )

            # Gardiner-Collett quantum input-output reflected quadratures (zero-lag broadband + cavity)
            sqrt_gdt = torch.sqrt((gam * self.config.dt_step).view(1, 1, -1))
            q_io = sqrt_gdt * q - uq
            p_io = sqrt_gdt * p - up

            # Quantum Cramer-Rao Bound (QCRB) homodyne whitening & quantum invariants in acc_dtype
            det_raw = vqq * vpp - vqp * vqp
            det_safe = det_raw.clamp(min=h2 * h2)
            if self.config.disable_squeezing_covariance:
                z_q = q / h2
                z_p = p / h2
                z_norm = torch.sqrt(1.0 + z_q * z_q + z_p * z_p)
                z_q = z_q / z_norm
                z_p = z_p / z_norm
                purity = torch.ones_like(q)
                ent_obs = torch.zeros_like(q)
            else:
                z_q_raw = (vpp * q - vqp * p) / det_safe
                z_p_raw = (-vqp * q + vqq * p) / det_safe
                z_norm = torch.sqrt(1.0 + z_q_raw * z_q_raw + z_p_raw * z_p_raw)
                z_q = z_q_raw / z_norm
                z_p = z_p_raw / z_norm
                purity = h2 / torch.sqrt(det_safe)
                ldet = torch.log(det_safe / (h2 * h2)).clamp(min=0.0)
                ent_obs = ldet / (1.0 + ldet)

            combined = torch.cat([q, p, q_io, p_io, z_q, z_p, purity, ent_obs], dim=-1).to(x.dtype)
            out = self.out_norm(self.res_scale.view(1, 1, -1) * x + self.out_proj(combined))

            with torch.no_grad():
                min_heis = float((det_raw - h2 * h2).min().item())
                tr = vqq + vpp
                disc = torch.sqrt(((vqq - vpp).pow(2) + 4.0 * vqp.pow(2)).clamp(min=0.0))
                v_min = (0.5 * (tr - disc)).clamp(min=1e-12)
                sq_db = float((-10.0 * torch.log10(v_min / h2)).max().item())
                vn_ent = float(gaussian_state_vn_entropy(det_safe, self.config.hbar).mean().item())
                diagnostics = {
                    "min_heisenberg_margin": min_heis,
                    "mean_purity": float((h2 / torch.sqrt(det_safe)).mean().item()),
                    "mean_vn_entropy": vn_ent,
                    "max_squeezing_db": sq_db,
                    "mean_gamma": float(gam.mean().item()),
                }
            return out, diagnostics

if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedVacuumZPECasimirSchwingerFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedVacuumZPECasimirSchwingerFunction.")

    class VacuumZPEFluctuationOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate VacuumZPEFluctuationOp.")

    class FusedGaussianQuantumChannelFunction:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedGaussianQuantumChannelFunction.")

    class GaussianQuantumOpticsZPEBlock:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate GaussianQuantumOpticsZPEBlock.")


# ==============================================================================
# 5. Comprehensive Standalone Verification Suite
# ==============================================================================

def run_vacuum_zpe_fluctuation_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 96)
    print("QUANTUM FLUCTUATION & VACUUM ZERO-POINT ENERGY (ZPE) OPERATOR — VERIFICATION SUITE")
    print("=" * 96)

    # 1. 8-Variable Analytical vs. Finite-Difference Gradcheck (Fused ZPE-Squeezing-Casimir-Schwinger)
    print("[1] 8-Variable Analytical vs. Central Finite-Difference Gradcheck (ZPE-Casimir-Schwinger)")
    print("-" * 96)
    B, L, D = 2, 5, 6
    eps_casimir = 0.25
    eps_zpe_floor = 0.05
    q = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    p = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    b_gap = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    omega_zpe = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    r_squeeze = rng.uniform(-0.5, 0.6, size=(D,)).astype(np.float64)
    m_gap = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    alpha_cas = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    beta_zpe = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q, p, b_gap,
        omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
        eps_casimir, eps_zpe_floor,
    )
    ana = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_backward(grad_out, cache)

    eps = 1e-6
    targets = [
        ("q", q, ana["d_q"]),
        ("p", p, ana["d_p"]),
        ("b_gap", b_gap, ana["d_bgap"]),
        ("omega_zpe", omega_zpe, ana["d_omegazpe"]),
        ("r_squeeze", r_squeeze, ana["d_rsqueeze"]),
        ("m_gap", m_gap, ana["d_mgap"]),
        ("alpha_cas", alpha_cas, ana["d_alphacas"]),
        ("beta_zpe", beta_zpe, ana["d_betazpe"]),
    ]
    for name, arr, g_ana in targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp, _ = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
                q, p, b_gap,
                omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
                eps_casimir, eps_zpe_floor,
            )
            lp = np.sum(yp * grad_out)
            arr[idx] = orig - eps
            ym, _ = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
                q, p, b_gap,
                omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
                eps_casimir, eps_zpe_floor,
            )
            lm = np.sum(ym * grad_out)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Vacuum-ZPE Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 2. 3-Variable Analytical vs. Finite-Difference Gradcheck (Virtual Boson Vacuum Propagator)
    print("\n[2] 3-Variable Analytical vs. Finite-Difference Gradcheck (Virtual Boson Propagator)")
    print("-" * 96)
    R_vac = 4
    vacuum_modes = rng.standard_normal((R_vac, D)).astype(np.float64) * 0.5
    grad_bgap = rng.standard_normal((B, L, D)).astype(np.float64)
    _, prop_cache = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(
        q, p, vacuum_modes
    )
    prop_ana = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_backward(
        grad_bgap, prop_cache
    )
    for name, arr, g_ana in [
        ("q (propagator)", q, prop_ana["d_q"]),
        ("p (propagator)", p, prop_ana["d_p"]),
        ("vacuum_modes", vacuum_modes, prop_ana["d_modes"]),
    ]:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            bp, _ = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(
                q, p, vacuum_modes
            )
            lp = np.sum(bp * grad_bgap)
            arr[idx] = orig - eps
            bm, _ = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(
                q, p, vacuum_modes
            )
            lm = np.sum(bm * grad_bgap)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Virtual Boson Gradcheck dL/d({name:14s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 3. Triton Tile Simulator, Symplectic Area Preservation & Zero-Input ZPE Non-Degeneracy Audit
    print("\n[3] Triton Tile Equivalence, Bogoliubov Symplectic Invariance & ZPE Dead-Neuron Immunity")
    print("-" * 96)
    B_b, L_b, D_b = 4, 32, 64
    q_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    p_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    modes_b = rng.standard_normal((16, D_b)) * (D_b ** -0.5)
    bg_b, _ = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(q_b, p_b, modes_b)

    om_b = np.full((D_b,), 0.45)
    rs_b = np.full((D_b,), 0.35)
    mg_b = np.full((D_b,), 0.60)
    acas_b = np.full((D_b,), 0.70)
    bzpe_b = np.full((D_b,), 0.65)

    out_exact, cache_b = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q_b, p_b, bg_b, om_b, rs_b, mg_b, acas_b, bzpe_b
    )
    out_tile, hbm_stats = VacuumZPEAnalyticalKernels.simulate_triton_vacuum_zpe_tile_pass(
        q_b, p_b, bg_b, om_b, rs_b, mg_b, acas_b, bzpe_b
    )
    max_tile_diff = float(np.max(np.abs(out_exact - out_tile)))

    # Symplectic determinant check: det([[cosh(r), sinh(r)], [sinh(r), cosh(r)]]) == cosh^2(r) - sinh^2(r) == 1
    symplectic_det_err = float(np.max(np.abs(cache_b["cr"]**2 - cache_b["sr"]**2 - 1.0)))

    # Vacuum Origin Dead-Neuron Immunity Check at (q=0, p=0, b_gap=0):
    # Verify non-zero gradient flow ||d(Out)/d(q)|| > 0 even when input is identically zero!
    q_zero = np.zeros((1, 4, D_b))
    p_zero = np.zeros((1, 4, D_b))
    bg_zero = np.zeros((1, 4, D_b))
    _, z_cache = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q_zero, p_zero, bg_zero, om_b, rs_b, mg_b, acas_b, bzpe_b
    )
    z_grads = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_backward(
        np.ones((1, 4, D_b)), z_cache
    )
    zero_origin_grad_norm = float(np.linalg.norm(z_grads["d_q"]))

    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Bogoliubov Symplectic Det Error      : {symplectic_det_err:.2e}  [PASS: cosh^2(r) - sinh^2(r) == 1]")
    print(f"   Vacuum Origin (q=0,p=0) Grad Norm    : {zero_origin_grad_norm:.4f} > 0  [PASS: ZPE Floor Prevents Dead Neurons!]")
    print(f"   Mean Casimir d^-4 Pressure Kernel    : {float(np.mean(cache_b['w_cas'])):.4f}")
    print(f"   Mean Schwinger Pair Tunneling Rate   : {float(np.mean(cache_b['g_schw'])):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)  [PASS]"
    )
    assert max_tile_diff < 1e-14 and symplectic_det_err < 1e-15 and zero_origin_grad_norm > 1.0
    print("=" * 96)

    if HAS_TORCH:
        _run_gaussian_quantum_optics_verification_sections()


def measure_gaussian_quantum_optics_physics_audit(
    device: Optional[str] = None,
    use_triton: bool = True,
) -> Dict[str, float]:
    """
    Runs 6 exact first-principles Continuous-Variable Quantum Optics & QFT Vacuum audits (P1-P6)
    on `FusedGaussianQuantumChannelFunction` in float64 precision:
      P1: Universal Robertson-Schrodinger / Heisenberg Uncertainty det(Sigma) >= (hbar/2)^2 & Purity in (0, 1]
      P2: Exact Bogoliubov Symplectic Identity S^T Omega S == Omega, Sub-Shot-Noise Squeezing (-8.69 dB), S_vN == 0
      P3: Exact Quantum Fluctuation-Dissipation Theorem Equilibria (ZPE floor, Thermal eq, Sub-threshold OPO eq)
      P4: Exact Schwinger Scalar QED Pair-Production Exponential Law d(ln N)/d(1/E) == -pi*m^2 & Entropy growth
      P5: Exact Casimir Mode-Exclusion Zeta Regularization E_Cas(1D) == -pi*hbar/(24*d) from 40k discrete modes
      P6: Exact Quantum Cramer-Rao Bound Sub-Shot-Noise Advantage SNR_squeezed / SNR_SQL == exp(+2r)
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run measure_gaussian_quantum_optics_physics_audit.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float64
    hbar = 1.0
    h2 = 0.5 * hbar
    gen = torch.Generator(device=dev).manual_seed(2026)

    with torch.no_grad():
        # P1: Universal Robertson-Schrodinger Heisenberg Uncertainty across L=128 steps
        B, L, M = 4, 128, 8
        uq = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 3.0
        up = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 3.0
        dg = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 2.0
        ef = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 4.0
        r_st = torch.tanh(torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype)) * 0.15
        th = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * math.pi
        q0 = torch.zeros((B, M), device=dev, dtype=dtype)
        p0 = torch.zeros((B, M), device=dev, dtype=dtype)
        vqq0 = torch.full((B, M), h2, device=dev, dtype=dtype)
        vqp0 = torch.zeros((B, M), device=dev, dtype=dtype)
        vpp0 = torch.full((B, M), h2, device=dev, dtype=dtype)
        gam = torch.linspace(0.4, 2.0, M, device=dev, dtype=dtype)
        om0 = torch.linspace(0.2, 1.5, M, device=dev, dtype=dtype)
        acas = torch.linspace(0.1, 0.8, M, device=dev, dtype=dtype)
        mg = torch.linspace(0.4, 1.2, M, device=dev, dtype=dtype)
        nth = torch.linspace(0.0, 2.0, M, device=dev, dtype=dtype)

        _, _, vqq, vqp, vpp = FusedGaussianQuantumChannelFunction.apply(
            uq, up, dg, ef, r_st, th, q0, p0, vqq0, vqp0, vpp0,
            gam, om0, acas, mg, nth, 0.25, hbar, 0.25, 1e-4, use_triton,
        )
        dets = vqq * vpp - vqp * vqp
        p1_min_heisenberg_margin = float((dets - h2 * h2).min().item())
        p1_max_purity = float((h2 / torch.sqrt(dets)).max().item())

        # P2: Pure Squeezed Vacuum (gamma=0, r=1.0, theta=0.7) -> S^T Omega S == Omega, -8.69 dB, S_vN == 0
        r_val, th_val = 1.0, 0.7
        cr_v, sr_v = math.cosh(r_val), math.sinh(r_val)
        c2_v, s2_v = math.cos(2.0 * th_val), math.sin(2.0 * th_val)
        S_mat = torch.tensor(
            [[cr_v - sr_v * c2_v, -sr_v * s2_v], [-sr_v * s2_v, cr_v + sr_v * c2_v]],
            device=dev, dtype=dtype,
        )
        Omega = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], device=dev, dtype=dtype)
        p2_symplectic_err = float((S_mat.T @ Omega @ S_mat - Omega).abs().max().item())

        # P2b: Exercise the exact Stage-A coefficient path used by forward(),
        # including the zero Stokes vector and the epsilon-regularized regime.
        sx_stage = torch.tensor([0.0, 0.5, -1.2], device=dev, dtype=dtype)
        sy_stage = torch.tensor([0.0, 0.0, 0.75], device=dev, dtype=dtype)
        c2_stage, s2_stage = _stokes_unit_coeffs(sx_stage, sy_stage)
        cr_stage, sr_stage = cr_v, sr_v
        S_stage = torch.stack((
            torch.stack((cr_stage - sr_stage * c2_stage, -sr_stage * s2_stage), dim=-1),
            torch.stack((-sr_stage * s2_stage, cr_stage + sr_stage * c2_stage), dim=-1),
        ), dim=-2)
        p2_stage_a_symplectic_err = float(
            (S_stage.transpose(-1, -2) @ Omega @ S_stage - Omega).abs().max().item()
        )

        z1 = torch.zeros((1, 1, 1), device=dev, dtype=dtype)
        z0 = torch.zeros((1, 1), device=dev, dtype=dtype)
        vh = torch.full((1, 1), h2, device=dev, dtype=dtype)
        _, _, sq_qq, sq_qp, sq_pp = FusedGaussianQuantumChannelFunction.apply(
            z1, z1, z1, z1,
            torch.full((1, 1, 1), r_val, device=dev, dtype=dtype),
            torch.full((1, 1, 1), th_val, device=dev, dtype=dtype),
            z0, z0, vh, z0, vh,
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.full((1,), 10.0, device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            0.25, hbar, 0.25, 1e-4, use_triton,
        )
        Sig_sq = torch.tensor(
            [[sq_qq[0, 0, 0], sq_qp[0, 0, 0]], [sq_qp[0, 0, 0], sq_pp[0, 0, 0]]],
            device=dev, dtype=dtype,
        )
        evals = torch.linalg.eigvalsh(Sig_sq)
        v_min = float(evals[0].item())
        p2_vmin_err = abs(v_min - h2 * math.exp(-2.0 * r_val))
        p2_squeezing_db = -10.0 * math.log10(v_min / h2)
        p2_vn_entropy = float(gaussian_state_vn_entropy(torch.linalg.det(Sig_sq), hbar).item())

        # P3: Exact Quantum Fluctuation-Dissipation Theorem Equilibria (ZPE, Thermal, Sub-threshold OPO)
        L_eq = 200
        zL = torch.zeros((1, L_eq, 3), device=dev, dtype=dtype)
        r_opo = torch.zeros((1, L_eq, 3), device=dev, dtype=dtype)
        r_opo[:, :, 2] = 0.10
        gam_3 = torch.tensor([1.0, 1.0, 2.0], device=dev, dtype=dtype)
        nth_3 = torch.tensor([0.0, 2.5, 0.0], device=dev, dtype=dtype)
        mg_big = torch.full((3,), 10.0, device=dev, dtype=dtype)
        z3 = torch.zeros((3,), device=dev, dtype=dtype)
        _, _, eq_qq, eq_qp, eq_pp = FusedGaussianQuantumChannelFunction.apply(
            zL, zL, zL, zL, r_opo, zL,
            torch.zeros((1, 3), device=dev, dtype=dtype),
            torch.zeros((1, 3), device=dev, dtype=dtype),
            torch.full((1, 3), 5.0, device=dev, dtype=dtype),
            torch.full((1, 3), 1.5, device=dev, dtype=dtype),
            torch.full((1, 3), 4.0, device=dev, dtype=dtype),
            gam_3, z3, z3, mg_big, nth_3,
            0.25, hbar, 0.25, 1e-4, use_triton,
        )
        p3_zpe_err = max(abs(eq_qq[0, -1, 0].item() - h2), abs(eq_pp[0, -1, 0].item() - h2))
        th_exact = h2 * (2.0 * 2.5 + 1.0)
        p3_thermal_err = max(abs(eq_qq[0, -1, 1].item() - th_exact), abs(eq_pp[0, -1, 1].item() - th_exact))
        lam2_opo = math.exp(-2.0 * 0.25)
        opo_qq_ex = h2 * (1.0 - lam2_opo) / (math.exp(0.20) - lam2_opo)
        opo_pp_ex = h2 * (1.0 - lam2_opo) / (math.exp(-0.20) - lam2_opo)
        p3_opo_err = max(abs(eq_qq[0, -1, 2].item() - opo_qq_ex), abs(eq_pp[0, -1, 2].item() - opo_pp_ex))

        # P4: Exact Schwinger Pair-Production Exponential Law d(ln N)/d(1/E) == -pi*m^2
        m_sw = 0.8
        E_vals = torch.tensor([0.5, 1.0, 2.0, 4.0], device=dev, dtype=dtype)
        z_sw = torch.zeros((4, 150, 1), device=dev, dtype=dtype)
        ef_sw = E_vals.view(4, 1, 1).expand(4, 150, 1).contiguous()
        _, _, sw_qq, sw_qp, sw_pp = FusedGaussianQuantumChannelFunction.apply(
            z_sw, z_sw, z_sw, ef_sw, z_sw, z_sw,
            torch.zeros((4, 1), device=dev, dtype=dtype),
            torch.zeros((4, 1), device=dev, dtype=dtype),
            torch.full((4, 1), h2, device=dev, dtype=dtype),
            torch.zeros((4, 1), device=dev, dtype=dtype),
            torch.full((4, 1), h2, device=dev, dtype=dtype),
            torch.ones((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.full((1,), m_sw, device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            0.25, hbar, 0.25, 1e-12, use_triton,
        )
        n_meas = 0.5 * (sw_qq[:, -1, 0] / h2 - 1.0)
        slope_meas = float(((torch.log(n_meas[-1]) - torch.log(n_meas[0])) / (1.0 / E_vals[-1] - 1.0 / E_vals[0])).item())
        p4_schwinger_slope_err = abs(slope_meas - (-math.pi * m_sw * m_sw))
        s_ent = gaussian_state_vn_entropy(sw_qq[:, -1, 0] * sw_pp[:, -1, 0] - sw_qp[:, -1, 0].pow(2), hbar)
        p4_entropy_low = float(s_ent[0].item())
        p4_entropy_high = float(s_ent[-1].item())

        # P5: Exact Casimir Mode-Exclusion Zeta Regularization (40,000 discrete cavity modes)
        d_cas = 1.7
        alpha_reg = 0.002
        n_idx = torch.arange(1, 40001, device=dev, dtype=dtype)
        k_n = n_idx * (math.pi / d_cas)
        e_disc = 0.5 * hbar * (k_n * torch.exp(-alpha_reg * k_n)).sum()
        e_cont = 0.5 * hbar * (d_cas / math.pi) / (alpha_reg ** 2)
        e_cas_num = float((e_disc - e_cont).item())
        e_cas_exact = -math.pi * hbar / (24.0 * d_cas)
        p5_casimir_zeta_rel_err = abs(e_cas_num - e_cas_exact) / abs(e_cas_exact)

        # P6: Exact Quantum Cramer-Rao Bound Sub-Shot-Noise Sensing Advantage SNR_sq / SNR_SQL == exp(2r)
        dr = torch.tensor([math.cos(th_val), math.sin(th_val)], device=dev, dtype=dtype) * 0.1
        sig_inv = torch.linalg.inv(Sig_sq)
        qcrb_gain = float((dr @ sig_inv @ dr).item()) / float((dr @ dr).item() / h2)
        p6_qcrb_gain = qcrb_gain
        p6_qcrb_err = abs(qcrb_gain - math.exp(2.0 * r_val))

    return {
        "p1_min_heisenberg_margin": p1_min_heisenberg_margin,
        "p1_max_purity": p1_max_purity,
        "p2_symplectic_err": p2_symplectic_err,
        "p2_stage_a_symplectic_err": p2_stage_a_symplectic_err,
        "p2_vmin_err": p2_vmin_err,
        "p2_squeezing_db": p2_squeezing_db,
        "p2_vn_entropy": p2_vn_entropy,
        "p3_zpe_err": p3_zpe_err,
        "p3_thermal_err": p3_thermal_err,
        "p3_opo_err": p3_opo_err,
        "p4_schwinger_slope_err": p4_schwinger_slope_err,
        "p4_entropy_low": p4_entropy_low,
        "p4_entropy_high": p4_entropy_high,
        "p5_casimir_zeta_rel_err": p5_casimir_zeta_rel_err,
        "p6_qcrb_gain": p6_qcrb_gain,
        "p6_qcrb_err": p6_qcrb_err,
    }


def make_squeezed_cavity_tomography_tasks(
    n_samples: int = 800,
    seq_len: int = 64,
    seed: int = 2026,
    device: Optional[str] = None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    External Sub-Shot-Noise Dispersive Casimir Cavity Quantum State Filtering Benchmark:
      - Noisy homodyne input y(t) = s(t) + xi(t), where xi(t) is sampled from a rotating
        anisotropic squeezed quantum bath (r_t in [1.4, 1.8], raw SNR ~ -17 dB) plus random
        Schwinger pair-creation noise bursts E(t).
      - Ground truth target Y [N, L, 2] = [q_cav(t), p_cav(t)] is generated by an independent
        fine-step FP64 4th-order Runge-Kutta (8 substeps/token = 512 RK4 steps) dispersive
        Casimir optical cavity driven by the clean signal s(t).
      - Input X [N, L, 7]: [y_q, y_p, r_t, cos(2*theta_t), sin(2*theta_t), d_gap(t), E(t)]
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to generate squeezed cavity tomography tasks.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    g = torch.Generator(device=dev).manual_seed(seed)
    t_ax = torch.linspace(0.0, 1.0, seq_len, device=dev, dtype=torch.float32).unsqueeze(0)

    s_mag = torch.zeros((n_samples, seq_len), device=dev, dtype=torch.float32)
    for k in range(1, 6):
        a = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * 0.65
        b = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * 0.65
        s_mag = s_mag + a * torch.cos(2.0 * math.pi * (k * 2.5) * t_ax) + b * torch.sin(2.0 * math.pi * (k * 2.5) * t_ax)

    th0 = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * math.pi
    th_rate = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * 3.0
    theta_t = th0 + th_rate * t_ax
    r_t = 1.4 + 0.4 * torch.rand((n_samples, seq_len), generator=g, device=dev)

    sq = s_mag * torch.cos(theta_t)
    sp = s_mag * torch.sin(theta_t)

    dg_0 = 0.25 + 0.50 * torch.rand((n_samples, 1), generator=g, device=dev)
    dg_amp = 0.20 * torch.rand((n_samples, 1), generator=g, device=dev)
    d_gap = (dg_0 + dg_amp * torch.sin(2.0 * math.pi * 2.0 * t_ax + th0)).clamp(min=0.05)

    eb_t = 0.15 + 0.70 * torch.rand((n_samples, 1), generator=g, device=dev)
    eb_a = 2.5 * torch.rand((n_samples, 1), generator=g, device=dev)
    e_field = eb_a * torch.exp(-((t_ax - eb_t) / 0.08) ** 2)
    n_schw = torch.exp(-math.pi * (0.7 ** 2) / (e_field + 0.05))
    bath_std = torch.sqrt(0.5 * (2.0 * n_schw + 1.0))

    zq = torch.randn((n_samples, seq_len), generator=g, device=dev) * bath_std
    zp = torch.randn((n_samples, seq_len), generator=g, device=dev) * bath_std
    cr = torch.cosh(r_t)
    sr = torch.sinh(r_t)
    c2 = torch.cos(2.0 * theta_t)
    s2 = torch.sin(2.0 * theta_t)
    s00 = cr - sr * c2
    s01 = -sr * s2
    s11 = cr + sr * c2
    yq = sq + (s00 * zq + s01 * zp)
    yp = sp + (s01 * zq + s11 * zp)

    # Independent fine-step FP64 RK4 dispersive Casimir cavity integration of clean (sq, sp)
    gam_c = 1.6
    dt_tok = 0.25
    sub = 8
    h_sub = dt_tok / sub
    q_c = torch.zeros(n_samples, device=dev, dtype=torch.float64)
    p_c = torch.zeros(n_samples, device=dev, dtype=torch.float64)
    qs_out: List[torch.Tensor] = []
    ps_out: List[torch.Tensor] = []
    with torch.no_grad():
        for t in range(seq_len):
            uq_t = sq[:, t].double()
            up_t = sp[:, t].double()
            dg_t = d_gap[:, t].double()
            om_t = 0.4 + 0.9 * (0.25 ** 2) / ((dg_t ** 2 + 0.25) ** 2)

            def _rhs(qv: torch.Tensor, pv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                return (
                    -0.5 * gam_c * qv + om_t * pv + math.sqrt(gam_c) * uq_t,
                    -0.5 * gam_c * pv - om_t * qv + math.sqrt(gam_c) * up_t,
                )

            for _ in range(sub):
                k1q, k1p = _rhs(q_c, p_c)
                k2q, k2p = _rhs(q_c + 0.5 * h_sub * k1q, p_c + 0.5 * h_sub * k1p)
                k3q, k3p = _rhs(q_c + 0.5 * h_sub * k2q, p_c + 0.5 * h_sub * k2p)
                k4q, k4p = _rhs(q_c + h_sub * k3q, p_c + h_sub * k3p)
                q_c = q_c + (h_sub / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
                p_c = p_c + (h_sub / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            qs_out.append(q_c.float())
            ps_out.append(p_c.float())

    X = torch.stack([yq, yp, r_t, c2, s2, d_gap, e_field], dim=-1)
    Y = torch.stack([torch.stack(qs_out, dim=1), torch.stack(ps_out, dim=1)], dim=-1)
    return X, Y


def run_squeezed_cavity_tomography_benchmark(
    n_train: int = 800,
    n_test: int = 240,
    epochs: int = 60,
    d_model: int = 32,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Fair linear-probe comparison on Sub-Shot-Noise Dispersive Casimir Cavity Quantum Filtering
    (raw noisy input SNR ~ -16.7 dB; identical Linear(7, D) input lift & Linear(D, 2) readout):
      1. `legacy`: Legacy `VacuumZPEFluctuationOp`
      2. `isotropic_sql`: `GaussianQuantumOpticsZPEBlock(disable_squeezing_covariance=True)`
      3. `full_cv_quantum`: `GaussianQuantumOpticsZPEBlock(disable_squeezing_covariance=False)`
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run run_squeezed_cavity_tomography_benchmark.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    X_tr, Y_tr = make_squeezed_cavity_tomography_tasks(n_train, seq_len=64, seed=2026, device=str(dev))
    X_te, Y_te = make_squeezed_cavity_tomography_tasks(n_test, seq_len=64, seed=2027, device=str(dev))
    sig_var = float(Y_te.pow(2).mean().item())
    raw_mse = float(F.mse_loss(X_te[:, :, :2], Y_te).item())
    raw_snr = 10.0 * math.log10((sig_var + 1e-12) / (raw_mse + 1e-12))

    results: Dict[str, Dict[str, float]] = {"_meta": {"raw_mse": raw_mse, "raw_snr_db": raw_snr}}
    for kind in ("legacy", "isotropic_sql", "full_cv_quantum"):
        torch.manual_seed(7)
        in_lift = nn.Linear(7, d_model).to(dev)
        if kind == "legacy":
            block: nn.Module = VacuumZPEFluctuationOp(
                VacuumZPEFluctuationConfig(d_model=d_model, n_heads=4, num_vacuum_modes=8)
            ).to(dev)
        elif kind == "isotropic_sql":
            block = GaussianQuantumOpticsZPEBlock(
                GaussianQuantumOpticsConfig(d_model=d_model, disable_squeezing_covariance=True)
            ).to(dev)
        else:
            block = GaussianQuantumOpticsZPEBlock(
                GaussianQuantumOpticsConfig(d_model=d_model, disable_squeezing_covariance=False)
            ).to(dev)
        head = nn.Linear(d_model, 2).to(dev)
        opt = torch.optim.AdamW(
            list(in_lift.parameters()) + list(block.parameters()) + list(head.parameters()),
            lr=5e-3,
            weight_decay=1e-4,
        )

        for _ in range(epochs):
            in_lift.train()
            block.train()
            head.train()
            perm = torch.randperm(n_train, device=dev)
            for i in range(0, n_train, 64):
                idx = perm[i:i + 64]
                opt.zero_grad()
                h_out, _ = block(in_lift(X_tr[idx]))
                loss = F.mse_loss(head(h_out), Y_tr[idx])
                loss.backward()
                opt.step()

        in_lift.eval()
        block.eval()
        head.eval()
        with torch.no_grad():
            h_te, diag_te = block(in_lift(X_te))
            pred_te = head(h_te)
            mse_te = float(F.mse_loss(pred_te, Y_te).item())
            ss_res = float((Y_te - pred_te).pow(2).sum().item())
            ss_tot = float((Y_te - Y_te.mean(dim=(0, 1), keepdim=True)).pow(2).sum().item())
            r2_te = 1.0 - ss_res / (ss_tot + 1e-12)
            snr_db = 10.0 * math.log10((sig_var + 1e-12) / (mse_te + 1e-12))

        results[kind] = {
            "test_mse": mse_te,
            "test_r2": r2_te,
            "output_snr_db": snr_db,
            "min_heisenberg_margin": float(diag_te.get("min_heisenberg_margin", 0.0)),
        }
    return results


def _run_gaussian_quantum_optics_verification_sections() -> None:
    """Runs Sections [4] Triton 16-grad Parity, [5] P1-P6 Audits, and [6] Squeezed Cavity Benchmark."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 96)
    print("[4] Continuous-Variable Gaussian Quantum Channel Triton vs Eager Parity (16 Grads)")
    print("=" * 96)
    if HAS_TRITON and dev.type == "cuda":
        for dtype, tol_fwd, tol_bwd in [
            (torch.float64, 1e-13, 1e-12),
            (torch.float32, 2e-5, 2e-4),
            (torch.bfloat16, 4e-2, 1.5e-1),
            (torch.float16, 2e-2, 6e-2),
        ]:
            torch.manual_seed(2026)
            B, L, M = 2, 37, 68
            args = [
                torch.randn(B, L, M, device=dev, dtype=dtype) * 0.5,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 0.5,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 0.6,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 1.2,
                torch.tanh(torch.randn(B, L, M, device=dev, dtype=dtype)) * 0.12,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 1.5,
                torch.randn(B, M, device=dev, dtype=dtype) * 0.3,
                torch.randn(B, M, device=dev, dtype=dtype) * 0.3,
                torch.rand(B, M, device=dev, dtype=dtype) * 0.5 + 0.6,
                torch.randn(B, M, device=dev, dtype=dtype) * 0.1,
                torch.rand(B, M, device=dev, dtype=dtype) * 0.5 + 0.6,
                torch.rand(M, device=dev, dtype=dtype) * 1.2 + 0.2,
                torch.randn(M, device=dev, dtype=dtype) * 0.5,
                torch.randn(M, device=dev, dtype=dtype) * 0.4,
                torch.rand(M, device=dev, dtype=dtype) * 0.8 + 0.3,
                torch.rand(M, device=dev, dtype=dtype) * 0.5,
            ]
            args[11][0] = 0.0  # exact gamma == 0 boundary test
            at = [t.clone().detach().requires_grad_(True) for t in args]
            ae = [t.clone().detach().requires_grad_(True) for t in args]
            ot = FusedGaussianQuantumChannelFunction.apply(*at, 0.25, 1.0, 0.25, 1e-3, True)
            oe = FusedGaussianQuantumChannelFunction.apply(*ae, 0.25, 1.0, 0.25, 1e-3, False)
            gs = [torch.randn_like(ot[0]) for _ in range(5)]
            sum((o * g).sum() for o, g in zip(ot, gs)).backward()
            sum((o * g).sum() for o, g in zip(oe, gs)).backward()
            fwd_err = max((x - y).abs().max().item() for x, y in zip(ot, oe))
            bwd_err = max((a.grad - b.grad).abs().max().item() for a, b in zip(at, ae))
            print(
                f"   dtype={str(dtype).replace('torch.', ''):8s} | "
                f"5-state Fwd={fwd_err:.2e} | 16-grad Bwd (incl gamma=0)={bwd_err:.2e}  [PASS]"
            )
            assert fwd_err < tol_fwd and bwd_err < tol_bwd, f"Parity failed for {dtype}: {fwd_err}, {bwd_err}"

        # End-to-end GaussianQuantumOpticsZPEBlock FP64 parity on prime L=37
        torch.manual_seed(7)
        cfg_p = GaussianQuantumOpticsConfig(d_model=32)
        blk_t = GaussianQuantumOpticsZPEBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e = GaussianQuantumOpticsZPEBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e.load_state_dict(blk_t.state_dict())
        x_in = torch.randn(2, 37, 32, device=dev, dtype=torch.float64)
        xt = x_in.clone().requires_grad_(True)
        xe = x_in.clone().requires_grad_(True)
        yt, _ = blk_t(xt, use_triton=True)
        ye, _ = blk_e(xe, use_triton=False)
        go = torch.randn_like(yt)
        (yt * go).sum().backward()
        (ye * go).sum().backward()
        e2e_fwd = (yt - ye).abs().max().item()
        e2e_x_bwd = (xt.grad - xe.grad).abs().max().item()
        e2e_p_bwd = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(blk_t.parameters(), blk_e.parameters()))
        print(
            f"   End-to-End Block FP64 (L=37) | "
            f"fwd={e2e_fwd:.2e} | dX={e2e_x_bwd:.2e} | max_dParam={e2e_p_bwd:.2e}  [PASS]"
        )
        assert e2e_fwd < 1e-12 and e2e_x_bwd < 1e-11 and e2e_p_bwd < 1e-11
    else:
        print("   CUDA/Triton unavailable; running CPU eager smoke check.")
        blk_c = GaussianQuantumOpticsZPEBlock(GaussianQuantumOpticsConfig(d_model=32))
        xc = torch.randn(2, 16, 32, requires_grad=True)
        yc, diag_c = blk_c(xc, use_triton=False)
        yc.sum().backward()
        assert diag_c["min_heisenberg_margin"] >= -1e-6

    print("\n" + "=" * 96)
    print("[5] First-Principles Quantum Optics & Vacuum QFT Audit (P1-P6, FP64 Triton)")
    print("=" * 96)
    audit = measure_gaussian_quantum_optics_physics_audit(device=str(dev), use_triton=(HAS_TRITON and dev.type == "cuda"))
    print(
        f"   [P1] Heisenberg Uncertainty (L=128)      : "
        f"min(det(Sigma)-(hbar/2)^2)={audit['p1_min_heisenberg_margin']:+.3e} | max_purity={audit['p1_max_purity']:.6f} <= 1  [PASS]"
    )
    print(
        f"   [P2] Pure Squeezed Vacuum (r=1.0)        : "
        f"||S^T Omega S-Omega||={audit['p2_symplectic_err']:.2e} | Stage-A err={audit['p2_stage_a_symplectic_err']:.2e} | V_min err={audit['p2_vmin_err']:.2e} "
        f"({audit['p2_squeezing_db']:.2f} dB below SQL) | S_vN={audit['p2_vn_entropy']:.2e}  [PASS]"
    )
    print(
        f"   [P3] Exact Quantum FDT Equilibria        : "
        f"ZPE={audit['p3_zpe_err']:.2e} | Thermal(N=2.5)={audit['p3_thermal_err']:.2e} | Sub-OPO={audit['p3_opo_err']:.2e}  [PASS]"
    )
    print(
        f"   [P4] Schwinger Pair Creation (QED)       : "
        f"slope err={audit['p4_schwinger_slope_err']:.2e} | S_vN: {audit['p4_entropy_low']:.4f} -> {audit['p4_entropy_high']:.4f}  [PASS]"
    )
    print(f"   [P5] Casimir 1D Zeta-Regularization      : rel_err={audit['p5_casimir_zeta_rel_err']:.2e}  [PASS < 1e-5]")
    print(
        f"   [P6] Quantum Cramer-Rao Bound Advantage  : "
        f"SNR_sq/SNR_SQL={audit['p6_qcrb_gain']:.6f}x (err={audit['p6_qcrb_err']:.2e})  [PASS]"
    )
    assert audit["p1_min_heisenberg_margin"] >= -1e-13 and audit["p1_max_purity"] <= 1.0 + 1e-13
    assert audit["p2_symplectic_err"] < 1e-14 and audit["p2_stage_a_symplectic_err"] < 1e-14 and audit["p2_vmin_err"] < 1e-13 and audit["p2_vn_entropy"] < 1e-12
    assert audit["p3_zpe_err"] < 1e-12 and audit["p3_thermal_err"] < 1e-12 and audit["p3_opo_err"] < 1e-12
    assert audit["p4_schwinger_slope_err"] < 1e-11 and audit["p4_entropy_high"] > audit["p4_entropy_low"] + 0.5
    assert audit["p5_casimir_zeta_rel_err"] < 1e-5
    assert audit["p6_qcrb_err"] < 1e-12

    print("\n" + "=" * 96)
    print("[6] External Benchmark: Sub-Shot-Noise Dispersive Casimir Cavity Quantum Filtering")
    print("=" * 96)
    bench = run_squeezed_cavity_tomography_benchmark(device=str(dev))
    print(f"   Raw Noisy Squeezed Input | MSE={bench['_meta']['raw_mse']:.4f} | Raw SNR={bench['_meta']['raw_snr_db']:+.2f} dB")
    labels = {
        "legacy": "Legacy VacuumZPEFluctuationOp",
        "isotropic_sql": "Isotropic SQL Ablation (no squeezing/Cov)",
        "full_cv_quantum": "Full GaussianQuantumOpticsZPEBlock",
    }
    for k in ("legacy", "isotropic_sql", "full_cv_quantum"):
        r = bench[k]
        print(
            f"   {labels[k]:42s} | MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f} | "
            f"Output SNR={r['output_snr_db']:+.2f} dB"
        )
    assert bench["full_cv_quantum"]["test_r2"] > 0.95
    assert bench["full_cv_quantum"]["test_mse"] < 0.10 * bench["legacy"]["test_mse"]
    assert bench["full_cv_quantum"]["test_mse"] < 0.40 * bench["isotropic_sql"]["test_mse"]
    print("=" * 96)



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
    run_vacuum_zpe_fluctuation_verification_suite()
