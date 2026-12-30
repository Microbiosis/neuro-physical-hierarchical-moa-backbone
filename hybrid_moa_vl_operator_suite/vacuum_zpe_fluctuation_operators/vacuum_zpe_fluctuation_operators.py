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
    causal: bool = False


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
    polarization_mode: str = "piecewise_fp16"
    fp16_safe_grad_clamp: bool = False

    def __post_init__(self) -> None:
        if self.polarization_mode not in ("piecewise_fp16", "smooth_mollified"):
            raise ValueError("polarization_mode must be 'piecewise_fp16' or 'smooth_mollified'")
        if not isinstance(self.fp16_safe_grad_clamp, bool):
            raise TypeError("fp16_safe_grad_clamp must be a bool")
        if isinstance(self.d_model, bool) or not isinstance(self.d_model, int) or self.d_model <= 0 or self.d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {self.d_model!r}.")
        if not math.isfinite(self.dt_step) or self.dt_step <= 0.0:
            raise ValueError(f"dt_step must be finite and positive, got {self.dt_step!r}.")
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            raise ValueError(f"hbar must be finite and positive, got {self.hbar!r}.")
        # Exact sub-threshold contraction bound for both mean and covariance maps:
        # |r_step| <= max_squeezing_frac * gamma * dt, lambda = exp(-0.5 * gamma * dt),
        # so lambda * exp(|r_step|) <= exp((max_squeezing_frac - 0.5) * gamma * dt) < 1
        # iff 0 <= max_squeezing_frac < 0.5.
        if not math.isfinite(self.max_squeezing_frac) or not (0.0 <= self.max_squeezing_frac < 0.5):
            raise ValueError(
                f"max_squeezing_frac must be finite and in [0, 0.5) for strict contraction, got {self.max_squeezing_frac!r}."
            )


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
            tl.store(GradOmegaZPE_ptr + row_id * D_MODEL + cols, d_omegazpe.to(GradOmegaZPE_ptr.dtype.element_ty), mask=mask)
            tl.store(GradRSqueeze_ptr + row_id * D_MODEL + cols, d_rsqueeze.to(GradRSqueeze_ptr.dtype.element_ty), mask=mask)
            tl.store(GradMGap_ptr + row_id * D_MODEL + cols, d_mgap.to(GradMGap_ptr.dtype.element_ty), mask=mask)
            tl.store(GradAlphaCas_ptr + row_id * D_MODEL + cols, d_alphacas.to(GradAlphaCas_ptr.dtype.element_ty), mask=mask)
            tl.store(GradBetaZPE_ptr + row_id * D_MODEL + cols, d_betazpe.to(GradBetaZPE_ptr.dtype.element_ty), mask=mask)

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
        GradGamma_ptr,  # [rows, M] partial in ACC
        GradOmega0_ptr, # [rows, M] partial in ACC
        GradAlphaCas_ptr, # [rows, M] partial in ACC
        GradMGap_ptr,   # [rows, M] partial in ACC
        GradNTh_ptr,    # [rows, M] partial in ACC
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
        Gaussian Quantum Channel. Zero extra HBM checkpoint buffers and one partial store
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

        # One independent partial per (b, block_m) for all 5 channel parameters
        acc_dgam = acc_dlam * (-0.5 * dt_v * lam)
        tl.store(GradGamma_ptr + b_idx * M_CH + cols, acc_dgam.to(GradGamma_ptr.dtype.element_ty), mask=mask)
        tl.store(GradOmega0_ptr + b_idx * M_CH + cols, acc_dom0.to(GradOmega0_ptr.dtype.element_ty), mask=mask)
        tl.store(GradAlphaCas_ptr + b_idx * M_CH + cols, acc_dacas.to(GradAlphaCas_ptr.dtype.element_ty), mask=mask)
        tl.store(GradMGap_ptr + b_idx * M_CH + cols, acc_dmg.to(GradMGap_ptr.dtype.element_ty), mask=mask)
        tl.store(GradNTh_ptr + b_idx * M_CH + cols, acc_dnth.to(GradNTh_ptr.dtype.element_ty), mask=mask)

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
        causal: bool = False,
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
        if causal:
            # 各步只保存新输入的归一化权重和当前模式摘要，无 L×L 序列矩阵。
            alphas = np.empty_like(scores_emit)
            summaries = np.empty((*scores_emit.shape, D), dtype=np.result_type(scores_emit, p))
            peak = scores_emit[:, :, 0]
            total = np.zeros_like(peak)
            accum = np.zeros_like(summaries[:, :, 0])
            for t in range(L):
                score = scores_emit[:, :, t]
                next_peak = np.maximum(peak, score)
                keep, weight = np.exp(peak - next_peak), np.exp(score - next_peak)
                total = keep * total + weight
                accum = keep[..., None] * accum + weight[..., None] * p[:, t, None, :]
                summaries[:, :, t] = accum / total[..., None]
                alphas[:, :, t] = weight / total
                peak = next_peak
            logits = np.einsum("bld,brld->blr", q, summaries) * scale
            weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
            attn_abs = weights / weights.sum(axis=-1, keepdims=True)
            b_gap = np.einsum("blr,brld->bld", attn_abs, summaries)
            return b_gap, {
                "q": q, "p": p, "vacuum_modes": vacuum_modes, "joint_qp": joint_qp,
                "attn_emit": alphas, "v_boson": summaries, "attn_abs": attn_abs,
                "scale": np.array(scale),
            }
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

        if v_boson.ndim == 4:
            d_attn = np.einsum("bld,brld->blr", grad_bgap, v_boson)
            ds = attn_abs * (d_attn - (d_attn * attn_abs).sum(-1, keepdims=True)) * scale
            d_q = np.einsum("blr,brld->bld", ds, v_boson)
            dv = (np.einsum("blr,bld->brld", attn_abs, grad_bgap)
                  + np.einsum("blr,bld->brld", ds, q))
            # 反向递推模式摘要及其对数配分函数，避免反向展开全前缀权重。
            carry = np.zeros_like(dv[:, :, 0])
            d_log_total = np.zeros_like(carry[..., 0])
            d_emit = np.empty_like(attn_emit)
            d_p = np.empty_like(d_q)
            for t in reversed(range(q.shape[1])):
                weight = attn_emit[:, :, t]
                carry += dv[:, :, t]
                d_p[:, t] = np.einsum("br,brd->bd", weight, carry)
                local = (carry * (p[:, t, None, :] - v_boson[:, :, t])).sum(-1)
                d_emit[:, :, t] = weight * (local + d_log_total)
                d_log_total -= d_emit[:, :, t]
                carry *= (1 - weight)[..., None]
            d_modes = np.einsum("brl,bld->rd", d_emit, joint_qp) * scale
            d_half = np.einsum("brl,rd->bld", d_emit, vacuum_modes) * (0.5 * scale)
            return {"d_q": d_q + d_half, "d_p": d_p + d_half, "d_modes": d_modes}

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



    def _prefix_pool(query, key, value, anchors, scale):
        """逐步更新每个锚点的归一化摘要，保留线性步数和稳定的指数范围。"""
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        logits = torch.einsum("rhd,blhd->blhr", anchors, key).to(dtype) * scale
        running_max = logits[:, 0].detach()
        total = torch.zeros_like(running_max)
        mixed = torch.zeros((*running_max.shape, value.size(-1)), dtype=dtype, device=query.device)
        outputs = []
        for t, score in enumerate(logits.unbind(dim=1)):
            peak = torch.maximum(running_max, score.detach())
            keep = (running_max - peak).exp()
            weight = (score - peak).exp()
            total = keep * total + weight
            mixed = keep[..., None] * mixed + weight[..., None] * value[:, t, :, None, :]
            summary = mixed / total[..., None]
            attention = (query[:, t, :, None, :] * summary).sum(-1) * scale
            outputs.append((attention.softmax(-1)[..., None] * summary).sum(-2))
            running_max = peak
        return torch.stack(outputs, dim=1).to(query.dtype)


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
                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                d_omegazpe = omega_zpe.new_empty((num_rows, *omega_zpe.shape), dtype=acc_dtype)
                d_rsqueeze = r_squeeze.new_empty((num_rows, *r_squeeze.shape), dtype=acc_dtype)
                d_mgap = m_gap.new_empty((num_rows, *m_gap.shape), dtype=acc_dtype)
                d_alphacas = alpha_cas.new_empty((num_rows, *alpha_cas.shape), dtype=acc_dtype)
                d_betazpe = beta_zpe.new_empty((num_rows, *beta_zpe.shape), dtype=acc_dtype)

                fused_vacuum_zpe_casimir_schwinger_bwd_kernel[grid](
                    grad_out.contiguous(), q, p, b_gap,
                    omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
                    d_q, d_p, d_bgap,
                    d_omegazpe, d_rsqueeze, d_mgap, d_alphacas, d_betazpe,
                    D, D_MODEL=D, eps_casimir=ctx.eps_casimir, eps_zpe_floor=ctx.eps_zpe_floor,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                d_omegazpe = d_omegazpe.sum(dim=0)
                d_rsqueeze = d_rsqueeze.sum(dim=0)
                d_mgap = d_mgap.sum(dim=0)
                d_alphacas = d_alphacas.sum(dim=0)
                d_betazpe = d_betazpe.sum(dim=0)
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
            if self.config.causal:
                b_gap = _prefix_pool(q_h, joint_qp, p_h, modes_h, scale).reshape(B, L, D)
            else:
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
                diagnostics = _LazyDiagDict({
                    "mean_vacuum_zpe_energy": e_vac.mean(),
                    "mean_casimir_pressure_kernel": w_cas.mean(),
                    "mean_schwinger_pair_rate": g_schw.mean(),
                })
            return out, diagnostics


    def gaussian_state_vn_entropy(det_sigma: torch.Tensor, hbar: float = 1.0) -> torch.Tensor:
        """Exact Von Neumann entropy S_vN of a 1-mode bosonic Gaussian state from det(Sigma)."""
        if not math.isfinite(hbar) or hbar <= 0.0:
            raise ValueError(f"hbar must be finite and positive, got {hbar!r}.")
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
            if not math.isfinite(dt_step) or dt_step <= 0.0:
                raise ValueError(f"dt_step must be finite and positive, got {dt_step!r}.")
            if not math.isfinite(hbar) or hbar <= 0.0:
                raise ValueError(f"hbar must be finite and positive, got {hbar!r}.")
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

                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                grad_gam = gam_c.new_empty((B, *gam_c.shape), dtype=acc_dtype)
                grad_om0 = om0_c.new_empty((B, *om0_c.shape), dtype=acc_dtype)
                grad_acas = acas_c.new_empty((B, *acas_c.shape), dtype=acc_dtype)
                grad_mg = mg_c.new_empty((B, *mg_c.shape), dtype=acc_dtype)
                grad_nth = nth_c.new_empty((B, *nth_c.shape), dtype=acc_dtype)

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
                grad_gam = grad_gam.sum(dim=0)
                grad_om0 = grad_om0.sum(dim=0)
                grad_acas = grad_acas.sum(dim=0)
                grad_mg = grad_mg.sum(dim=0)
                grad_nth = grad_nth.sum(dim=0)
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


    class _SafeHalfProjection(torch.autograd.Function):
        """在 FP32 中累加局部雅可比积，只在回写半精度投影时饱和。"""

        @staticmethod
        def forward(ctx, value):
            return value.float()

        @staticmethod
        def backward(ctx, grad):
            limit = torch.finfo(torch.float16).max
            return grad.clamp(-limit, limit).to(torch.float16)


    def _projection_coordinates(sx, sy, offset, safe):
        if sx.dtype == torch.float16 and safe:
            return _SafeHalfProjection.apply(sx) + offset, _SafeHalfProjection.apply(sy)
        dtype = torch.float64 if sx.dtype == torch.float64 else torch.float32
        return sx.to(dtype) + offset, sy.to(dtype)


    def _smooth_half_phase(sx, sy, offset):
        # 半角公式采用正的正则化分母。负半轴改写为共轭商，避免 ρ+x 消去。
        # 直接返回相位，避免方向角在低精度负半轴再次绕回。
        x, y = _projection_coordinates(sx, sy, offset, True)
        tau2 = torch.finfo(torch.float16).tiny ** 2
        q = x.square() + y.square()
        rho = torch.sqrt(q + tau2)
        denom = torch.where(x >= 0, rho + x, (y.square() + tau2) / (rho + x.abs()))
        return (q / (q + tau2)) * torch.atan2(y, denom)


    def _stokes_pair(sx: torch.Tensor, sy: torch.Tensor, offset: float = 0.0,
                     *, fp16_safe_grad_clamp=False):
        """在求方向和相位前处理未定义的偏振，避免对零半径求导。"""
        x, y = _projection_coordinates(sx, sy, offset, fp16_safe_grad_clamp)
        if sx.dtype == torch.float16:
            # 半精度投影的反向也会写回半精度。半径小于最小正规数时，
            # 沿用原点的固定方向和零方向梯度，其余位置保留真实导数。
            zero = x.square() + y.square() < torch.finfo(torch.float16).tiny ** 2
        else:
            zero = (x == 0) & (y == 0)
        x_out = x.masked_fill(zero, 1.0)
        y_out = y.masked_fill(zero, 0.0)
        if fp16_safe_grad_clamp and sx.dtype == torch.float16 and (x_out.requires_grad or y_out.requires_grad):
            fp16_max = float(torch.finfo(torch.float16).max)
            if x_out.requires_grad:
                x_out.register_hook(lambda g: torch.clamp(g, -fp16_max, fp16_max))
            if y_out.requires_grad:
                y_out.register_hook(lambda g: torch.clamp(g, -fp16_max, fp16_max))
        return x_out, y_out


    def _stokes_half_phase(sx: torch.Tensor, sy: torch.Tensor, *, offset: float = 0.0,
                           polarization_mode="piecewise_fp16", fp16_safe_grad_clamp=False):
        """半角相位与单位方向共用同一偏振约定。"""
        if polarization_mode == "smooth_mollified":
            return _smooth_half_phase(sx, sy, offset)
        if polarization_mode != "piecewise_fp16":
            raise ValueError("未知的 polarization_mode")
        x, y = _stokes_pair(sx, sy, offset, fp16_safe_grad_clamp=fp16_safe_grad_clamp)
        return 0.5 * torch.atan2(y, x)


    def _stokes_unit_coeffs(sx: torch.Tensor, sy: torch.Tensor, eps: float = 1e-8,
                            *, offset: float = 0.0, polarization_mode="piecewise_fp16",
                            fp16_safe_grad_clamp=False):
        """Return unit Stokes coefficients with a deterministic zero-vector limit.

        The epsilon keeps the first normalization finite at the origin; the second
        normalization restores c2^2+s2^2=1 so the induced squeezing matrix is exactly
        symplectic in real arithmetic.
        """
        if polarization_mode == "smooth_mollified":
            phase = 2 * _smooth_half_phase(sx, sy, offset)
            return phase.cos(), phase.sin()
        if polarization_mode != "piecewise_fp16":
            raise ValueError("未知的 polarization_mode")
        sx, sy = _stokes_pair(sx, sy, offset, fp16_safe_grad_clamp=fp16_safe_grad_clamp)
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
                c2_h, s2_h = _stokes_unit_coeffs(
                    sxh_r, syh_r, offset=1e-4, polarization_mode=self.config.polarization_mode,
                    fp16_safe_grad_clamp=self.config.fp16_safe_grad_clamp,
                )
                cr_h = torch.cosh(r_hom)
                sr_h = torch.sinh(r_hom)
                s00_h = cr_h - sr_h * c2_h
                s01_h = -sr_h * s2_h
                s11_h = cr_h + sr_h * c2_h
                uq = s00_h * uq_in + s01_h * up_in
                up = s01_h * uq_in + s11_h * up_in

                # Stage B: Sub-threshold OPO stability guarantee: lambda * exp(|r_step|) < 1
                if (
                    not math.isfinite(self.config.max_squeezing_frac)
                    or not (0.0 <= self.config.max_squeezing_frac < 0.5)
                ):
                    raise ValueError(
                        "max_squeezing_frac must be finite and in [0, 0.5) for strict contraction, "
                        f"got {self.config.max_squeezing_frac!r}."
                    )
                r_max = (self.config.max_squeezing_frac * gam * self.config.dt_step).view(1, 1, -1).clamp(max=0.45)
                r_step = r_max * torch.tanh(r_raw.to(acc_dtype))
                theta = _stokes_half_phase(
                    sx_r, sy_r, offset=1e-4, polarization_mode=self.config.polarization_mode,
                    fp16_safe_grad_clamp=self.config.fp16_safe_grad_clamp,
                )
                ef = ef_r.to(acc_dtype)

            # Initialize in exact pure vacuum state |0>: r_0 = 0, Sigma_0 = (hbar / 2) * I_2
            if not math.isfinite(self.config.hbar) or self.config.hbar <= 0.0:
                raise ValueError(f"hbar must be finite and positive, got {self.config.hbar!r}.")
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
                min_heis = (det_raw - h2 * h2).min()
                tr = vqq + vpp
                disc = torch.sqrt(((vqq - vpp).pow(2) + 4.0 * vqp.pow(2)).clamp(min=0.0))
                v_min = (0.5 * (tr - disc)).clamp(min=1e-12)
                sq_db = (-10.0 * torch.log10(v_min / h2)).max()
                vn_ent = gaussian_state_vn_entropy(det_safe, self.config.hbar).mean()
                diagnostics = _LazyDiagDict({
                    "min_heisenberg_margin": min_heis,
                    "mean_purity": (h2 / torch.sqrt(det_safe)).mean(),
                    "mean_vn_entropy": vn_ent,
                    "max_squeezing_db": sq_db,
                    "mean_gamma": gam.mean(),
                })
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












__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]
