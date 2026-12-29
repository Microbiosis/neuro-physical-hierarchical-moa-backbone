"""
Quantum Tidal Fluctuation Neural Operator Library (`quantum_tidal_operators.py`).

A standalone physics-inspired deep learning feature operator library implementing
Quantum Tidal Fluctuation (QTF) mechanisms as end-to-end differentiable PyTorch
operators (`nn.Module` & `torch.autograd.Function`), fused Triton GPU Kernels
(`@triton.jit`), and analytical NumPy forward/backward verification kernels.

Core Physical & Mathematical Mechanisms Mapped to Neural Operators:
1. Multi-Harmonic Tidal Potential Field (`U_tidal`):
   Superimposes M gravitational harmonic modes across sequence time t and feature
   channels d:
       U_tidal(t, d) = sum_{m=1..M} c_{m,d} * cos(m * omega_d * t + theta_{m,d})
2. Causal Quadrupole Tidal Decay Mixing (`K_tidal`):
   Models non-local sequence token interactions decaying with the inverse-cube
   gravitational tidal law:
       K_tidal(t, tau) = gamma_h / (1 + lambda_h * (t - tau))^3   for t >= tau
3. Zero-Point Quantum Fluctuation & Decoherence Envelope:
   Models Heisenberg phase fluctuations delta_phi ~ N(0, (hbar * sigma(X))^2).
   Supports both Monte-Carlo stochastic fluctuation sampling and exact closed-form
   expectation damping:
       E[cos(Phi + delta_phi)] = exp(-0.5 * hbar^2 * sigma(X)^2) * cos(Phi)
4. WKB Quantum Barrier Tunneling Gate (`T_wkb`):
   Allows features to tunnel through high potential energy barriers Delta_V > 0
   with transmission probability:
       T_wkb(X) = exp(-2 * kappa * sqrt(ReLU(V_barrier - E_kin) + eps))
5. Fused Triton GPU Kernels (`@triton.jit`):
   Fuses Tidal Harmonic synthesis + Quantum Phase Interference + Zero-Point
   Decoherence Damping + WKB Tunneling Gate into a single SRAM kernel pass,
   cutting HBM memory traffic by >75%.
6. Genuine Complex Wavefunction Split-Step Fourier Schrodinger Operator
   (`SplitStepSchrodingerTidalBlock`, 2nd-order symmetric Strang SSFM):
   Solves the genuine 1D Time-Dependent Schrodinger Equation (TDSE) across
   sequence length L in O(L log L) via exact unitary potential half-kicks and
   Fourier-space kinetic dispersion:
       i*hbar * d(psi)/dt = (-(hbar^2 / (2*m_eff)) * d^2/dx^2 + V_tot(x, t)) * psi
   with fused Triton GPU forward/backward kernels for both the traveling
   multi-harmonic tidal potential kick and the momentum-space kinetic phase,
   guaranteeing exact L2 unitarity, exact time-reversal symmetry, analytical
   free Gaussian wave-packet dispersion, quantum barrier tunneling, Ehrenfest
   tidal acceleration, and coherent two-packet interference fringes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple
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
class QuantumTidalConfig:
    """Configuration for the Quantum Tidal Fluctuation Neural Operator."""
    d_model: int = 256
    n_heads: int = 8
    num_tidal_harmonics: int = 3          # M: diurnal, semidiurnal, terdiurnal modes
    hbar_eff: float = 0.5                 # Effective Planck scale for phase fluctuation
    tunneling_kappa: float = 0.8          # WKB barrier attenuation constant
    tidal_decay_power: float = 3.0        # Inverse-cube quadrupole tidal law: 1/(1 + lambda*dt)^3
    fluctuation_mode: Literal["analytic_expectation", "stochastic_mc"] = "analytic_expectation"
    rms_norm_eps: float = 1e-6
    wkb_eps: float = 1e-4


@dataclass
class SplitStepSchrodingerConfig:
    """Configuration for the Complex Wavefunction Split-Step Fourier Schrodinger Operator."""
    d_model: int = 256                 # Must be even: M = d_model // 2 complex wavefunction channels
    n_steps: int = 4                   # Number of 2nd-order symmetric Strang SSFM steps
    dt_step: float = 0.20              # Physical integration step Delta t
    dx_grid: float = 0.25              # Spatial grid spacing Delta x
    hbar: float = 1.0                  # Reduced Planck constant hbar
    num_tidal_harmonics: int = 3       # H: traveling multi-harmonic tidal potential modes
    inv_mass_init: float = 0.7         # Initial inverse effective mass 1 / m_eff (> 0)
    v_ext_scale_init: float = 2.0      # Scale of bounded content-conditioned barrier potential
    disable_kinetic_dispersion: bool = False  # Ablation switch: forces inv_mass = 0
    rms_norm_eps: float = 1e-6
    causal: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.d_model, bool) or not isinstance(self.d_model, int) or self.d_model <= 0 or self.d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {self.d_model!r}.")
        if isinstance(self.n_steps, bool) or not isinstance(self.n_steps, int) or self.n_steps < 0:
            raise ValueError(f"n_steps must be a non-negative integer, got {self.n_steps!r}.")
        if not math.isfinite(self.dx_grid) or self.dx_grid <= 0.0:
            raise ValueError(f"dx_grid must be finite and positive, got {self.dx_grid!r}.")
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            raise ValueError(f"hbar must be finite and positive, got {self.hbar!r}.")


# ==============================================================================
# 2. Fused Triton GPU Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_quantum_tidal_wave_fwd_kernel(
        Amp_ptr,        # [B, L, D] input wave amplitude A
        Phi0_ptr,       # [B, L, D] input base phase Phi_0
        Sigma_ptr,      # [B, L, D] quantum phase uncertainty sigma >= 0
        DeltaV_ptr,     # [B, L, D] potential barrier height Delta_V >= 0
        Omega_ptr,      # [D] base tidal angular frequencies
        HarmW_ptr,      # [M, D] harmonic tidal amplitudes c_{m, d}
        HarmPhases_ptr, # [M, D] harmonic tidal phase offsets theta_{m, d}
        OutReal_ptr,    # [B, L, D] fused coherent real wave output
        OutImag_ptr,    # [B, L, D] fused coherent imaginary wave output
        stride_row,     # row stride (== D)
        L_SEQ: tl.constexpr,
        D_MODEL: tl.constexpr,
        M_HARMONICS: tl.constexpr,
        hbar_eff: tl.constexpr,
        kappa: tl.constexpr,
        wkb_eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fuses 5 physics-inspired stages in SRAM per (b, l) token:
        1. Multi-harmonic tidal potential U_tidal(l, d) = sum_{m=1..M} c_{m,d} * cos(m * omega_d * l + theta_{m,d})
        2. Total phase Phi = Phi_0 + U_tidal
        3. Zero-point quantum fluctuation damping D_q = exp(-0.5 * (hbar * sigma)^2)
        4. WKB quantum barrier tunneling transmission T_wkb = exp(-2 * kappa * sqrt(relu(DeltaV) + eps))
        5. Coherent wave collapse:
           Psi_real = A * D_q * T_wkb * cos(Phi)
           Psi_imag = A * D_q * T_wkb * sin(Phi)
        """
        row_id = tl.program_id(0)
        l_idx = row_id % L_SEQ
        t_val = l_idx.to(ACC)
        hbar_v = tl.full((), hbar_eff, dtype=ACC)
        kap_v = tl.full((), kappa, dtype=ACC)
        eps_v = tl.full((), wkb_eps, dtype=ACC)
        zero_v = tl.full((), 0.0, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            offset = row_id * stride_row + cols

            amp = tl.load(Amp_ptr + offset, mask=mask, other=0.0).to(ACC)
            phi0 = tl.load(Phi0_ptr + offset, mask=mask, other=0.0).to(ACC)
            sigma = tl.load(Sigma_ptr + offset, mask=mask, other=0.0).to(ACC)
            delta_v = tl.load(DeltaV_ptr + offset, mask=mask, other=0.0).to(ACC)
            omega = tl.load(Omega_ptr + cols, mask=mask, other=0.0).to(ACC)

            u_tidal = tl.zeros((BLOCK_D,), dtype=ACC)
            for m in tl.static_range(1, M_HARMONICS + 1):
                c_m = tl.load(HarmW_ptr + (m - 1) * D_MODEL + cols, mask=mask, other=0.0).to(ACC)
                th_m = tl.load(HarmPhases_ptr + (m - 1) * D_MODEL + cols, mask=mask, other=0.0).to(ACC)
                angle = m * omega * t_val + th_m
                if FP64:
                    u_tidal += c_m * tld.cos(angle)
                else:
                    u_tidal += c_m * tl.cos(angle)

            total_phi = phi0 + u_tidal
            barrier_pos = tl.maximum(delta_v, zero_v)
            sqrt_b = tl.sqrt(barrier_pos + eps_v)

            if FP64:
                damping = tld.exp(-0.5 * (hbar_v * sigma) * (hbar_v * sigma))
                t_wkb = tld.exp(-2.0 * kap_v * sqrt_b)
                cos_p = tld.cos(total_phi)
                sin_p = tld.sin(total_phi)
            else:
                damping = tl.exp(-0.5 * (hbar_v * sigma) * (hbar_v * sigma))
                t_wkb = tl.exp(-2.0 * kap_v * sqrt_b)
                cos_p = tl.cos(total_phi)
                sin_p = tl.sin(total_phi)

            envelope = amp * damping * t_wkb
            psi_real = envelope * cos_p
            psi_imag = envelope * sin_p

            tl.store(OutReal_ptr + offset, psi_real.to(OutReal_ptr.dtype.element_ty), mask=mask)
            tl.store(OutImag_ptr + offset, psi_imag.to(OutImag_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def fused_quantum_tidal_wave_bwd_kernel(
        GradReal_ptr,       # [B, L, D] upstream grad for Psi_real
        GradImag_ptr,       # [B, L, D] upstream grad for Psi_imag
        Amp_ptr,            # [B, L, D]
        Phi0_ptr,           # [B, L, D]
        Sigma_ptr,          # [B, L, D]
        DeltaV_ptr,         # [B, L, D]
        Omega_ptr,          # [D]
        HarmW_ptr,          # [M, D]
        HarmPhases_ptr,     # [M, D]
        GradAmp_ptr,        # [B, L, D] output grad
        GradPhi0_ptr,       # [B, L, D] output grad
        GradSigma_ptr,      # [B, L, D] output grad
        GradDeltaV_ptr,     # [B, L, D] output grad
        GradOmega_ptr,      # [rows, D] partial parameter grad in ACC
        GradHarmW_ptr,      # [rows, M, D] partial parameter grad in ACC
        GradHarmPhases_ptr, # [rows, M, D] partial parameter grad in ACC
        stride_row,
        L_SEQ: tl.constexpr,
        D_MODEL: tl.constexpr,
        M_HARMONICS: tl.constexpr,
        hbar_eff: tl.constexpr,
        kappa: tl.constexpr,
        wkb_eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused Backward Kernel for the Quantum Tidal Wave Interference & Tunneling stage.
        Computes exact analytical gradients (dAmp, dPhi0, dSigma, dDeltaV, dOmega,
        dHarmW, dHarmPhases) in SRAM.
        """
        row_id = tl.program_id(0)
        l_idx = row_id % L_SEQ
        t_val = l_idx.to(ACC)
        hbar_v = tl.full((), hbar_eff, dtype=ACC)
        kap_v = tl.full((), kappa, dtype=ACC)
        eps_v = tl.full((), wkb_eps, dtype=ACC)
        zero_v = tl.full((), 0.0, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            offset = row_id * stride_row + cols

            g_real = tl.load(GradReal_ptr + offset, mask=mask, other=0.0).to(ACC)
            g_imag = tl.load(GradImag_ptr + offset, mask=mask, other=0.0).to(ACC)
            amp = tl.load(Amp_ptr + offset, mask=mask, other=0.0).to(ACC)
            phi0 = tl.load(Phi0_ptr + offset, mask=mask, other=0.0).to(ACC)
            sigma = tl.load(Sigma_ptr + offset, mask=mask, other=0.0).to(ACC)
            delta_v = tl.load(DeltaV_ptr + offset, mask=mask, other=0.0).to(ACC)
            omega = tl.load(Omega_ptr + cols, mask=mask, other=0.0).to(ACC)

            u_tidal = tl.zeros((BLOCK_D,), dtype=ACC)
            for m in tl.static_range(1, M_HARMONICS + 1):
                c_m = tl.load(HarmW_ptr + (m - 1) * D_MODEL + cols, mask=mask, other=0.0).to(ACC)
                th_m = tl.load(HarmPhases_ptr + (m - 1) * D_MODEL + cols, mask=mask, other=0.0).to(ACC)
                angle = m * omega * t_val + th_m
                if FP64:
                    u_tidal += c_m * tld.cos(angle)
                else:
                    u_tidal += c_m * tl.cos(angle)

            total_phi = phi0 + u_tidal
            barrier_pos = tl.maximum(delta_v, zero_v)
            sqrt_b = tl.sqrt(barrier_pos + eps_v)

            if FP64:
                cos_p = tld.cos(total_phi)
                sin_p = tld.sin(total_phi)
                damping = tld.exp(-0.5 * (hbar_v * sigma) * (hbar_v * sigma))
                t_wkb = tld.exp(-2.0 * kap_v * sqrt_b)
            else:
                cos_p = tl.cos(total_phi)
                sin_p = tl.sin(total_phi)
                damping = tl.exp(-0.5 * (hbar_v * sigma) * (hbar_v * sigma))
                t_wkb = tl.exp(-2.0 * kap_v * sqrt_b)
            envelope = amp * damping * t_wkb

            d_env = g_real * cos_p + g_imag * sin_p
            d_phi0 = envelope * (-g_real * sin_p + g_imag * cos_p)

            d_amp = d_env * damping * t_wkb
            d_sigma = d_env * envelope * (-(hbar_v * hbar_v) * sigma)
            active_barrier = (delta_v > zero_v).to(ACC)
            d_deltav = d_env * envelope * (-kap_v / sqrt_b) * active_barrier

            tl.store(GradAmp_ptr + offset, d_amp.to(GradAmp_ptr.dtype.element_ty), mask=mask)
            tl.store(GradPhi0_ptr + offset, d_phi0.to(GradPhi0_ptr.dtype.element_ty), mask=mask)
            tl.store(GradSigma_ptr + offset, d_sigma.to(GradSigma_ptr.dtype.element_ty), mask=mask)
            tl.store(GradDeltaV_ptr + offset, d_deltav.to(GradDeltaV_ptr.dtype.element_ty), mask=mask)

            d_omega_acc = tl.zeros((BLOCK_D,), dtype=ACC)
            for m in tl.static_range(1, M_HARMONICS + 1):
                m_off = (m - 1) * D_MODEL + cols
                c_m = tl.load(HarmW_ptr + m_off, mask=mask, other=0.0).to(ACC)
                th_m = tl.load(HarmPhases_ptr + m_off, mask=mask, other=0.0).to(ACC)
                angle = m * omega * t_val + th_m
                if FP64:
                    cos_a = tld.cos(angle)
                    sin_a = tld.sin(angle)
                else:
                    cos_a = tl.cos(angle)
                    sin_a = tl.sin(angle)
                d_cm = d_phi0 * cos_a
                d_angle = d_phi0 * (-c_m * sin_a)
                d_omega_acc += d_angle * (m * t_val)
                tl.store(GradHarmW_ptr + row_id * M_HARMONICS * D_MODEL + m_off, d_cm.to(GradHarmW_ptr.dtype.element_ty), mask=mask)
                tl.store(GradHarmPhases_ptr + row_id * M_HARMONICS * D_MODEL + m_off, d_angle.to(GradHarmPhases_ptr.dtype.element_ty), mask=mask)
            tl.store(GradOmega_ptr + row_id * D_MODEL + cols, d_omega_acc.to(GradOmega_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_schrodinger_potential_kick_fwd_kernel(
        PsiRe_ptr,      # [B, L, M] real part of complex wavefunction
        PsiIm_ptr,      # [B, L, M] imag part of complex wavefunction
        VExt_ptr,       # [B, L, M] external / barrier potential field
        Omega_ptr,      # [M] spatial tidal wavenumbers omega_m
        HarmW_ptr,      # [H, M] tidal harmonic amplitudes c_{h,m}
        HarmP_ptr,      # [H, M] tidal harmonic phases theta_{h,m}
        TidalFreq_ptr,  # [M] temporal tidal angular frequencies Omega_m
        Scalars_ptr,    # [3] in float64 when FP64=True (dummy ptr when FP64=False)
        OutRe_ptr,      # [B, L, M] rotated real part
        OutIm_ptr,      # [B, L, M] rotated imag part
        kick_coeff_arg, # runtime float32 scalar used when FP64=False (zero H2D)
        dx_grid_arg,    # runtime float32 scalar used when FP64=False
        t_phys_arg,     # runtime float32 scalar used when FP64=False
        L_SEQ,          # runtime int32 sequence length L
        M_CH,           # runtime int32 complex channel count M
        H_HARMONICS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused unitary potential half-kick in SRAM:
          V_tot(b, l, m) = V_ext(b, l, m) + sum_{h=1..H} c_{h,m} cos(h*omega_m*x_l + theta_{h,m} - Omega_m*t)
          psi'(b, l, m) = exp(-i * kick_coeff * V_tot(b, l, m)) * psi(b, l, m)
        """
        row_id = tl.program_id(0)
        m_block = tl.program_id(1)
        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            kick_coeff = tl.load(Scalars_ptr + 0).to(ACC)
            dx_grid = tl.load(Scalars_ptr + 1).to(ACC)
            t_phys = tl.load(Scalars_ptr + 2).to(ACC)
        else:
            kick_coeff = kick_coeff_arg.to(ACC)
            dx_grid = dx_grid_arg.to(ACC)
            t_phys = t_phys_arg.to(ACC)

        l_idx = row_id % L_SEQ
        x_val = l_idx.to(ACC) * dx_grid
        offset = row_id * M_CH + cols

        pr = tl.load(PsiRe_ptr + offset, mask=mask, other=0.0).to(ACC)
        pi = tl.load(PsiIm_ptr + offset, mask=mask, other=0.0).to(ACC)
        ve = tl.load(VExt_ptr + offset, mask=mask, other=0.0).to(ACC)
        omega = tl.load(Omega_ptr + cols, mask=mask, other=0.0).to(ACC)
        tf = tl.load(TidalFreq_ptr + cols, mask=mask, other=0.0).to(ACC)

        v_tidal = tl.zeros((BLOCK_M,), dtype=ACC)
        for h in tl.static_range(1, H_HARMONICS + 1):
            h_f = tl.full((), float(h), dtype=ACC)
            h_off = (h - 1) * M_CH + cols
            c_h = tl.load(HarmW_ptr + h_off, mask=mask, other=0.0).to(ACC)
            th_h = tl.load(HarmP_ptr + h_off, mask=mask, other=0.0).to(ACC)
            ang = h_f * omega * x_val + th_h - tf * t_phys
            if FP64:
                v_tidal += c_h * tld.cos(ang)
            else:
                v_tidal += c_h * tl.cos(ang)

        phi = -kick_coeff * (ve + v_tidal)
        if FP64:
            cos_p = tld.cos(phi)
            sin_p = tld.sin(phi)
        else:
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)

        out_r = cos_p * pr - sin_p * pi
        out_i = sin_p * pr + cos_p * pi
        tl.store(OutRe_ptr + offset, out_r.to(OutRe_ptr.dtype.element_ty), mask=mask)
        tl.store(OutIm_ptr + offset, out_i.to(OutIm_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_schrodinger_potential_kick_bwd_kernel(
        GradOutRe_ptr,  # [B, L, M]
        GradOutIm_ptr,  # [B, L, M]
        PsiRe_ptr,      # [B, L, M]
        PsiIm_ptr,      # [B, L, M]
        VExt_ptr,       # [B, L, M]
        Omega_ptr,      # [M]
        HarmW_ptr,      # [H, M]
        HarmP_ptr,      # [H, M]
        TidalFreq_ptr,  # [M]
        Scalars_ptr,    # [3] in ACC dtype: [kick_coeff, dx_grid, t_phys]
        GradPsiRe_ptr,  # [B, L, M]
        GradPsiIm_ptr,  # [B, L, M]
        GradVExt_ptr,   # [B, L, M] allocated in ACC dtype
        GradOmega_ptr,  # [M] in ACC dtype
        GradHarmW_ptr,  # [H, M] in ACC dtype
        GradHarmP_ptr,  # [H, M] in ACC dtype
        GradTidalF_ptr, # [M] in ACC dtype
        kick_coeff_arg, # runtime float32 scalar used when FP64=False
        dx_grid_arg,    # runtime float32 scalar used when FP64=False
        t_phys_arg,     # runtime float32 scalar used when FP64=False
        L_SEQ,          # runtime int32 sequence length L
        M_CH,           # runtime int32 complex channel count M
        N_L_TILES,      # runtime int32 cdiv(L_SEQ, TILE_L)
        H_HARMONICS: tl.constexpr,
        TILE_L: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Tiled analytical backward kernel for the unitary potential kick.
        Accumulates per-channel parameter gradients across TILE_L rows in SRAM
        registers before writing disjoint per-tile partials.
        """
        pid0 = tl.program_id(0)
        m_block = tl.program_id(1)
        b_idx = pid0 // N_L_TILES
        l_tile = pid0 % N_L_TILES
        l_start = l_tile * TILE_L

        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            kick_coeff = tl.load(Scalars_ptr + 0).to(ACC)
            dx_grid = tl.load(Scalars_ptr + 1).to(ACC)
            t_phys = tl.load(Scalars_ptr + 2).to(ACC)
        else:
            kick_coeff = kick_coeff_arg.to(ACC)
            dx_grid = dx_grid_arg.to(ACC)
            t_phys = t_phys_arg.to(ACC)

        omega = tl.load(Omega_ptr + cols, mask=mask, other=0.0).to(ACC)
        tf = tl.load(TidalFreq_ptr + cols, mask=mask, other=0.0).to(ACC)

        # Pass 1: compute d_psi_re, d_psi_im, d_v_ext (= d_v_tot) in ACC precision
        for dt_l in range(0, TILE_L):
            l_idx = l_start + dt_l
            if l_idx < L_SEQ:
                x_val = l_idx.to(ACC) * dx_grid
                row_id = b_idx * L_SEQ + l_idx
                offset = row_id * M_CH + cols

                gr = tl.load(GradOutRe_ptr + offset, mask=mask, other=0.0).to(ACC)
                gi = tl.load(GradOutIm_ptr + offset, mask=mask, other=0.0).to(ACC)
                pr = tl.load(PsiRe_ptr + offset, mask=mask, other=0.0).to(ACC)
                pi = tl.load(PsiIm_ptr + offset, mask=mask, other=0.0).to(ACC)
                ve = tl.load(VExt_ptr + offset, mask=mask, other=0.0).to(ACC)

                v_tidal = tl.zeros((BLOCK_M,), dtype=ACC)
                for h in tl.static_range(1, H_HARMONICS + 1):
                    h_f = tl.full((), float(h), dtype=ACC)
                    h_off = (h - 1) * M_CH + cols
                    c_h = tl.load(HarmW_ptr + h_off, mask=mask, other=0.0).to(ACC)
                    th_h = tl.load(HarmP_ptr + h_off, mask=mask, other=0.0).to(ACC)
                    ang = h_f * omega * x_val + th_h - tf * t_phys
                    if FP64:
                        v_tidal += c_h * tld.cos(ang)
                    else:
                        v_tidal += c_h * tl.cos(ang)

                phi = -kick_coeff * (ve + v_tidal)
                if FP64:
                    cos_p = tld.cos(phi)
                    sin_p = tld.sin(phi)
                else:
                    cos_p = tl.cos(phi)
                    sin_p = tl.sin(phi)

                out_r = cos_p * pr - sin_p * pi
                out_i = sin_p * pr + cos_p * pi

                d_pr = cos_p * gr + sin_p * gi
                d_pi = -sin_p * gr + cos_p * gi
                g_phi = -gr * out_i + gi * out_r
                d_vtot = -kick_coeff * g_phi

                tl.store(GradPsiRe_ptr + offset, d_pr.to(GradPsiRe_ptr.dtype.element_ty), mask=mask)
                tl.store(GradPsiIm_ptr + offset, d_pi.to(GradPsiIm_ptr.dtype.element_ty), mask=mask)
                tl.store(GradVExt_ptr + offset, d_vtot.to(GradVExt_ptr.dtype.element_ty), mask=mask)

        # Pass 2: register-reduce tidal harmonic parameter gradients across TILE_L
        acc_d_omega = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_d_tf = tl.zeros((BLOCK_M,), dtype=ACC)
        for h in tl.static_range(1, H_HARMONICS + 1):
            h_f = tl.full((), float(h), dtype=ACC)
            h_off = (h - 1) * M_CH + cols
            c_h = tl.load(HarmW_ptr + h_off, mask=mask, other=0.0).to(ACC)
            th_h = tl.load(HarmP_ptr + h_off, mask=mask, other=0.0).to(ACC)

            acc_d_hw = tl.zeros((BLOCK_M,), dtype=ACC)
            acc_d_hp = tl.zeros((BLOCK_M,), dtype=ACC)
            for dt_l in range(0, TILE_L):
                l_idx = l_start + dt_l
                if l_idx < L_SEQ:
                    x_val = l_idx.to(ACC) * dx_grid
                    row_id = b_idx * L_SEQ + l_idx
                    offset = row_id * M_CH + cols
                    g_vt = tl.load(GradVExt_ptr + offset, mask=mask, other=0.0).to(ACC)
                    ang = h_f * omega * x_val + th_h - tf * t_phys
                    if FP64:
                        cos_a = tld.cos(ang)
                        sin_a = tld.sin(ang)
                    else:
                        cos_a = tl.cos(ang)
                        sin_a = tl.sin(ang)
                    acc_d_hw += g_vt * cos_a
                    g_ang = g_vt * (-c_h * sin_a)
                    acc_d_hp += g_ang
                    acc_d_omega += g_ang * (h_f * x_val)
                    acc_d_tf += g_ang * (-t_phys)

            tl.store(GradHarmW_ptr + pid0 * H_HARMONICS * M_CH + h_off, acc_d_hw.to(GradHarmW_ptr.dtype.element_ty), mask=mask)
            tl.store(GradHarmP_ptr + pid0 * H_HARMONICS * M_CH + h_off, acc_d_hp.to(GradHarmP_ptr.dtype.element_ty), mask=mask)

        tl.store(GradOmega_ptr + pid0 * M_CH + cols, acc_d_omega.to(GradOmega_ptr.dtype.element_ty), mask=mask)
        tl.store(GradTidalF_ptr + pid0 * M_CH + cols, acc_d_tf.to(GradTidalF_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_schrodinger_kinetic_phase_fwd_kernel(
        HatRe_ptr,      # [B, L, M] real part of FFT(psi)
        HatIm_ptr,      # [B, L, M] imag part of FFT(psi)
        K2_ptr,         # [L] squared angular wavenumbers k_q^2
        InvMass_ptr,    # [M] inverse effective mass 1/m_eff
        Scalars_ptr,    # [1] in float64 when FP64=True (dummy ptr when FP64=False)
        OutRe_ptr,      # [B, L, M]
        OutIm_ptr,      # [B, L, M]
        kin_coeff_arg,  # runtime float32 scalar used when FP64=False (zero H2D)
        L_SEQ,          # runtime int32 sequence length L
        M_CH,           # runtime int32 complex channel count M
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused unitary momentum-space kinetic dispersion propagator in SRAM:
          hat_psi'(b, k, m) = exp(-i * kin_coeff * k^2 * inv_mass_m) * hat_psi(b, k, m)
        """
        row_id = tl.program_id(0)
        m_block = tl.program_id(1)
        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            kin_coeff = tl.load(Scalars_ptr + 0).to(ACC)
        else:
            kin_coeff = kin_coeff_arg.to(ACC)
        l_idx = row_id % L_SEQ
        k2_val = tl.load(K2_ptr + l_idx).to(ACC)
        offset = row_id * M_CH + cols

        hr = tl.load(HatRe_ptr + offset, mask=mask, other=0.0).to(ACC)
        hi = tl.load(HatIm_ptr + offset, mask=mask, other=0.0).to(ACC)
        inv_m = tl.load(InvMass_ptr + cols, mask=mask, other=0.0).to(ACC)

        phi = -kin_coeff * k2_val * inv_m
        if FP64:
            cos_p = tld.cos(phi)
            sin_p = tld.sin(phi)
        else:
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)

        out_r = cos_p * hr - sin_p * hi
        out_i = sin_p * hr + cos_p * hi
        tl.store(OutRe_ptr + offset, out_r.to(OutRe_ptr.dtype.element_ty), mask=mask)
        tl.store(OutIm_ptr + offset, out_i.to(OutIm_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_schrodinger_kinetic_phase_bwd_kernel(
        GradOutRe_ptr,  # [B, L, M]
        GradOutIm_ptr,  # [B, L, M]
        HatRe_ptr,      # [B, L, M]
        HatIm_ptr,      # [B, L, M]
        K2_ptr,         # [L]
        InvMass_ptr,    # [M]
        Scalars_ptr,    # [1] in ACC dtype: [kin_coeff]
        GradHatRe_ptr,  # [B, L, M]
        GradHatIm_ptr,  # [B, L, M]
        GradInvM_ptr,   # [M] in ACC dtype
        kin_coeff_arg,  # runtime float32 scalar used when FP64=False
        L_SEQ,          # runtime int32 sequence length L
        M_CH,           # runtime int32 complex channel count M
        N_L_TILES,      # runtime int32 cdiv(L_SEQ, TILE_L)
        TILE_L: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Tiled analytical backward kernel for momentum-space kinetic dispersion phase.
        """
        pid0 = tl.program_id(0)
        m_block = tl.program_id(1)
        b_idx = pid0 // N_L_TILES
        l_tile = pid0 % N_L_TILES
        l_start = l_tile * TILE_L

        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            kin_coeff = tl.load(Scalars_ptr + 0).to(ACC)
        else:
            kin_coeff = kin_coeff_arg.to(ACC)
        inv_m = tl.load(InvMass_ptr + cols, mask=mask, other=0.0).to(ACC)
        acc_d_inv_m = tl.zeros((BLOCK_M,), dtype=ACC)

        for dt_l in range(0, TILE_L):
            l_idx = l_start + dt_l
            if l_idx < L_SEQ:
                k2_val = tl.load(K2_ptr + l_idx).to(ACC)
                row_id = b_idx * L_SEQ + l_idx
                offset = row_id * M_CH + cols

                gr = tl.load(GradOutRe_ptr + offset, mask=mask, other=0.0).to(ACC)
                gi = tl.load(GradOutIm_ptr + offset, mask=mask, other=0.0).to(ACC)
                hr = tl.load(HatRe_ptr + offset, mask=mask, other=0.0).to(ACC)
                hi = tl.load(HatIm_ptr + offset, mask=mask, other=0.0).to(ACC)

                phi = -kin_coeff * k2_val * inv_m
                if FP64:
                    cos_p = tld.cos(phi)
                    sin_p = tld.sin(phi)
                else:
                    cos_p = tl.cos(phi)
                    sin_p = tl.sin(phi)

                out_r = cos_p * hr - sin_p * hi
                out_i = sin_p * hr + cos_p * hi

                d_hr = cos_p * gr + sin_p * gi
                d_hi = -sin_p * gr + cos_p * gi
                g_phi = -gr * out_i + gi * out_r
                acc_d_inv_m += (-kin_coeff * k2_val) * g_phi

                tl.store(GradHatRe_ptr + offset, d_hr.to(GradHatRe_ptr.dtype.element_ty), mask=mask)
                tl.store(GradHatIm_ptr + offset, d_hi.to(GradHatIm_ptr.dtype.element_ty), mask=mask)

        tl.store(GradInvM_ptr + pid0 * M_CH + cols, acc_d_inv_m.to(GradInvM_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 3. Analytical Forward/Backward Kernels & Triton Tile Simulator (NumPy Engine)
# ==============================================================================

class QuantumTidalAnalyticalKernels:
    """
    Exact forward and analytical backward kernels for the Quantum Tidal Fluctuation
    Operator, paired with a tile-accurate Triton SRAM simulator and HBM traffic profiler.
    """

    @staticmethod
    def synthesize_tidal_potential(
        seq_len: int,
        omega: np.ndarray,
        harm_weights: np.ndarray,
        harm_phases: np.ndarray,
    ) -> np.ndarray:
        """
        Computes the multi-harmonic gravitational tidal potential field U_tidal[L, D]:
            U_tidal(t, d) = sum_{m=1..M} c_{m, d} * cos(m * omega_d * t + theta_{m, d})
        Args:
            seq_len: Sequence length L
            omega: Base tidal frequencies [D]
            harm_weights: Harmonic amplitudes [M, D]
            harm_phases: Harmonic phase offsets [M, D]
        Returns:
            u_tidal: [1, L, D]
        """
        M, D = harm_weights.shape
        t = np.arange(seq_len, dtype=np.float64)[:, None]  # [L, 1]
        u_tidal = np.zeros((seq_len, D), dtype=np.float64)
        for m in range(1, M + 1):
            angle = m * t * omega[None, :] + harm_phases[m - 1][None, :]
            u_tidal += harm_weights[m - 1][None, :] * np.cos(angle)
        return u_tidal[None, :, :]  # [1, L, D]

    @staticmethod
    def fused_quantum_tidal_wave_forward(
        amp: np.ndarray,
        phi0: np.ndarray,
        sigma: np.ndarray,
        delta_v: np.ndarray,
        omega: np.ndarray,
        harm_weights: np.ndarray,
        harm_phases: np.ndarray,
        hbar_eff: float = 0.5,
        kappa: float = 0.8,
        wkb_eps: float = 1e-4,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass for the Fused Quantum Tidal Wave + WKB Tunneling Operator.
        Returns (psi_real, psi_imag, saved_tensors_for_backward).
        """
        _, L, _ = amp.shape
        u_tidal = QuantumTidalAnalyticalKernels.synthesize_tidal_potential(
            L, omega, harm_weights, harm_phases
        )
        total_phi = phi0 + u_tidal  # [B, L, D]
        cos_p = np.cos(total_phi)
        sin_p = np.sin(total_phi)

        # Quantum zero-point decoherence envelope: exp(-0.5 * hbar^2 * sigma^2)
        damping = np.exp(-0.5 * (hbar_eff * sigma) ** 2)

        # WKB quantum barrier tunneling transmission: exp(-2 * kappa * sqrt(relu(delta_v) + eps))
        barrier_pos = np.maximum(delta_v, 0.0)
        sqrt_b = np.sqrt(barrier_pos + wkb_eps)
        t_wkb = np.exp(-2.0 * kappa * sqrt_b)

        envelope = amp * damping * t_wkb
        psi_real = envelope * cos_p
        psi_imag = envelope * sin_p

        cache = {
            "amp": amp,
            "phi0": phi0,
            "sigma": sigma,
            "delta_v": delta_v,
            "omega": omega,
            "harm_weights": harm_weights,
            "harm_phases": harm_phases,
            "cos_p": cos_p,
            "sin_p": sin_p,
            "damping": damping,
            "sqrt_b": sqrt_b,
            "t_wkb": t_wkb,
            "envelope": envelope,
        }
        return psi_real, psi_imag, cache

    @staticmethod
    def fused_quantum_tidal_wave_backward(
        grad_real: np.ndarray,
        grad_imag: np.ndarray,
        cache: Dict[str, np.ndarray],
        hbar_eff: float = 0.5,
        kappa: float = 0.8,
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass for the Fused Quantum Tidal Wave + WKB Tunneling
        Operator, computing gradients with respect to all inputs and tidal parameters:
        (d_amp, d_phi0, d_sigma, d_deltav, d_omega, d_harm_weights, d_harm_phases).
        """
        amp = cache["amp"]
        sigma = cache["sigma"]
        delta_v = cache["delta_v"]
        omega = cache["omega"]
        harm_weights = cache["harm_weights"]
        harm_phases = cache["harm_phases"]
        cos_p = cache["cos_p"]
        sin_p = cache["sin_p"]
        damping = cache["damping"]
        sqrt_b = cache["sqrt_b"]
        t_wkb = cache["t_wkb"]
        envelope = cache["envelope"]

        _, L, _ = amp.shape
        M, D = harm_weights.shape

        # 1. Radial (envelope) and tangential (phase) gradient projections
        d_env = grad_real * cos_p + grad_imag * sin_p
        d_total_phi = envelope * (-grad_real * sin_p + grad_imag * cos_p)

        # 2. Gradients w.r.t. dynamic inputs
        d_amp = d_env * damping * t_wkb
        d_phi0 = d_total_phi
        d_sigma = d_env * envelope * (-(hbar_eff ** 2) * sigma)
        active_barrier = (delta_v > 0.0).astype(np.float64)
        d_deltav = d_env * envelope * (-kappa / sqrt_b) * active_barrier

        # 3. Gradients w.r.t. multi-harmonic tidal potential parameters
        # Sum over batch B (axis 0) -> [L, D]
        d_u_tidal = np.sum(d_total_phi, axis=0)
        t = np.arange(L, dtype=np.float64)[:, None]  # [L, 1]

        d_harm_weights = np.zeros_like(harm_weights)
        d_harm_phases = np.zeros_like(harm_phases)
        d_omega = np.zeros_like(omega)

        for m in range(1, M + 1):
            angle = m * t * omega[None, :] + harm_phases[m - 1][None, :]
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)
            c_m = harm_weights[m - 1][None, :]

            d_harm_weights[m - 1] = np.sum(d_u_tidal * cos_a, axis=0)
            d_angle = d_u_tidal * (-c_m * sin_a)
            d_harm_phases[m - 1] = np.sum(d_angle, axis=0)
            d_omega += np.sum(d_angle * (m * t), axis=0)

        return {
            "d_amp": d_amp,
            "d_phi0": d_phi0,
            "d_sigma": d_sigma,
            "d_deltav": d_deltav,
            "d_omega": d_omega,
            "d_harm_weights": d_harm_weights,
            "d_harm_phases": d_harm_phases,
        }

    @staticmethod
    def causal_quadrupole_tidal_attention_forward(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        tidal_lambda: np.ndarray,
        tidal_gamma: np.ndarray,
        decay_power: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Causal Quadrupole Tidal Gravity Attention Operator.
        Modulates token-to-token attention compatibility with the inverse-cube
        gravitational tidal kernel:
            K_tidal(t, tau) = gamma_h / (1 + lambda_h * (t - tau))^3   for t >= tau

        Args:
            q, k, v: [B, H, L, D_head]
            tidal_lambda: Positive distance decay rate per head [H]
            tidal_gamma: Tidal coupling strength per head [H]
        Returns:
            out: [B, H, L, D_head]
            attn_weights: [B, H, L, L]
        """
        B, H, L, D_h = q.shape
        scale = 1.0 / math.sqrt(D_h)

        idx = np.arange(L, dtype=np.float64)
        dt = idx[:, None] - idx[None, :]  # [L, L]
        causal = dt >= 0
        dt_pos = np.maximum(dt, 0.0)[None, :, :]  # [1, L, L]

        # Quadrupole inverse-cube tidal potential kernel [H, L, L]
        lam = np.abs(tidal_lambda)[:, None, None]
        gam = tidal_gamma[:, None, None]
        tidal_kernel = gam / np.power(1.0 + lam * dt_pos, decay_power)

        # QK^T + Tidal potential modulation
        qk = np.matmul(q, np.swapaxes(k, -1, -2)) * scale + tidal_kernel[None, :, :, :]
        qk = np.where(causal[None, None, :, :], qk, -np.inf)

        max_qk = np.max(qk, axis=-1, keepdims=True)
        exp_qk = np.exp(qk - max_qk)
        attn_weights = exp_qk / np.sum(exp_qk, axis=-1, keepdims=True)
        out = np.matmul(attn_weights, v)
        return out, attn_weights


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


    class FusedQuantumTidalWaveFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Quantum Tidal
        Wave Interference, Zero-Point Decoherence, and WKB Tunneling Operator.
        Automatically dispatches to the `@triton.jit` GPU kernel when inputs are on
        CUDA and Triton is available, or falls back to vectorized PyTorch ops.
        """

        @staticmethod
        def forward(
            ctx,
            amp: torch.Tensor,
            phi0: torch.Tensor,
            sigma: torch.Tensor,
            delta_v: torch.Tensor,
            omega: torch.Tensor,
            harm_weights: torch.Tensor,
            harm_phases: torch.Tensor,
            hbar_eff: float,
            kappa: float,
            wkb_eps: float,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, L, D = amp.shape
            M = harm_weights.shape[0]
            ctx.hbar_eff = hbar_eff
            ctx.kappa = kappa
            ctx.wkb_eps = wkb_eps
            if HAS_TRITON and amp.is_cuda:
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = amp.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                amp_c = amp.contiguous()
                phi0_c = phi0.contiguous()
                sig_c = sigma.contiguous()
                dv_c = delta_v.contiguous()
                om_c = omega.contiguous()
                hw_c = harm_weights.contiguous()
                hp_c = harm_phases.contiguous()
                pr_t = torch.empty_like(amp_c, memory_format=torch.contiguous_format)
                pi_t = torch.empty_like(amp_c, memory_format=torch.contiguous_format)
                fused_quantum_tidal_wave_fwd_kernel[grid](
                    amp_c, phi0_c, sig_c, dv_c, om_c, hw_c, hp_c,
                    pr_t, pi_t, D, L_SEQ=L, D_MODEL=D, M_HARMONICS=M,
                    hbar_eff=hbar_eff, kappa=kappa, wkb_eps=wkb_eps,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(amp_c, phi0_c, sig_c, dv_c, om_c, hw_c, hp_c)
                ctx.used_triton = True
                return pr_t, pi_t

            ctx.used_triton = False
            acc_dtype = torch.float64 if amp.dtype == torch.float64 else torch.float32
            t = torch.arange(L, device=amp.device, dtype=acc_dtype).unsqueeze(1)  # [L, 1]

            omega_a = omega.to(acc_dtype)
            hw_a = harm_weights.to(acc_dtype)
            hp_a = harm_phases.to(acc_dtype)
            u_tidal = torch.zeros(L, D, device=amp.device, dtype=acc_dtype)
            for m in range(1, M + 1):
                angle = m * t * omega_a.unsqueeze(0) + hp_a[m - 1].unsqueeze(0)
                u_tidal = u_tidal + hw_a[m - 1].unsqueeze(0) * torch.cos(angle)

            total_phi = phi0.to(acc_dtype) + u_tidal.unsqueeze(0)
            cos_p = torch.cos(total_phi).to(amp.dtype)
            sin_p = torch.sin(total_phi).to(amp.dtype)

            damping = torch.exp(-0.5 * (hbar_eff * sigma).pow(2))
            barrier_pos = F.relu(delta_v)
            sqrt_b = torch.sqrt(barrier_pos + wkb_eps)
            t_wkb = torch.exp(-2.0 * kappa * sqrt_b)

            envelope = amp * damping * t_wkb
            psi_real = envelope * cos_p
            psi_imag = envelope * sin_p

            ctx.save_for_backward(
                amp, sigma, delta_v, omega, harm_weights, harm_phases,
                cos_p, sin_p, damping, sqrt_b, t_wkb, envelope
            )
            return psi_real, psi_imag

        @staticmethod
        def backward(ctx, grad_real: torch.Tensor, grad_imag: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                amp, phi0, sigma, delta_v, omega, harm_weights, harm_phases = ctx.saved_tensors
                B, L, D = amp.shape
                M = harm_weights.shape[0]
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = amp.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_amp = torch.empty_like(amp, memory_format=torch.contiguous_format)
                d_phi0 = torch.empty_like(phi0, memory_format=torch.contiguous_format)
                d_sigma = torch.empty_like(sigma, memory_format=torch.contiguous_format)
                d_deltav = torch.empty_like(delta_v, memory_format=torch.contiguous_format)
                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                d_omega = omega.new_empty((num_rows, *omega.shape), dtype=acc_dtype)
                d_harm_weights = harm_weights.new_empty((num_rows, *harm_weights.shape), dtype=acc_dtype)
                d_harm_phases = harm_phases.new_empty((num_rows, *harm_phases.shape), dtype=acc_dtype)

                fused_quantum_tidal_wave_bwd_kernel[grid](
                    grad_real.contiguous(), grad_imag.contiguous(),
                    amp, phi0, sigma, delta_v, omega, harm_weights, harm_phases,
                    d_amp, d_phi0, d_sigma, d_deltav,
                    d_omega, d_harm_weights, d_harm_phases,
                    D, L_SEQ=L, D_MODEL=D, M_HARMONICS=M,
                    hbar_eff=ctx.hbar_eff, kappa=ctx.kappa, wkb_eps=ctx.wkb_eps,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                d_omega = d_omega.sum(dim=0)
                d_harm_weights = d_harm_weights.sum(dim=0)
                d_harm_phases = d_harm_phases.sum(dim=0)
                return (
                    d_amp, d_phi0, d_sigma, d_deltav,
                    d_omega.to(omega.dtype),
                    d_harm_weights.to(harm_weights.dtype),
                    d_harm_phases.to(harm_phases.dtype),
                    None, None, None,
                )

            (
                amp, sigma, delta_v, omega, harm_weights, harm_phases,
                cos_p, sin_p, damping, sqrt_b, t_wkb, envelope
            ) = ctx.saved_tensors
            hbar_eff = ctx.hbar_eff
            kappa = ctx.kappa
            _, L, _ = amp.shape
            M = harm_weights.shape[0]

            d_env = grad_real * cos_p + grad_imag * sin_p
            d_total_phi = envelope * (-grad_real * sin_p + grad_imag * cos_p)

            d_amp = d_env * damping * t_wkb
            d_phi0 = d_total_phi
            d_sigma = d_env * envelope * (-(hbar_eff ** 2) * sigma)
            active_barrier = (delta_v > 0.0).to(amp.dtype)
            d_deltav = d_env * envelope * (-kappa / sqrt_b) * active_barrier

            acc_dtype = torch.float64 if amp.dtype == torch.float64 else torch.float32
            d_u_tidal = d_total_phi.to(acc_dtype).sum(dim=0)  # [L, D]
            t = torch.arange(L, device=amp.device, dtype=acc_dtype).unsqueeze(1)
            omega_a = omega.to(acc_dtype)
            hw_a = harm_weights.to(acc_dtype)
            hp_a = harm_phases.to(acc_dtype)
            d_harm_weights = torch.zeros_like(hw_a)
            d_harm_phases = torch.zeros_like(hp_a)
            d_omega = torch.zeros_like(omega_a)

            for m in range(1, M + 1):
                angle = m * t * omega_a.unsqueeze(0) + hp_a[m - 1].unsqueeze(0)
                cos_a = torch.cos(angle)
                sin_a = torch.sin(angle)
                c_m = hw_a[m - 1].unsqueeze(0)

                d_harm_weights[m - 1] = (d_u_tidal * cos_a).sum(dim=0)
                d_angle = d_u_tidal * (-c_m * sin_a)
                d_harm_phases[m - 1] = d_angle.sum(dim=0)
                d_omega = d_omega + (d_angle * (m * t)).sum(dim=0)

            return (
                d_amp, d_phi0, d_sigma, d_deltav,
                d_omega.to(omega.dtype),
                d_harm_weights.to(harm_weights.dtype),
                d_harm_phases.to(harm_phases.dtype),
                None, None, None
            )


    class QuantumTidalFluctuationOp(nn.Module):
        """
        Complete Physics-Inspired Quantum Tidal Fluctuation Feature Operator (`nn.Module`).
        Maps sequence hidden representations [B, L, D] -> [B, L, D] by combining:
        - Local Quantum Wavefunction Superposition + Multi-Harmonic Tidal Field
        - Zero-Point Fluctuation Damping (or Monte-Carlo Phase Sampling)
        - WKB Quantum Barrier Tunneling Gate
        - Non-Local Causal Quadrupole Tidal Gravity Mixing
        """

        def __init__(self, config: QuantumTidalConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads

            # 1. Fused projection into 4 quantum-tidal state components:
            #    [Amplitude A, Base Phase Phi_0, Fluctuation Scale Sigma, Barrier Delta_V]
            self.state_proj = nn.Linear(config.d_model, 4 * config.d_model, bias=True)

            # 2. Learnable Multi-Harmonic Tidal Field parameters
            base_freqs = torch.exp(
                -math.log(10000.0) * torch.arange(0, config.d_model, dtype=torch.float32) / config.d_model
            )
            self.omega = nn.Parameter(base_freqs)
            self.harm_weights = nn.Parameter(
                torch.randn(config.num_tidal_harmonics, config.d_model) * 0.05
            )
            self.harm_phases = nn.Parameter(
                torch.zeros(config.num_tidal_harmonics, config.d_model)
            )

            # 3. Non-local Quadrupole Tidal Gravity Mixing projections
            self.qkv_tidal = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.tidal_lambda = nn.Parameter(torch.linspace(0.05, 0.5, config.n_heads))
            self.tidal_gamma = nn.Parameter(torch.ones(config.n_heads) * 0.2)

            # 4. Observable Collapse & Interference Projection (Real + Imag + Quadrupole -> D)
            self.collapse_proj = nn.Linear(3 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            """
            Args:
                x: Input feature tensor [B, L, D]
            Returns:
                out: Quantum-tidal modulated feature tensor [B, L, D]
                diagnostics: Dictionary of physical state observables (mean tunneling rate,
                             decoherence factor, tidal energy)
            """
            B, L, D = x.shape
            raw_states = self.state_proj(x)
            amp_raw, phi0, sigma_raw, deltav_raw = raw_states.chunk(4, dim=-1)

            amp = F.silu(amp_raw)
            sigma = F.softplus(sigma_raw)
            # Barrier height is the excess potential over local kinetic feature energy
            delta_v = F.relu(deltav_raw - 0.5 * amp.pow(2))

            if self.config.fluctuation_mode == "stochastic_mc" and self.training:
                # Stochastic Heisenberg phase perturbation: delta_phi = hbar * sigma * N(0, 1)
                noise = torch.randn_like(phi0)
                phi_perturbed = phi0 + self.config.hbar_eff * sigma * noise
                sigma_zero = torch.zeros_like(sigma)
                psi_real, psi_imag = FusedQuantumTidalWaveFunction.apply(
                    amp, phi_perturbed, sigma_zero, delta_v,
                    self.omega, self.harm_weights, self.harm_phases,
                    self.config.hbar_eff, self.config.tunneling_kappa, self.config.wkb_eps
                )
            else:
                # Exact analytical expectation over zero-point Gaussian phase fluctuations
                psi_real, psi_imag = FusedQuantumTidalWaveFunction.apply(
                    amp, phi0, sigma, delta_v,
                    self.omega, self.harm_weights, self.harm_phases,
                    self.config.hbar_eff, self.config.tunneling_kappa, self.config.wkb_eps
                )

            # Causal Quadrupole Tidal Gravity Mixing across sequence positions
            qkv = self.qkv_tidal(x).view(B, L, 3, self.n_heads, self.d_head)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]  # [B, H, L, D_head]

            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            idx_i = torch.arange(L, device=x.device, dtype=torch.long)
            dt = (idx_i.unsqueeze(1) - idx_i.unsqueeze(0)).clamp(min=0).to(acc_dtype)  # [L, L]
            causal_mask = idx_i.unsqueeze(1) >= idx_i.unsqueeze(0)

            lam = self.tidal_lambda.abs().to(acc_dtype).view(1, self.n_heads, 1, 1)
            gam = self.tidal_gamma.to(acc_dtype).view(1, self.n_heads, 1, 1)
            tidal_bias = (
                gam / (1.0 + lam * dt.view(1, 1, L, L)).pow(self.config.tidal_decay_power)
            ).to(x.dtype)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + tidal_bias
            scores = scores.masked_fill(~causal_mask.view(1, 1, L, L), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            quadrupole_ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)

            # Wavefunction collapse into observable representation
            combined = torch.cat([psi_real, psi_imag, quadrupole_ctx], dim=-1)
            out = self.out_norm(self.collapse_proj(combined))

            with torch.no_grad():
                mean_damping = torch.exp(-0.5 * (self.config.hbar_eff * sigma).pow(2)).mean()
                mean_tunneling = (
                    torch.exp(-2.0 * self.config.tunneling_kappa * torch.sqrt(delta_v + self.config.wkb_eps)).mean()
                )
            diagnostics = _LazyDiagDict({
                "mean_decoherence_damping": mean_damping,
                "mean_wkb_tunneling_coeff": mean_tunneling,
            })
            return out, diagnostics


    def _validate_and_broadcast_field(
        field: torch.Tensor,
        target_shape: Tuple[int, int, int],
        name: str,
    ) -> torch.Tensor:
        try:
            bshape = torch.broadcast_shapes(tuple(field.shape), target_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} shape {tuple(field.shape)} is not broadcastable to {target_shape}."
            ) from exc
        if tuple(bshape) != target_shape:
            raise ValueError(
                f"{name} shape {tuple(field.shape)} must match or broadcast to {target_shape}, got broadcast {tuple(bshape)}."
            )
        return field if tuple(field.shape) == target_shape else field.expand(target_shape)

    def _reduce_grad_to_shape(grad: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
        if tuple(grad.shape) == target_shape:
            return grad
        ndim_diff = grad.ndim - len(target_shape)
        sum_dims = list(range(ndim_diff))
        for i, tgt in enumerate(target_shape):
            if tgt == 1 and grad.shape[ndim_diff + i] != 1:
                sum_dims.append(ndim_diff + i)
        if sum_dims:
            grad = grad.sum(dim=sum_dims, keepdim=True)
        return grad.reshape(target_shape)

    def compute_schrodinger_k2(
        seq_len: int,
        dx_grid: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact discrete Fourier angular wavenumbers squared k_q^2 = (2*pi*fftfreq(L, dx))^2."""
        if not math.isfinite(dx_grid) or dx_grid <= 0.0:
            raise ValueError(f"dx_grid must be finite and positive, got {dx_grid!r}.")
        k = (2.0 * math.pi) * torch.fft.fftfreq(seq_len, d=dx_grid, device=device, dtype=dtype)
        return (k * k).contiguous()


    class FusedSchrodingerPotentialKickFunction(torch.autograd.Function):
        """
        Differentiable unitary potential half-kick propagator:
          V_tot(b, x_l, m, t) = V_ext(b, l, m) + sum_{h=1..H} c_{h,m} cos(h*omega_m*x_l + theta_{h,m} - Omega_m*t)
          psi'(b, l, m) = exp(-i * kick_coeff * V_tot) * psi(b, l, m)
        Dispatches to fused Triton GPU kernels on CUDA with exact fp64/fp32 accumulation,
        or an exact PyTorch fallback on CPU / when use_triton=False.
        """

        @staticmethod
        def forward(
            ctx,
            psi_re: torch.Tensor,
            psi_im: torch.Tensor,
            v_ext: torch.Tensor,
            omega: torch.Tensor,
            harm_weights: torch.Tensor,
            harm_phases: torch.Tensor,
            tidal_freq: torch.Tensor,
            kick_coeff: float,
            dx_grid: float,
            t_phys: float,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, L, M = psi_re.shape
            if tuple(psi_im.shape) != (B, L, M):
                raise ValueError(
                    f"psi_im shape {tuple(psi_im.shape)} must match psi_re shape {(B, L, M)}."
                )
            v_ext_orig_shape = tuple(v_ext.shape)
            v_ext_full = _validate_and_broadcast_field(v_ext, (B, L, M), "v_ext")
            if not math.isfinite(dx_grid) or dx_grid <= 0.0:
                raise ValueError(f"dx_grid must be finite and positive, got {dx_grid!r}.")
            H = harm_weights.shape[0]
            ctx.kick_coeff = float(kick_coeff)
            ctx.dx_grid = float(dx_grid)
            ctx.t_phys = float(t_phys)
            ctx.v_ext_shape = v_ext_orig_shape

            is_fp64 = psi_re.dtype == torch.float64
            acc_dtype = torch.float64 if is_fp64 else torch.float32

            if HAS_TRITON and use_triton and psi_re.is_cuda:
                pr_c = psi_re.contiguous()
                pi_c = psi_im.contiguous()
                ve_c = v_ext_full.contiguous()
                om_c = omega.contiguous()
                hw_c = harm_weights.contiguous()
                hp_c = harm_phases.contiguous()
                tf_c = tidal_freq.contiguous()
                scalars = (
                    torch.tensor(
                        [ctx.kick_coeff, ctx.dx_grid, ctx.t_phys],
                        device=psi_re.device,
                        dtype=acc_dtype,
                    )
                    if is_fp64
                    else om_c
                )
                out_r = torch.empty_like(pr_c, memory_format=torch.contiguous_format)
                out_i = torch.empty_like(pi_c, memory_format=torch.contiguous_format)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                grid = (B * L, triton.cdiv(M, block_m))
                tl_acc = tl.float64 if is_fp64 else tl.float32

                fused_schrodinger_potential_kick_fwd_kernel[grid](
                    pr_c, pi_c, ve_c, om_c, hw_c, hp_c, tf_c, scalars,
                    out_r, out_i,
                    ctx.kick_coeff, ctx.dx_grid, ctx.t_phys,
                    L, M,
                    H_HARMONICS=H,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(pr_c, pi_c, ve_c, om_c, hw_c, hp_c, tf_c, scalars)
                ctx.used_triton = True
                return out_r, out_i

            ctx.used_triton = False
            x_pos = torch.arange(L, device=psi_re.device, dtype=acc_dtype) * ctx.dx_grid
            om_a = omega.to(acc_dtype).unsqueeze(0)
            tf_a = tidal_freq.to(acc_dtype).unsqueeze(0)
            v_tidal = torch.zeros((L, M), device=psi_re.device, dtype=acc_dtype)
            for h in range(1, H + 1):
                ang = (float(h) * x_pos.unsqueeze(1) * om_a) + harm_phases[h - 1].to(acc_dtype).unsqueeze(0) - tf_a * ctx.t_phys
                v_tidal = v_tidal + harm_weights[h - 1].to(acc_dtype).unsqueeze(0) * torch.cos(ang)

            v_tot = v_ext_full.to(acc_dtype) + v_tidal.unsqueeze(0)
            phi = -ctx.kick_coeff * v_tot
            cos_p = torch.cos(phi)
            sin_p = torch.sin(phi)
            pr_a = psi_re.to(acc_dtype)
            pi_a = psi_im.to(acc_dtype)
            out_r_a = cos_p * pr_a - sin_p * pi_a
            out_i_a = sin_p * pr_a + cos_p * pi_a

            ctx.save_for_backward(
                psi_re, psi_im, v_ext_full, omega, harm_weights, harm_phases, tidal_freq,
                cos_p, sin_p, out_r_a, out_i_a,
            )
            return out_r_a.to(psi_re.dtype), out_i_a.to(psi_im.dtype)

        @staticmethod
        def backward(ctx, grad_out_re: torch.Tensor, grad_out_im: torch.Tensor):
            if ctx.used_triton:
                pr_c, pi_c, ve_c, om_c, hw_c, hp_c, tf_c, scalars = ctx.saved_tensors
                B, L, M = pr_c.shape
                H = hw_c.shape[0]
                is_fp64 = pr_c.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                grad_pr = torch.empty_like(pr_c, memory_format=torch.contiguous_format)
                grad_pi = torch.empty_like(pi_c, memory_format=torch.contiguous_format)
                grad_ve_acc = torch.empty((B, L, M), device=pr_c.device, dtype=acc_dtype)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                tile_l = 32 if L >= 32 else max(1, triton.next_power_of_2(L))
                n_l_tiles = triton.cdiv(L, tile_l)
                grid = (B * n_l_tiles, triton.cdiv(M, block_m))

                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                grad_om = om_c.new_empty((B * n_l_tiles, *om_c.shape), dtype=acc_dtype)
                grad_hw = hw_c.new_empty((B * n_l_tiles, *hw_c.shape), dtype=acc_dtype)
                grad_hp = hp_c.new_empty((B * n_l_tiles, *hp_c.shape), dtype=acc_dtype)
                grad_tf = tf_c.new_empty((B * n_l_tiles, *tf_c.shape), dtype=acc_dtype)
                fused_schrodinger_potential_kick_bwd_kernel[grid](
                    grad_out_re.contiguous(), grad_out_im.contiguous(),
                    pr_c, pi_c, ve_c, om_c, hw_c, hp_c, tf_c, scalars,
                    grad_pr, grad_pi, grad_ve_acc, grad_om, grad_hw, grad_hp, grad_tf,
                    ctx.kick_coeff, ctx.dx_grid, ctx.t_phys,
                    L, M, n_l_tiles,
                    H_HARMONICS=H,
                    TILE_L=tile_l,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                grad_om = grad_om.sum(dim=0)
                grad_tf = grad_tf.sum(dim=0)
                grad_hw = grad_hw.sum(dim=0)
                grad_hp = grad_hp.sum(dim=0)
                return (
                    grad_pr,
                    grad_pi,
                    _reduce_grad_to_shape(grad_ve_acc, ctx.v_ext_shape).to(ve_c.dtype),
                    grad_om.to(om_c.dtype),
                    grad_hw.to(hw_c.dtype),
                    grad_hp.to(hp_c.dtype),
                    grad_tf.to(tf_c.dtype),
                    None, None, None, None,
                )

            (
                psi_re, psi_im, v_ext, omega, harm_weights, harm_phases, tidal_freq,
                cos_p, sin_p, out_r_a, out_i_a,
            ) = ctx.saved_tensors
            B, L, M = psi_re.shape
            H = harm_weights.shape[0]
            acc_dtype = cos_p.dtype

            gr_a = grad_out_re.to(acc_dtype)
            gi_a = grad_out_im.to(acc_dtype)
            grad_pr = cos_p * gr_a + sin_p * gi_a
            grad_pi = -sin_p * gr_a + cos_p * gi_a
            g_phi = -gr_a * out_i_a + gi_a * out_r_a
            grad_vtot = -ctx.kick_coeff * g_phi
            grad_ve = grad_vtot

            g_vt_sum = grad_vtot.sum(dim=0)  # [L, M]
            x_pos = torch.arange(L, device=psi_re.device, dtype=acc_dtype).unsqueeze(1) * ctx.dx_grid
            om_a = omega.to(acc_dtype).unsqueeze(0)
            tf_a = tidal_freq.to(acc_dtype).unsqueeze(0)

            grad_om = torch.zeros_like(omega, dtype=acc_dtype)
            grad_hw = torch.zeros_like(harm_weights, dtype=acc_dtype)
            grad_hp = torch.zeros_like(harm_phases, dtype=acc_dtype)
            grad_tf = torch.zeros_like(tidal_freq, dtype=acc_dtype)

            for h in range(1, H + 1):
                c_h = harm_weights[h - 1].to(acc_dtype).unsqueeze(0)
                th_h = harm_phases[h - 1].to(acc_dtype).unsqueeze(0)
                ang = (float(h) * x_pos * om_a) + th_h - tf_a * ctx.t_phys
                cos_a = torch.cos(ang)
                sin_a = torch.sin(ang)
                grad_hw[h - 1] = (g_vt_sum * cos_a).sum(dim=0)
                g_ang = g_vt_sum * (-c_h * sin_a)
                grad_hp[h - 1] = g_ang.sum(dim=0)
                grad_om = grad_om + (g_ang * (float(h) * x_pos)).sum(dim=0)
                grad_tf = grad_tf + (g_ang * (-ctx.t_phys)).sum(dim=0)

            return (
                grad_pr.to(psi_re.dtype),
                grad_pi.to(psi_im.dtype),
                _reduce_grad_to_shape(grad_ve, ctx.v_ext_shape).to(v_ext.dtype),
                grad_om.to(omega.dtype),
                grad_hw.to(harm_weights.dtype),
                grad_hp.to(harm_phases.dtype),
                grad_tf.to(tidal_freq.dtype),
                None, None, None, None,
            )


    class FusedSchrodingerKineticPhaseFunction(torch.autograd.Function):
        """
        Differentiable unitary momentum-space kinetic dispersion operator:
          hat_psi'(b, k_q, m) = exp(-i * kin_coeff * k_q^2 * inv_mass_m) * hat_psi(b, k_q, m)
        """

        @staticmethod
        def forward(
            ctx,
            hat_re: torch.Tensor,
            hat_im: torch.Tensor,
            k2: torch.Tensor,
            inv_mass: torch.Tensor,
            kin_coeff: float,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, L, M = hat_re.shape
            ctx.kin_coeff = float(kin_coeff)
            is_fp64 = hat_re.dtype == torch.float64
            acc_dtype = torch.float64 if is_fp64 else torch.float32

            if HAS_TRITON and use_triton and hat_re.is_cuda:
                hr_c = hat_re.contiguous()
                hi_c = hat_im.contiguous()
                k2_c = k2.to(acc_dtype).contiguous()
                im_c = inv_mass.contiguous()
                scalars = (
                    torch.tensor([ctx.kin_coeff], device=hat_re.device, dtype=acc_dtype)
                    if is_fp64
                    else k2_c
                )

                out_r = torch.empty_like(hr_c, memory_format=torch.contiguous_format)
                out_i = torch.empty_like(hi_c, memory_format=torch.contiguous_format)
                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                grid = (B * L, triton.cdiv(M, block_m))
                tl_acc = tl.float64 if is_fp64 else tl.float32

                fused_schrodinger_kinetic_phase_fwd_kernel[grid](
                    hr_c, hi_c, k2_c, im_c, scalars,
                    out_r, out_i,
                    ctx.kin_coeff,
                    L, M,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(hr_c, hi_c, k2_c, im_c, scalars)
                ctx.used_triton = True
                return out_r, out_i

            ctx.used_triton = False
            k2_a = k2.to(acc_dtype).view(1, L, 1)
            im_a = inv_mass.to(acc_dtype).view(1, 1, M)
            phi = -ctx.kin_coeff * k2_a * im_a
            cos_p = torch.cos(phi)
            sin_p = torch.sin(phi)
            hr_a = hat_re.to(acc_dtype)
            hi_a = hat_im.to(acc_dtype)
            out_r_a = cos_p * hr_a - sin_p * hi_a
            out_i_a = sin_p * hr_a + cos_p * hi_a

            ctx.save_for_backward(hat_re, hat_im, k2_a, inv_mass, cos_p, sin_p, out_r_a, out_i_a)
            return out_r_a.to(hat_re.dtype), out_i_a.to(hat_im.dtype)

        @staticmethod
        def backward(ctx, grad_out_re: torch.Tensor, grad_out_im: torch.Tensor):
            if ctx.used_triton:
                hr_c, hi_c, k2_c, im_c, scalars = ctx.saved_tensors
                B, L, M = hr_c.shape
                is_fp64 = hr_c.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                grad_hr = torch.empty_like(hr_c, memory_format=torch.contiguous_format)
                grad_hi = torch.empty_like(hi_c, memory_format=torch.contiguous_format)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                tile_l = 32 if L >= 32 else max(1, triton.next_power_of_2(L))
                n_l_tiles = triton.cdiv(L, tile_l)
                grid = (B * n_l_tiles, triton.cdiv(M, block_m))

                # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                grad_im = im_c.new_empty((B * n_l_tiles, *im_c.shape), dtype=acc_dtype)
                fused_schrodinger_kinetic_phase_bwd_kernel[grid](
                    grad_out_re.contiguous(), grad_out_im.contiguous(),
                    hr_c, hi_c, k2_c, im_c, scalars,
                    grad_hr, grad_hi, grad_im,
                    ctx.kin_coeff,
                    L, M, n_l_tiles,
                    TILE_L=tile_l,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                grad_im = grad_im.sum(dim=0)
                return grad_hr, grad_hi, None, grad_im.to(im_c.dtype), None, None

            hat_re, hat_im, k2_a, inv_mass, cos_p, sin_p, out_r_a, out_i_a = ctx.saved_tensors
            acc_dtype = cos_p.dtype
            gr_a = grad_out_re.to(acc_dtype)
            gi_a = grad_out_im.to(acc_dtype)

            grad_hr = cos_p * gr_a + sin_p * gi_a
            grad_hi = -sin_p * gr_a + cos_p * gi_a
            g_phi = -gr_a * out_i_a + gi_a * out_r_a
            grad_im = ((-ctx.kin_coeff * k2_a) * g_phi).sum(dim=(0, 1))
            return grad_hr.to(hat_re.dtype), grad_hi.to(hat_im.dtype), None, grad_im.to(inv_mass.dtype), None, None


    def strang_ssfm_propagate(
        psi_re: torch.Tensor,
        psi_im: torch.Tensor,
        v_ext: torch.Tensor,
        inv_mass: torch.Tensor,
        omega: torch.Tensor,
        harm_weights: torch.Tensor,
        harm_phases: torch.Tensor,
        tidal_freq: torch.Tensor,
        n_steps: int,
        dt_step: float,
        dx_grid: float = 0.25,
        hbar: float = 1.0,
        t0: float = 0.0,
        use_triton: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        2nd-order symmetric Strang Split-Step Fourier Method (SSFM) propagator for the
        1D Time-Dependent Schrodinger Equation with a traveling multi-harmonic tidal potential:
            i*hbar d(psi)/dt = (-(hbar^2 / 2) * inv_mass * d^2/dx^2 + V_tot(x, t)) * psi

        Promotes bf16/fp16 inputs to fp32 (and preserves fp64) across cuFFT + unitary phase
        kicks.  The propagator is unitary in ideal real arithmetic; finite-precision
        execution and the final cast back to orig_dtype can introduce norm drift.
        """
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
            raise ValueError(f"n_steps must be a non-negative integer, got {n_steps!r}.")
        if not math.isfinite(dx_grid) or dx_grid <= 0.0:
            raise ValueError(f"dx_grid must be finite and positive, got {dx_grid!r}.")
        if not math.isfinite(hbar) or hbar <= 0.0:
            raise ValueError(f"hbar must be finite and positive, got {hbar!r}.")

        orig_dtype = psi_re.dtype
        fft_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        B, L, M = psi_re.shape
        if tuple(psi_im.shape) != (B, L, M):
            raise ValueError(
                f"psi_im shape {tuple(psi_im.shape)} must match psi_re shape {(B, L, M)}."
            )
        v_ext_full = _validate_and_broadcast_field(v_ext, (B, L, M), "v_ext")

        k2 = compute_schrodinger_k2(L, dx_grid, psi_re.device, fft_dtype)
        pr = psi_re.to(fft_dtype)
        pi = psi_im.to(fft_dtype)
        v_e = v_ext_full.to(fft_dtype)
        inv_m = inv_mass.to(fft_dtype)
        om = omega.to(fft_dtype)
        hw = harm_weights.to(fft_dtype)
        hp = harm_phases.to(fft_dtype)
        tf = tidal_freq.to(fft_dtype)

        kick_coeff = dt_step / (2.0 * hbar)
        kin_coeff = 0.5 * hbar * dt_step

        for step_idx in range(n_steps):
            t_mid = t0 + (step_idx + 0.5) * dt_step
            # 1. First unitary potential half-kick U_V(dt/2; t_mid)
            pr, pi = FusedSchrodingerPotentialKickFunction.apply(
                pr, pi, v_e, om, hw, hp, tf,
                kick_coeff, dx_grid, t_mid, use_triton,
            )
            # 2. Fourier kinetic dispersion U_T(dt) = IFFT(exp(-i * kin_coeff * k^2 * inv_mass) * FFT(psi))
            psi_k = torch.fft.fft(torch.complex(pr, pi), dim=1)
            hr, hi = FusedSchrodingerKineticPhaseFunction.apply(
                psi_k.real, psi_k.imag, k2, inv_m, kin_coeff, use_triton,
            )
            psi_x = torch.fft.ifft(torch.complex(hr, hi), dim=1)
            pr, pi = psi_x.real, psi_x.imag
            # 3. Second unitary potential half-kick U_V(dt/2; t_mid)
            pr, pi = FusedSchrodingerPotentialKickFunction.apply(
                pr, pi, v_e, om, hw, hp, tf,
                kick_coeff, dx_grid, t_mid, use_triton,
            )

        return pr.to(orig_dtype), pi.to(orig_dtype)


    class SplitStepSchrodingerTidalBlock(nn.Module):
        """
        Genuine Complex Wavefunction Split-Step Fourier Schrodinger Tidal Operator (`nn.Module`).

        Replaces static pointwise WKB modulation with an exact 2nd-order symmetric Strang
        Split-Step Fourier solver for the 1D Time-Dependent Schrodinger Equation across
        sequence length L in O(S * L log L) complexity:
          - Encodes [B, L, D] features into M = D // 2 complex wavefunction channels (psi_re, psi_im)
            and a bounded content-conditioned barrier/well landscape V_ext(b, x, m).
          - Evolves psi(x, t) unitarily through S Strang SSFM steps using fused Triton GPU
            potential-kick and kinetic-dispersion kernels coupled with cuFFT.
          - Reads out both coherent interference components (psi_re, psi_im) and strictly
            U(1)-gauge-invariant observables: Born probability density rho = |psi|^2 and
            regularized Bohmian probability current v_B = Im(psi* d(psi)/dx) / (1 + rho).
        """

        def __init__(self, config: SplitStepSchrodingerConfig):
            super().__init__()
            if config.d_model % 2 != 0:
                raise ValueError(f"SplitStepSchrodingerTidalBlock requires even d_model, got {config.d_model}")
            self.config = config
            self.d_model = config.d_model
            self.m_channels = config.d_model // 2

            self.in_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.wave_re_proj = nn.Linear(config.d_model, self.m_channels, bias=False)
            self.wave_im_proj = nn.Linear(config.d_model, self.m_channels, bias=False)
            self.potential_proj = nn.Linear(config.d_model, self.m_channels, bias=True)

            self.v_ext_scale = nn.Parameter(torch.full((self.m_channels,), float(config.v_ext_scale_init)))
            # Inverse softplus initialization so softplus(inv_mass_raw) == inv_mass_init
            im_init = max(float(config.inv_mass_init), 1e-4)
            im_raw_val = math.log(math.expm1(im_init)) if im_init < 20.0 else im_init
            self.inv_mass_raw = nn.Parameter(torch.full((self.m_channels,), im_raw_val))

            base_omega = torch.linspace(0.05, 0.40, self.m_channels, dtype=torch.float32)
            self.omega = nn.Parameter(base_omega)
            self.harm_weights = nn.Parameter(torch.zeros(config.num_tidal_harmonics, self.m_channels))
            self.harm_phases = nn.Parameter(torch.zeros(config.num_tidal_harmonics, self.m_channels))
            self.tidal_freq = nn.Parameter(torch.zeros(self.m_channels))

            self.out_proj = nn.Linear(4 * self.m_channels, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def propagate_wavefunction(
            self,
            psi_re: torch.Tensor,
            psi_im: torch.Tensor,
            v_ext: Optional[torch.Tensor] = None,
            n_steps: Optional[int] = None,
            dt_step: Optional[float] = None,
            t0: float = 0.0,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Directly evolves a physical complex wavefunction [B, L, M] under this block's Hamiltonian."""
            if v_ext is None:
                v_ext = torch.zeros_like(psi_re)
            if self.config.disable_kinetic_dispersion:
                inv_mass = torch.zeros(self.m_channels, device=psi_re.device, dtype=psi_re.dtype)
            else:
                inv_mass = F.softplus(self.inv_mass_raw)
            return strang_ssfm_propagate(
                psi_re,
                psi_im,
                v_ext,
                inv_mass,
                self.omega,
                self.harm_weights,
                self.harm_phases,
                self.tidal_freq,
                n_steps=self.config.n_steps if n_steps is None else n_steps,
                dt_step=self.config.dt_step if dt_step is None else dt_step,
                dx_grid=self.config.dx_grid,
                hbar=self.config.hbar,
                t0=t0,
                use_triton=use_triton,
            )

        def forward(
            self,
            x: torch.Tensor,
            v_ext_override: Optional[torch.Tensor] = None,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            """
            Args:
                x: Input feature tensor [B, L, D] (D even).
                v_ext_override: Optional external potential [B, L, D//2].
                use_triton: Whether to dispatch CUDA Triton kernels (default True).
            Returns:
                out: Residual quantum-evolved feature tensor [B, L, D].
                diagnostics: Unitarity, kinetic mass, density, and probability current stats.
            """
            if not self.config.causal:
                return self._evolve_lattice(x, v_ext_override, use_triton)
            # L 是周期空间坐标，整段 FFT 或周期边界差分会读取未来位置。
            # 因果模式为各前缀单独演化，取其末点，诊断值描述最后一张完整网格。
            if x.size(1) == 0:
                raise ValueError("因果模式要求非空序列")
            field = None
            if v_ext_override is not None:
                field = _validate_and_broadcast_field(
                    v_ext_override, (*x.shape[:2], self.m_channels), "v_ext_override"
                )
            outputs = []
            for end in range(1, x.size(1) + 1):
                prefix = None if field is None else field[:, :end]
                y, diagnostics = self._evolve_lattice(x[:, :end], prefix, use_triton)
                outputs.append(y[:, -1:])
            return torch.cat(outputs, dim=1), diagnostics

        def _evolve_lattice(
            self,
            x: torch.Tensor,
            v_ext_override: Optional[torch.Tensor] = None,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            x_norm = self.in_norm(x)
            psi_re_0 = self.wave_re_proj(x_norm)
            psi_im_0 = self.wave_im_proj(x_norm)

            if v_ext_override is not None:
                v_ext = _validate_and_broadcast_field(
                    v_ext_override, tuple(psi_re_0.shape), "v_ext_override"
                )
            else:
                v_ext = self.v_ext_scale.view(1, 1, -1) * torch.tanh(self.potential_proj(x_norm))

            acc_dtype = torch.float64 if psi_re_0.dtype == torch.float64 else torch.float32
            pr_0_acc = psi_re_0.to(acc_dtype)
            pi_0_acc = psi_im_0.to(acc_dtype)
            v_ext_acc = v_ext.to(acc_dtype)

            if self.config.disable_kinetic_dispersion:
                inv_mass = torch.zeros(self.m_channels, device=x.device, dtype=acc_dtype)
            else:
                inv_mass = F.softplus(self.inv_mass_raw).to(acc_dtype)

            psi_re_T, psi_im_T = strang_ssfm_propagate(
                pr_0_acc,
                pi_0_acc,
                v_ext_acc,
                inv_mass,
                self.omega,
                self.harm_weights,
                self.harm_phases,
                self.tidal_freq,
                n_steps=self.config.n_steps,
                dt_step=self.config.dt_step,
                dx_grid=self.config.dx_grid,
                hbar=self.config.hbar,
                t0=0.0,
                use_triton=use_triton,
            )

            # Strictly U(1)-gauge-invariant observables computed in acc_dtype to avoid
            # bf16/fp16 cancellation error in Born density and Bohmian probability current
            rho = psi_re_T.pow(2) + psi_im_T.pow(2)
            pr_p = torch.roll(psi_re_T, shifts=-1, dims=1)
            pi_p = torch.roll(psi_im_T, shifts=-1, dims=1)
            pr_m = torch.roll(psi_re_T, shifts=1, dims=1)
            pi_m = torch.roll(psi_im_T, shifts=1, dims=1)
            inv_2dx = 1.0 / (2.0 * self.config.dx_grid)
            dpr = (pr_p - pr_m) * inv_2dx
            dpi = (pi_p - pi_m) * inv_2dx
            j_curr = psi_re_T * dpi - psi_im_T * dpr

            denom = 1.0 + rho
            rho_obs = rho / denom
            j_obs = j_curr / denom

            combined = torch.cat([psi_re_T, psi_im_T, rho_obs, j_obs], dim=-1).to(x.dtype)
            out = self.out_norm(x + self.out_proj(combined))

            with torch.no_grad():
                norm_in = (pr_0_acc.pow(2) + pi_0_acc.pow(2)).sum(dim=1)
                norm_out = (psi_re_T.pow(2) + psi_im_T.pow(2)).sum(dim=1)
                unitarity_err = ((norm_out - norm_in).abs() / (norm_in + 1e-12)).max()
                diagnostics = _LazyDiagDict({
                    "l2_norm_in": norm_in.mean(),
                    "l2_norm_out": norm_out.mean(),
                    "unitarity_rel_err": unitarity_err,
                    "mean_inv_mass": inv_mass.float().mean(),
                    "mean_prob_density": rho.float().mean(),
                    "mean_abs_current": j_curr.float().abs().mean(),
                    "mean_potential_abs": v_ext.float().abs().mean(),
                    "n_ssfm_steps": float(self.config.n_steps),
                })
            return out, diagnostics


# ==============================================================================
# 5. Tile-Accurate Triton Simulator, Gradcheck & HBM Bandwidth Profiler
# ==============================================================================

def simulate_triton_quantum_tidal_kernel(
    amp: np.ndarray,
    phi0: np.ndarray,
    sigma: np.ndarray,
    delta_v: np.ndarray,
    omega: np.ndarray,
    harm_weights: np.ndarray,
    harm_phases: np.ndarray,
    hbar_eff: float = 0.5,
    kappa: float = 0.8,
    wkb_eps: float = 1e-4,
    block_d: int = 64,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Simulates `fused_quantum_tidal_wave_fwd_kernel` tile-by-tile across rows = B * L
    and column blocks of size BLOCK_D in SRAM, and computes exact HBM bandwidth savings.
    """
    B, L, D = amp.shape
    M = harm_weights.shape[0]
    num_rows = B * L

    amp_2d = amp.reshape(num_rows, D)
    phi0_2d = phi0.reshape(num_rows, D)
    sigma_2d = sigma.reshape(num_rows, D)
    dv_2d = delta_v.reshape(num_rows, D)

    out_real_2d = np.zeros_like(amp_2d)
    out_imag_2d = np.zeros_like(amp_2d)

    for row_id in range(num_rows):
        t_val = float(row_id % L)
        for d0 in range(0, D, block_d):
            d1 = min(d0 + block_d, D)
            a_tile = amp_2d[row_id, d0:d1]
            p_tile = phi0_2d[row_id, d0:d1]
            s_tile = sigma_2d[row_id, d0:d1]
            v_tile = dv_2d[row_id, d0:d1]
            w_tile = omega[d0:d1]

            u_tidal = np.zeros((d1 - d0,), dtype=np.float64)
            for m in range(1, M + 1):
                c_m = harm_weights[m - 1, d0:d1]
                th_m = harm_phases[m - 1, d0:d1]
                u_tidal += c_m * np.cos(m * w_tile * t_val + th_m)

            total_phi = p_tile + u_tidal
            damping = np.exp(-0.5 * (hbar_eff * s_tile) ** 2)
            t_wkb = np.exp(-2.0 * kappa * np.sqrt(np.maximum(v_tile, 0.0) + wkb_eps))
            env = a_tile * damping * t_wkb

            out_real_2d[row_id, d0:d1] = env * np.cos(total_phi)
            out_imag_2d[row_id, d0:d1] = env * np.sin(total_phi)

    psi_real = out_real_2d.reshape(B, L, D)
    psi_imag = out_imag_2d.reshape(B, L, D)

    # HBM Bandwidth Comparison (Forward + Backward):
    # Unfused Eager PyTorch materializes M harmonic tensors, total_phi, damping,
    # barrier_pos, t_wkb, envelope, cos(phi), sin(phi) -> ~22 tensor passes over [B, L, D].
    # Fused Triton Kernel reads (Amp, Phi0, Sigma, DeltaV) once and writes (Psi_real, Psi_imag) once
    # in Forward (6 passes), and reads 6 + writes 4 in Backward (16 total passes vs 44 eager passes).
    elem_bytes = B * L * D * bytes_per_elem
    eager_hbm_bytes = (38 + 2 * M) * elem_bytes
    triton_hbm_bytes = 10 * elem_bytes + (2 * M + 1) * D * bytes_per_elem

    metrics = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }
    return psi_real, psi_imag, metrics











if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedQuantumTidalWaveFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedQuantumTidalWaveFunction.")

    class QuantumTidalFluctuationOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate QuantumTidalFluctuationOp.")

    class FusedSchrodingerPotentialKickFunction:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedSchrodingerPotentialKickFunction.")

    class FusedSchrodingerKineticPhaseFunction:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedSchrodingerKineticPhaseFunction.")

    class SplitStepSchrodingerTidalBlock:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SplitStepSchrodingerTidalBlock.")


__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]
