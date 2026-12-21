"""
High-Dimensional Nonlinear Unified Projection Spacetime Supermembrane Operator Library
(`supermembrane_spacetime_operators.py`).

A standalone deep learning feature operator library translating M-Theory / p-Brane
Supermembrane and Warped Extra-Dimensional Spacetime physics into end-to-end
differentiable PyTorch operators (`nn.Module` & `torch.autograd.Function`), fused
Triton GPU Kernels (`@triton.jit`), and analytical NumPy forward/backward
verification kernels.

Core Theoretical Physics Mechanisms Mapped to Neural Operators:
1. High-Dimensional Bulk Embedding & Induced Worldvolume Metric Pullback:
   Embeds input features into a (D + D*K)-dimensional target spacetime consisting
   of base brane coordinates X_base in R^{B x L x D} and K extra-dimensional bulk
   fiber coordinates Y_extra in R^{B x L x D x K}, computing the extrinsic
   stretching invariant:
       E_stretch = (1 / K) * sum_{k=1..K} Y_k^2
2. Dirac-Born-Infeld (DBI) & Nambu-Goto Relativistic Nonlinear Action Factor:
   Modulates worldvolume tension and prevents high-dimensional gradient explosion
   via the inverse square-root DBI determinant factor coupled to worldvolume
   gauge flux F:
       D_dbi(E_stretch, F) = 1 / sqrt(1 + tau_brane^2 * E_stretch + beta_flux^2 * F^2)
3. Randall-Sundrum Warped Bulk-to-Brane & Kaluza-Klein Unified Projection:
   Projects the K compactified extra dimensions onto the observable brane using
   the exponential Randall-Sundrum metric warp factor exp(-kappa_k * sqrt(Y_k^2 + eps))
   and Kaluza-Klein harmonic winding cos(omega_k * Y_k):
       Pi_rs_kk(Y) = sum_{k=1..K} w_k * exp(-kappa_k * sqrt(Y_k^2 + eps)) * Y_k * cos(omega_k * Y_k)
       Psi_brane   = D_dbi(E_stretch, F) * (X_base + alpha_proj * Pi_rs_kk(Y))
4. Causal Anti-de Sitter (AdS) Chordal Geodesic Brane Attention:
   Propagates non-local sequence interactions along the curved worldvolume using
   the logarithmic AdS_5/11 bulk chordal geodesic distance bias.
5. Fused Triton GPU Kernels (`@triton.jit`):
   Fuses the K-dimensional extra-space reduction, Randall-Sundrum warp factor,
   Kaluza-Klein harmonic projection, and DBI relativistic action into a single
   SRAM pass without materializing intermediate [B, L, D, K] tensors in HBM.
6. Genuine Symplectic Relativistic Nambu-Goto / DBI Brane Operator
   (`SymplecticRelativisticBraneBlock`, 2nd-order Stormer-Verlet Leapfrog):
   Evolves canonical worldvolume fields (phi, pi) in O(S * L * D) linear time
   under the separable relativistic Nambu-Goto + Randall-Sundrum / Kaluza-Klein
   Hamiltonian:
       H(phi, pi) = sum_l dx * [ T*(sqrt(1 + c^2*pi^2/T^2) - 1)
                               + T*(sqrt(1 + (d_x phi)^2) - 1)
                               + U_RS_KK(phi) + F_ext * phi ]
   with 4 fused Triton GPU forward/backward kernels (zero-atomic stencil adjoint
   for Nambu-Goto mean curvature + register-tiled KK parameter reduction),
   guaranteeing exact symplecticity (J^T Omega J == Omega, det J == 1), exact
   time-reversibility, O(dt^2) long-horizon energy conservation, strict
   relativistic causal light-cone & Lorentz speed limit |dphi/dt| < c, Noether
   momentum conservation, and minimal-surface area minimization.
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
class SupermembraneSpacetimeConfig:
    """Configuration for the High-Dimensional Supermembrane Spacetime Operator."""
    d_model: int = 256
    n_heads: int = 8
    num_extra_dims: int = 7               # K: compactified extra dimensions (e.g. 4D + 7D = 11D M-theory)
    tau_brane: float = 0.75               # Dirac-Born-Infeld (DBI) brane tension coupling
    beta_flux: float = 0.50               # Worldvolume 2-form/3-form gauge flux coupling
    warp_eps: float = 1e-4                # Smoothness constant for Randall-Sundrum warp factor
    ads_curvature_scale: float = 0.35     # Anti-de Sitter (AdS) geodesic attention coupling
    rms_norm_eps: float = 1e-6


@dataclass
class SymplecticRelativisticBraneConfig:
    """Configuration for the Symplectic Relativistic Nambu-Goto / DBI Brane Operator."""
    d_model: int = 256                    # Must be even: M = d_model // 2 canonical (phi, pi) fields
    n_steps: int = 8                      # Number of 2nd-order Stormer-Verlet symplectic leapfrog steps
    dt_step: float = 0.14                 # Symplectic time step Delta t (CFL: c * dt / dx < 1)
    dx_grid: float = 0.25                 # Worldsheet spatial spacing Delta x
    num_kk_modes: int = 3                 # K: compactified Kaluza-Klein / Randall-Sundrum potential modes
    tension_init: float = 1.0             # Initial Nambu-Goto brane tension T_m > 0
    c_light_init: float = 1.15            # Initial relativistic light-cone speed c_m > 0
    mass_sq_init: float = 0.15            # Initial Klein-Gordon mass-squared m_m^2 >= 0
    f_ext_scale_init: float = 1.0         # Bounded external brane pinning force amplitude
    warp_eps: float = 1e-4                # Smoothness epsilon in Randall-Sundrum warp sqrt(phi^2 + eps)
    disable_spatial_tension: bool = False # Ablation switch: zeros Nambu-Goto spatial tension (local only)
    rms_norm_eps: float = 1e-6


# ==============================================================================
# 2. Fused Triton GPU Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_supermembrane_dbi_warped_fwd_kernel(
        XBase_ptr,      # [B, L, D] observable 4D brane coordinates
        YExtra_ptr,     # [B, L, D, K] extra-dimensional bulk coordinates
        Flux_ptr,       # [B, L, D] worldvolume gauge flux F
        Wkk_ptr,        # [K] Kaluza-Klein mode projection weights
        Kappa_ptr,      # [K] Randall-Sundrum warp exponents kappa_k >= 0
        Omega_ptr,      # [K] Kaluza-Klein compactification frequencies omega_k
        AlphaProj_ptr,  # [D] bulk-to-brane unified coupling scale
        Out_ptr,        # [B, L, D] unified projected spacetime output
        D_MODEL: tl.constexpr,
        K_EXTRA: tl.constexpr,
        tau_sq: tl.constexpr,     # tau_brane^2
        beta_sq: tl.constexpr,    # beta_flux^2
        warp_eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Each program instance handles one (b, l) token row across D_MODEL in tiles of BLOCK_D.
        """
        row_id = tl.program_id(0)
        tsq_v = tl.full((), tau_sq, dtype=ACC)
        bsq_v = tl.full((), beta_sq, dtype=ACC)
        weps_v = tl.full((), warp_eps, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask_d = cols < D_MODEL
            base_offset = row_id * D_MODEL + cols

            x_base = tl.load(XBase_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
            flux = tl.load(Flux_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
            alpha_proj = tl.load(AlphaProj_ptr + cols, mask=mask_d, other=0.0).to(ACC)

            e_stretch_sum = tl.zeros((BLOCK_D,), dtype=ACC)
            pi_rs_kk = tl.zeros((BLOCK_D,), dtype=ACC)

            for k in tl.static_range(0, K_EXTRA):
                y_ptrs = YExtra_ptr + (row_id * D_MODEL + cols) * K_EXTRA + k
                y_k = tl.load(y_ptrs, mask=mask_d, other=0.0).to(ACC)

                w_k = tl.load(Wkk_ptr + k).to(ACC)
                kappa_k = tl.load(Kappa_ptr + k).to(ACC)
                omega_k = tl.load(Omega_ptr + k).to(ACC)

                y_sq = y_k * y_k
                e_stretch_sum += y_sq

                r_k = tl.sqrt(y_sq + weps_v)
                if FP64:
                    warp_k = tld.exp(-kappa_k * r_k)
                    cos_k = tld.cos(omega_k * y_k)
                else:
                    warp_k = tl.exp(-kappa_k * r_k)
                    cos_k = tl.cos(omega_k * y_k)
                pi_rs_kk += w_k * warp_k * y_k * cos_k

            e_stretch = e_stretch_sum / K_EXTRA
            dbi_factor = 1.0 / tl.sqrt(1.0 + tsq_v * e_stretch + bsq_v * (flux * flux))
            unified_state = x_base + alpha_proj * pi_rs_kk
            out = dbi_factor * unified_state

            tl.store(Out_ptr + base_offset, out.to(Out_ptr.dtype.element_ty), mask=mask_d)


    @triton.jit
    def fused_supermembrane_dbi_warped_bwd_kernel(
        GradOut_ptr,        # [B, L, D] upstream gradient
        XBase_ptr,          # [B, L, D]
        YExtra_ptr,         # [B, L, D, K]
        Flux_ptr,           # [B, L, D]
        Wkk_ptr,            # [K]
        Kappa_ptr,          # [K]
        Omega_ptr,          # [K]
        AlphaProj_ptr,      # [D]
        GradXBase_ptr,      # [B, L, D]
        GradYExtra_ptr,     # [B, L, D, K]
        GradFlux_ptr,       # [B, L, D]
        GradWkk_ptr,        # [K] atomic-accumulated parameter grad in ACC
        GradKappa_ptr,      # [K] atomic-accumulated parameter grad in ACC
        GradOmega_ptr,      # [K] atomic-accumulated parameter grad in ACC
        GradAlphaProj_ptr,  # [D] atomic-accumulated parameter grad in ACC
        D_MODEL: tl.constexpr,
        K_EXTRA: tl.constexpr,
        tau_sq: tl.constexpr,
        beta_sq: tl.constexpr,
        warp_eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused Analytical Backward Kernel for the Supermembrane DBI + Warped Projection
        Operator. Computes dXBase, dYExtra, dFlux, and all 4 parameter gradients in SRAM.
        """
        row_id = tl.program_id(0)
        tsq_v = tl.full((), tau_sq, dtype=ACC)
        bsq_v = tl.full((), beta_sq, dtype=ACC)
        weps_v = tl.full((), warp_eps, dtype=ACC)
        zero_v = tl.full((), 0.0, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask_d = cols < D_MODEL
            base_offset = row_id * D_MODEL + cols

            dout = tl.load(GradOut_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
            x_base = tl.load(XBase_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
            flux = tl.load(Flux_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
            alpha_proj = tl.load(AlphaProj_ptr + cols, mask=mask_d, other=0.0).to(ACC)

            e_stretch_sum = tl.zeros((BLOCK_D,), dtype=ACC)
            pi_rs_kk = tl.zeros((BLOCK_D,), dtype=ACC)

            for k in tl.static_range(0, K_EXTRA):
                y_ptrs = YExtra_ptr + (row_id * D_MODEL + cols) * K_EXTRA + k
                y_k = tl.load(y_ptrs, mask=mask_d, other=0.0).to(ACC)
                w_k = tl.load(Wkk_ptr + k).to(ACC)
                kappa_k = tl.load(Kappa_ptr + k).to(ACC)
                omega_k = tl.load(Omega_ptr + k).to(ACC)

                y_sq = y_k * y_k
                e_stretch_sum += y_sq
                r_k = tl.sqrt(y_sq + weps_v)
                if FP64:
                    warp_k = tld.exp(-kappa_k * r_k)
                    cos_k = tld.cos(omega_k * y_k)
                else:
                    warp_k = tl.exp(-kappa_k * r_k)
                    cos_k = tl.cos(omega_k * y_k)
                pi_rs_kk += w_k * warp_k * y_k * cos_k

            e_stretch = e_stretch_sum / K_EXTRA
            dbi_arg = 1.0 + tsq_v * e_stretch + bsq_v * (flux * flux)
            dbi_factor = 1.0 / tl.sqrt(dbi_arg)
            unified_state = x_base + alpha_proj * pi_rs_kk

            d_unified = dout * dbi_factor
            d_dbi = dout * unified_state
            d_dbi_arg = d_dbi * (-0.5 * dbi_factor / dbi_arg)

            d_xbase = d_unified
            d_alphaproj = d_unified * pi_rs_kk
            d_pi = d_unified * alpha_proj
            d_estretch = d_dbi_arg * tsq_v
            d_flux = d_dbi_arg * (2.0 * bsq_v * flux)

            tl.store(GradXBase_ptr + base_offset, d_xbase.to(GradXBase_ptr.dtype.element_ty), mask=mask_d)
            tl.store(GradFlux_ptr + base_offset, d_flux.to(GradFlux_ptr.dtype.element_ty), mask=mask_d)
            tl.atomic_add(GradAlphaProj_ptr + cols, d_alphaproj.to(GradAlphaProj_ptr.dtype.element_ty), mask=mask_d)

            for k in tl.static_range(0, K_EXTRA):
                y_ptrs = YExtra_ptr + (row_id * D_MODEL + cols) * K_EXTRA + k
                y_k = tl.load(y_ptrs, mask=mask_d, other=0.0).to(ACC)
                w_k = tl.load(Wkk_ptr + k).to(ACC)
                kappa_k = tl.load(Kappa_ptr + k).to(ACC)
                omega_k = tl.load(Omega_ptr + k).to(ACC)

                y_sq = y_k * y_k
                r_k = tl.sqrt(y_sq + weps_v)
                if FP64:
                    warp_k = tld.exp(-kappa_k * r_k)
                    cos_k = tld.cos(omega_k * y_k)
                    sin_k = tld.sin(omega_k * y_k)
                else:
                    warp_k = tl.exp(-kappa_k * r_k)
                    cos_k = tl.cos(omega_k * y_k)
                    sin_k = tl.sin(omega_k * y_k)

                mode_k = warp_k * y_k * cos_k
                d_mode = d_pi * w_k

                dw_k_s = tl.sum(tl.where(mask_d, d_pi * mode_k, zero_v), axis=0)
                dkap_k_s = tl.sum(tl.where(mask_d, d_mode * (-r_k * mode_k), zero_v), axis=0)
                domg_k_s = tl.sum(tl.where(mask_d, d_mode * (-warp_k * y_sq * sin_k), zero_v), axis=0)
                tl.atomic_add(GradWkk_ptr + k, dw_k_s.to(GradWkk_ptr.dtype.element_ty))
                tl.atomic_add(GradKappa_ptr + k, dkap_k_s.to(GradKappa_ptr.dtype.element_ty))
                tl.atomic_add(GradOmega_ptr + k, domg_k_s.to(GradOmega_ptr.dtype.element_ty))

                dterm_dyk = warp_k * (
                    cos_k * (1.0 - (kappa_k * y_sq / r_k)) - omega_k * y_k * sin_k
                )
                dy_k = d_mode * dterm_dyk + d_estretch * (2.0 * y_k / K_EXTRA)

                gy_ptrs = GradYExtra_ptr + (row_id * D_MODEL + cols) * K_EXTRA + k
                tl.store(gy_ptrs, dy_k.to(GradYExtra_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def fused_brane_symplectic_kick_fwd_kernel(
        Phi_ptr,        # [B, L, M] transverse brane displacement phi
        Pi_ptr,         # [B, L, M] canonical conjugate momentum pi
        FExt_ptr,       # [B, L, M] external brane pinning/forcing field
        Tension_ptr,    # [M] spatial Nambu-Goto brane tension T_sp >= 0
        MassSq_ptr,     # [M] Klein-Gordon mass squared m^2
        Wkk_ptr,        # [K] Kaluza-Klein potential mode weights w_k
        Kappa_ptr,      # [K] Randall-Sundrum warp exponents kappa_k
        Omega_ptr,      # [K] Kaluza-Klein winding frequencies omega_k
        Scalars_ptr,    # [3] float64 when FP64=True: [kick_dt, dx_grid, warp_eps]
        OutPi_ptr,      # [B, L, M] updated canonical momentum pi_new
        kick_dt_arg,    # runtime float32 when FP64=False (zero H2D)
        dx_grid_arg,    # runtime float32 when FP64=False
        warp_eps_arg,   # runtime float32 when FP64=False
        L_SEQ,          # runtime int32 sequence length L
        M_CH,           # runtime int32 canonical channel count M
        K_MODES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused symplectic momentum kick in SRAM:
          F_NG(l) = (T_sp / dx) * [ s_r / sqrt(1 + s_r^2) - s_l / sqrt(1 + s_l^2) ]
          U'(phi) = m^2 * phi + sum_k w_k * exp(-kappa_k * r) * (kappa_k * (phi/r) * cos(omega_k*phi) + omega_k * sin(omega_k*phi))
          pi_new  = pi + kick_dt * (F_NG - U'(phi) - F_ext)
        """
        row_id = tl.program_id(0)
        m_block = tl.program_id(1)
        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            kick_dt = tl.load(Scalars_ptr + 0).to(ACC)
            dx_grid = tl.load(Scalars_ptr + 1).to(ACC)
            warp_eps = tl.load(Scalars_ptr + 2).to(ACC)
        else:
            kick_dt = kick_dt_arg.to(ACC)
            dx_grid = dx_grid_arg.to(ACC)
            warp_eps = warp_eps_arg.to(ACC)

        b_idx = row_id // L_SEQ
        l_idx = row_id % L_SEQ
        l_r = tl.where(l_idx + 1 < L_SEQ, l_idx + 1, 0)
        l_l = tl.where(l_idx > 0, l_idx - 1, L_SEQ - 1)

        off_c = row_id * M_CH + cols
        off_r = (b_idx * L_SEQ + l_r) * M_CH + cols
        off_l = (b_idx * L_SEQ + l_l) * M_CH + cols

        phi_c = tl.load(Phi_ptr + off_c, mask=mask, other=0.0).to(ACC)
        phi_r = tl.load(Phi_ptr + off_r, mask=mask, other=0.0).to(ACC)
        phi_l = tl.load(Phi_ptr + off_l, mask=mask, other=0.0).to(ACC)
        pi_c = tl.load(Pi_ptr + off_c, mask=mask, other=0.0).to(ACC)
        f_ext = tl.load(FExt_ptr + off_c, mask=mask, other=0.0).to(ACC)

        T_sp = tl.load(Tension_ptr + cols, mask=mask, other=0.0).to(ACC)
        m2 = tl.load(MassSq_ptr + cols, mask=mask, other=0.0).to(ACC)

        inv_dx = 1.0 / dx_grid
        s_r = (phi_r - phi_c) * inv_dx
        s_l = (phi_c - phi_l) * inv_dx
        g_r = s_r / tl.sqrt(1.0 + s_r * s_r)
        g_l = s_l / tl.sqrt(1.0 + s_l * s_l)
        f_ng = (T_sp * inv_dx) * (g_r - g_l)

        r = tl.sqrt(phi_c * phi_c + warp_eps)
        phi_over_r = phi_c / r
        du = m2 * phi_c
        for k in tl.static_range(0, K_MODES):
            w_k = tl.load(Wkk_ptr + k).to(ACC)
            kap_k = tl.load(Kappa_ptr + k).to(ACC)
            omg_k = tl.load(Omega_ptr + k).to(ACC)
            if FP64:
                warp_k = tld.exp(-kap_k * r)
                cos_k = tld.cos(omg_k * phi_c)
                sin_k = tld.sin(omg_k * phi_c)
            else:
                warp_k = tl.exp(-kap_k * r)
                cos_k = tl.cos(omg_k * phi_c)
                sin_k = tl.sin(omg_k * phi_c)
            du += w_k * warp_k * (kap_k * phi_over_r * cos_k + omg_k * sin_k)

        pi_new = pi_c + kick_dt * (f_ng - du - f_ext)
        tl.store(OutPi_ptr + off_c, pi_new.to(OutPi_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_brane_symplectic_kick_bwd_kernel(
        GradOutPi_ptr,  # [B, L, M]
        Phi_ptr,        # [B, L, M]
        Tension_ptr,    # [M]
        MassSq_ptr,     # [M]
        Wkk_ptr,        # [K]
        Kappa_ptr,      # [K]
        Omega_ptr,      # [K]
        Scalars_ptr,    # [3] float64 when FP64=True
        GradPhi_ptr,    # [B, L, M] zero-atomic gathered stencil adjoint
        GradPi_ptr,     # [B, L, M]
        GradFExt_ptr,   # [B, L, M]
        GradTension_ptr,# [M] in ACC dtype
        GradMassSq_ptr, # [M] in ACC dtype
        GradWkk_ptr,    # [K] in ACC dtype
        GradKappa_ptr,  # [K] in ACC dtype
        GradOmega_ptr,  # [K] in ACC dtype
        kick_dt_arg,
        dx_grid_arg,
        warp_eps_arg,
        L_SEQ,
        M_CH,
        N_L_TILES,
        K_MODES: tl.constexpr,
        TILE_L: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Tiled exact analytical backward kernel for the Nambu-Goto + RS-KK symplectic kick.
        Uses exact discrete summation-by-parts stencil gather (zero atomics for dPhi/dPi/dFExt)
        and TILE_L register reduction for all 5 physical parameter gradients.
        """
        pid0 = tl.program_id(0)
        m_block = tl.program_id(1)
        b_idx = pid0 // N_L_TILES
        l_tile = pid0 % N_L_TILES
        l_start = l_tile * TILE_L

        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH
        zero_v = tl.full((), 0.0, dtype=ACC)

        if FP64:
            kick_dt = tl.load(Scalars_ptr + 0).to(ACC)
            dx_grid = tl.load(Scalars_ptr + 1).to(ACC)
            warp_eps = tl.load(Scalars_ptr + 2).to(ACC)
        else:
            kick_dt = kick_dt_arg.to(ACC)
            dx_grid = dx_grid_arg.to(ACC)
            warp_eps = warp_eps_arg.to(ACC)

        inv_dx = 1.0 / dx_grid
        T_sp = tl.load(Tension_ptr + cols, mask=mask, other=0.0).to(ACC)
        m2 = tl.load(MassSq_ptr + cols, mask=mask, other=0.0).to(ACC)

        acc_dT = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_dm2 = tl.zeros((BLOCK_M,), dtype=ACC)

        # Pass 1: exact dPhi (gathered stencil + local U''), dPi, dFExt, plus register dT/dm2
        for dt_l in range(0, TILE_L):
            l_idx = l_start + dt_l
            if l_idx < L_SEQ:
                l_r = tl.where(l_idx + 1 < L_SEQ, l_idx + 1, 0)
                l_l = tl.where(l_idx > 0, l_idx - 1, L_SEQ - 1)
                off_c = (b_idx * L_SEQ + l_idx) * M_CH + cols
                off_r = (b_idx * L_SEQ + l_r) * M_CH + cols
                off_l = (b_idx * L_SEQ + l_l) * M_CH + cols

                g_c = tl.load(GradOutPi_ptr + off_c, mask=mask, other=0.0).to(ACC)
                g_r_up = tl.load(GradOutPi_ptr + off_r, mask=mask, other=0.0).to(ACC)
                g_l_up = tl.load(GradOutPi_ptr + off_l, mask=mask, other=0.0).to(ACC)

                phi_c = tl.load(Phi_ptr + off_c, mask=mask, other=0.0).to(ACC)
                phi_r = tl.load(Phi_ptr + off_r, mask=mask, other=0.0).to(ACC)
                phi_l = tl.load(Phi_ptr + off_l, mask=mask, other=0.0).to(ACC)

                s_r = (phi_r - phi_c) * inv_dx
                s_l = (phi_c - phi_l) * inv_dx
                q2_r = 1.0 + s_r * s_r
                q2_l = 1.0 + s_l * s_l
                q_r = tl.sqrt(q2_r)
                q_l = tl.sqrt(q2_l)
                flux_r = s_r / q_r
                flux_l = s_l / q_l
                gp_r = 1.0 / (q2_r * q_r)
                gp_l = 1.0 / (q2_l * q_l)

                lam_scale = kick_dt * T_sp * inv_dx
                lam_c = lam_scale * g_c
                lam_r = lam_scale * g_r_up
                lam_l = lam_scale * g_l_up

                eta_r = (lam_c - lam_r) * gp_r * inv_dx
                eta_l = (lam_l - lam_c) * gp_l * inv_dx
                dphi_ng = eta_l - eta_r

                gamma_c = -kick_dt * g_c
                r2 = phi_c * phi_c + warp_eps
                r = tl.sqrt(r2)
                phi_over_r = phi_c / r
                inv_r3 = 1.0 / (r2 * r)

                d2u = m2
                for k in tl.static_range(0, K_MODES):
                    w_k = tl.load(Wkk_ptr + k).to(ACC)
                    kap_k = tl.load(Kappa_ptr + k).to(ACC)
                    omg_k = tl.load(Omega_ptr + k).to(ACC)
                    if FP64:
                        warp_k = tld.exp(-kap_k * r)
                        cos_k = tld.cos(omg_k * phi_c)
                        sin_k = tld.sin(omg_k * phi_c)
                    else:
                        warp_k = tl.exp(-kap_k * r)
                        cos_k = tl.cos(omg_k * phi_c)
                        sin_k = tl.sin(omg_k * phi_c)
                    coeff_c = kap_k * warp_eps * inv_r3 - (kap_k * kap_k) * (phi_over_r * phi_over_r) + (omg_k * omg_k)
                    coeff_s = -2.0 * kap_k * omg_k * phi_over_r
                    d2u += w_k * warp_k * (coeff_c * cos_k + coeff_s * sin_k)

                dphi = dphi_ng + gamma_c * d2u
                tl.store(GradPhi_ptr + off_c, dphi.to(GradPhi_ptr.dtype.element_ty), mask=mask)
                tl.store(GradPi_ptr + off_c, g_c.to(GradPi_ptr.dtype.element_ty), mask=mask)
                tl.store(GradFExt_ptr + off_c, gamma_c.to(GradFExt_ptr.dtype.element_ty), mask=mask)

                acc_dT += (kick_dt * g_c) * ((flux_r - flux_l) * inv_dx)
                acc_dm2 += gamma_c * phi_c

        tl.atomic_add(GradTension_ptr + cols, acc_dT.to(GradTension_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradMassSq_ptr + cols, acc_dm2.to(GradMassSq_ptr.dtype.element_ty), mask=mask)

        # Pass 2: register-reduced scalar KK parameter gradients across TILE_L x BLOCK_M
        for k in tl.static_range(0, K_MODES):
            w_k = tl.load(Wkk_ptr + k).to(ACC)
            kap_k = tl.load(Kappa_ptr + k).to(ACC)
            omg_k = tl.load(Omega_ptr + k).to(ACC)
            acc_dw = tl.zeros((BLOCK_M,), dtype=ACC)
            acc_dk = tl.zeros((BLOCK_M,), dtype=ACC)
            acc_do = tl.zeros((BLOCK_M,), dtype=ACC)
            for dt_l in range(0, TILE_L):
                l_idx = l_start + dt_l
                if l_idx < L_SEQ:
                    off_c = (b_idx * L_SEQ + l_idx) * M_CH + cols
                    g_c = tl.load(GradOutPi_ptr + off_c, mask=mask, other=0.0).to(ACC)
                    phi_c = tl.load(Phi_ptr + off_c, mask=mask, other=0.0).to(ACC)
                    gamma_c = -kick_dt * g_c
                    r = tl.sqrt(phi_c * phi_c + warp_eps)
                    phi_over_r = phi_c / r
                    if FP64:
                        warp_k = tld.exp(-kap_k * r)
                        cos_k = tld.cos(omg_k * phi_c)
                        sin_k = tld.sin(omg_k * phi_c)
                    else:
                        warp_k = tl.exp(-kap_k * r)
                        cos_k = tl.cos(omg_k * phi_c)
                        sin_k = tl.sin(omg_k * phi_c)
                    A_k = kap_k * phi_over_r * cos_k + omg_k * sin_k
                    acc_dw += gamma_c * (warp_k * A_k)
                    acc_dk += gamma_c * (w_k * warp_k * (-r * A_k + phi_over_r * cos_k))
                    acc_do += gamma_c * (w_k * warp_k * (-kap_k * (phi_c * phi_over_r) * sin_k + sin_k + omg_k * phi_c * cos_k))

            dw_s = tl.sum(tl.where(mask, acc_dw, zero_v), axis=0)
            dk_s = tl.sum(tl.where(mask, acc_dk, zero_v), axis=0)
            do_s = tl.sum(tl.where(mask, acc_do, zero_v), axis=0)
            tl.atomic_add(GradWkk_ptr + k, dw_s.to(GradWkk_ptr.dtype.element_ty))
            tl.atomic_add(GradKappa_ptr + k, dk_s.to(GradKappa_ptr.dtype.element_ty))
            tl.atomic_add(GradOmega_ptr + k, do_s.to(GradOmega_ptr.dtype.element_ty))

    @triton.jit
    def fused_brane_relativistic_drift_fwd_kernel(
        Phi_ptr,        # [B, L, M]
        Pi_ptr,         # [B, L, M]
        Tension_ptr,    # [M] relativistic rest tension T > 0
        CLight_ptr,     # [M] causal light-cone wave speed c > 0
        Scalars_ptr,    # [1] float64 when FP64=True: [drift_dt]
        OutPhi_ptr,     # [B, L, M]
        drift_dt_arg,   # runtime float32 when FP64=False
        M_CH,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Fused relativistic Born-Infeld canonical drift in SRAM:
          phi_new = phi + drift_dt * c^2 * pi / sqrt(T^2 + c^2 * pi^2)
        Guarantees strict relativistic speed bound |dphi/dt| < c for all pi in R.
        """
        row_id = tl.program_id(0)
        m_block = tl.program_id(1)
        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            drift_dt = tl.load(Scalars_ptr + 0).to(ACC)
        else:
            drift_dt = drift_dt_arg.to(ACC)

        off = row_id * M_CH + cols
        phi = tl.load(Phi_ptr + off, mask=mask, other=0.0).to(ACC)
        pi = tl.load(Pi_ptr + off, mask=mask, other=0.0).to(ACC)
        T = tl.load(Tension_ptr + cols, mask=mask, other=1.0).to(ACC)
        c = tl.load(CLight_ptr + cols, mask=mask, other=1.0).to(ACC)

        u = c * pi
        q = tl.sqrt(T * T + u * u)
        vel = (c * u) / q
        phi_new = phi + drift_dt * vel
        tl.store(OutPhi_ptr + off, phi_new.to(OutPhi_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def fused_brane_relativistic_drift_bwd_kernel(
        GradOutPhi_ptr, # [B, L, M]
        Pi_ptr,         # [B, L, M]
        Tension_ptr,    # [M]
        CLight_ptr,     # [M]
        Scalars_ptr,    # [1] float64 when FP64=True
        GradPhi_ptr,    # [B, L, M]
        GradPi_ptr,     # [B, L, M]
        GradTension_ptr,# [M] in ACC dtype
        GradCLight_ptr, # [M] in ACC dtype
        drift_dt_arg,
        L_SEQ,
        M_CH,
        N_L_TILES,
        TILE_L: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Tiled analytical backward kernel for the relativistic Born-Infeld canonical drift.
        """
        pid0 = tl.program_id(0)
        m_block = tl.program_id(1)
        b_idx = pid0 // N_L_TILES
        l_tile = pid0 % N_L_TILES
        l_start = l_tile * TILE_L

        cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = cols < M_CH

        if FP64:
            drift_dt = tl.load(Scalars_ptr + 0).to(ACC)
        else:
            drift_dt = drift_dt_arg.to(ACC)

        T = tl.load(Tension_ptr + cols, mask=mask, other=1.0).to(ACC)
        c = tl.load(CLight_ptr + cols, mask=mask, other=1.0).to(ACC)
        T2 = T * T
        c2 = c * c

        acc_dT = tl.zeros((BLOCK_M,), dtype=ACC)
        acc_dc = tl.zeros((BLOCK_M,), dtype=ACC)

        for dt_l in range(0, TILE_L):
            l_idx = l_start + dt_l
            if l_idx < L_SEQ:
                off = (b_idx * L_SEQ + l_idx) * M_CH + cols
                g = tl.load(GradOutPhi_ptr + off, mask=mask, other=0.0).to(ACC)
                pi = tl.load(Pi_ptr + off, mask=mask, other=0.0).to(ACC)

                u = c * pi
                u2 = u * u
                q2 = T2 + u2
                q = tl.sqrt(q2)
                inv_q3 = 1.0 / (q2 * q)
                g_dt_q3 = g * drift_dt * inv_q3

                d_pi = g_dt_q3 * (c2 * T2)
                acc_dT += g_dt_q3 * (-c2 * pi * T)
                acc_dc += g_dt_q3 * (u * (2.0 * T2 + u2))

                tl.store(GradPhi_ptr + off, g.to(GradPhi_ptr.dtype.element_ty), mask=mask)
                tl.store(GradPi_ptr + off, d_pi.to(GradPi_ptr.dtype.element_ty), mask=mask)

        tl.atomic_add(GradTension_ptr + cols, acc_dT.to(GradTension_ptr.dtype.element_ty), mask=mask)
        tl.atomic_add(GradCLight_ptr + cols, acc_dc.to(GradCLight_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 3. Analytical Forward/Backward Kernels & AdS Geodesic Engine (NumPy)
# ==============================================================================

class SupermembraneAnalyticalKernels:
    """
    Exact forward and analytical backward kernels for the High-Dimensional
    Nonlinear Unified Projection Spacetime Supermembrane Operator, plus Causal
    Anti-de Sitter (AdS) Chordal Geodesic Worldvolume Attention.
    """

    @staticmethod
    def fused_supermembrane_dbi_warped_forward(
        x_base: np.ndarray,
        y_extra: np.ndarray,
        flux_f: np.ndarray,
        w_kk: np.ndarray,
        kappa_warp: np.ndarray,
        omega_kk: np.ndarray,
        alpha_proj: np.ndarray,
        tau_brane: float = 0.75,
        beta_flux: float = 0.50,
        warp_eps: float = 1e-4,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass for the Fused Supermembrane DBI + Warped Bulk-to-Brane
        Unified Projection Operator.
        Args:
            x_base: Observable brane coordinates [B, L, D]
            y_extra: Compactified extra-dimensional bulk coordinates [B, L, D, K]
            flux_f: Worldvolume gauge field flux [B, L, D]
            w_kk: Kaluza-Klein mode coupling weights [K]
            kappa_warp: Randall-Sundrum warp exponents [K]
            omega_kk: Kaluza-Klein compactified harmonic frequencies [K]
            alpha_proj: Channel-wise bulk-to-brane projection scale [D]
        Returns:
            out: Unified projected spacetime representation [B, L, D]
            cache: Saved intermediate physical states for analytical backward pass
        """
        K = y_extra.shape[-1]
        w_b = w_kk[None, None, None, :]          # [1, 1, 1, K]
        kap_b = kappa_warp[None, None, None, :]  # [1, 1, 1, K]
        omg_b = omega_kk[None, None, None, :]    # [1, 1, 1, K]
        alp_b = alpha_proj[None, None, :]        # [1, 1, D]

        # 1. Induced worldvolume stretching energy E_stretch = mean_k(Y_k^2)
        y_sq = np.square(y_extra)                # [B, L, D, K]
        e_stretch = np.mean(y_sq, axis=-1)       # [B, L, D]

        # 2. Randall-Sundrum Warped Kaluza-Klein Bulk-to-Brane Projection
        r_k = np.sqrt(y_sq + warp_eps)           # [B, L, D, K]
        warp_factor = np.exp(-kap_b * r_k)       # [B, L, D, K]
        angle_kk = omg_b * y_extra               # [B, L, D, K]
        cos_kk = np.cos(angle_kk)
        sin_kk = np.sin(angle_kk)

        mode_kk = warp_factor * y_extra * cos_kk
        pi_rs_kk = np.sum(w_b * mode_kk, axis=-1)  # [B, L, D]

        # 3. Dirac-Born-Infeld (DBI) Relativistic Action Factor
        tau_sq = tau_brane ** 2
        beta_sq = beta_flux ** 2
        dbi_arg = 1.0 + tau_sq * e_stretch + beta_sq * np.square(flux_f)  # [B, L, D]
        dbi_factor = 1.0 / np.sqrt(dbi_arg)

        # 4. Unified Brane Projection Output
        unified_state = x_base + alp_b * pi_rs_kk
        out = dbi_factor * unified_state

        cache = {
            "x_base": x_base,
            "y_extra": y_extra,
            "flux_f": flux_f,
            "w_kk": w_kk,
            "kappa_warp": kappa_warp,
            "omega_kk": omega_kk,
            "alpha_proj": alpha_proj,
            "y_sq": y_sq,
            "r_k": r_k,
            "warp_factor": warp_factor,
            "cos_kk": cos_kk,
            "sin_kk": sin_kk,
            "mode_kk": mode_kk,
            "pi_rs_kk": pi_rs_kk,
            "dbi_arg": dbi_arg,
            "dbi_factor": dbi_factor,
            "unified_state": unified_state,
            "tau_sq": np.array(tau_sq),
            "beta_sq": np.array(beta_sq),
        }
        return out, cache

    @staticmethod
    def fused_supermembrane_dbi_warped_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass computing gradients w.r.t. all 7 inputs &
        supermembrane parameters:
        (d_xbase, d_yextra, d_flux, d_wkk, d_kappa, d_omega, d_alphaproj).
        """
        y_extra = cache["y_extra"]
        flux_f = cache["flux_f"]
        w_kk = cache["w_kk"][None, None, None, :]
        kappa_warp = cache["kappa_warp"][None, None, None, :]
        omega_kk = cache["omega_kk"][None, None, None, :]
        alpha_proj = cache["alpha_proj"][None, None, :]
        y_sq = cache["y_sq"]
        r_k = cache["r_k"]
        warp_factor = cache["warp_factor"]
        cos_kk = cache["cos_kk"]
        sin_kk = cache["sin_kk"]
        mode_kk = cache["mode_kk"]
        pi_rs_kk = cache["pi_rs_kk"]
        dbi_arg = cache["dbi_arg"]
        dbi_factor = cache["dbi_factor"]
        unified_state = cache["unified_state"]
        tau_sq = float(cache["tau_sq"])
        beta_sq = float(cache["beta_sq"])

        K = y_extra.shape[-1]

        # 1. Gradients through Out = dbi_factor * unified_state
        d_unified = grad_out * dbi_factor
        d_dbi = grad_out * unified_state
        d_dbi_arg = d_dbi * (-0.5 * dbi_factor / dbi_arg)

        d_xbase = d_unified
        d_alphaproj = np.sum(d_unified * pi_rs_kk, axis=(0, 1))  # [D]
        d_pi = d_unified * alpha_proj                            # [B, L, D]

        d_estretch = d_dbi_arg * tau_sq                          # [B, L, D]
        d_flux = d_dbi_arg * (2.0 * beta_sq * flux_f)            # [B, L, D]

        # 2. Gradients through Pi_rs_kk = sum_k w_k * warp_factor * y_extra * cos(omega_k * y_extra)
        d_pi_exp = d_pi[..., None]                               # [B, L, D, 1]
        d_wkk = np.sum(d_pi_exp * mode_kk, axis=(0, 1, 2))       # [K]

        d_mode = d_pi_exp * w_kk                                 # [B, L, D, K]
        # d(mode_kk)/d(kappa_k) = -r_k * mode_kk
        d_kappa = np.sum(d_mode * (-r_k * mode_kk), axis=(0, 1, 2))  # [K]
        # d(mode_kk)/d(omega_k) = warp_factor * y_extra * (-y_extra * sin_kk)
        d_omega = np.sum(d_mode * (-warp_factor * y_sq * sin_kk), axis=(0, 1, 2))  # [K]

        # 3. Gradient w.r.t. extra-dimensional bulk coordinates y_extra [B, L, D, K]
        dmode_dy = warp_factor * (
            cos_kk * (1.0 - (kappa_warp * y_sq / r_k)) - omega_kk * y_extra * sin_kk
        )
        d_yextra = d_mode * dmode_dy + d_estretch[..., None] * (2.0 * y_extra / K)

        return {
            "d_xbase": d_xbase,
            "d_yextra": d_yextra,
            "d_flux": d_flux,
            "d_wkk": d_wkk,
            "d_kappa": d_kappa,
            "d_omega": d_omega,
            "d_alphaproj": d_alphaproj,
        }

    @staticmethod
    def causal_ads_geodesic_brane_attention_forward(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        z_bulk_depth: np.ndarray,
        ads_scale: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Causal Anti-de Sitter (AdS) Chordal Geodesic Worldvolume Attention.
        Modulates causal spacetime token interactions using the logarithmic AdS
        geodesic distance between bulk points (t, z_t) and (tau, z_tau):
            xi(t, tau) = ((t - tau)^2 + (z_t - z_tau)^2) / (2 * z_t * z_tau)
            d_AdS(t, tau) = log(1 + xi(t, tau))
        """
        B, H, L, D_h = q.shape
        scale = 1.0 / math.sqrt(D_h)

        idx = np.arange(L, dtype=np.float64)
        dt_sq = np.square(idx[:, None] - idx[None, :])[None, None, :, :]  # [1, 1, L, L]
        causal_mask = (idx[:, None] >= idx[None, :])[None, None, :, :]

        # z_bulk_depth > 0: [B, H, L]
        z_t = z_bulk_depth[:, :, :, None]    # [B, H, L, 1]
        z_tau = z_bulk_depth[:, :, None, :]  # [B, H, 1, L]
        dz_sq = np.square(z_t - z_tau)
        chordal_xi = (dt_sq + dz_sq) / (2.0 * z_t * z_tau + 1e-6)
        d_ads = np.log1p(chordal_xi)         # [B, H, L, L]

        # Geodesic distance acts as gravitational potential decay (-ads_scale * d_ads)
        ads_weight = np.abs(ads_scale)[None, :, None, None]
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale - ads_weight * d_ads
        scores = np.where(causal_mask, scores, -np.inf)

        s_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - s_max)
        attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        out = np.matmul(attn, v)
        return out, d_ads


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


    class FusedSupermembraneDBIWarpedFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Supermembrane
        Dirac-Born-Infeld (DBI) Action + Randall-Sundrum Warped Kaluza-Klein
        Unified Spacetime Projection Operator.
        """

        @staticmethod
        def forward(
            ctx,
            x_base: torch.Tensor,
            y_extra: torch.Tensor,
            flux_f: torch.Tensor,
            w_kk: torch.Tensor,
            kappa_warp: torch.Tensor,
            omega_kk: torch.Tensor,
            alpha_proj: torch.Tensor,
            tau_brane: float,
            beta_flux: float,
            warp_eps: float,
        ) -> torch.Tensor:
            tau_sq = tau_brane ** 2
            beta_sq = beta_flux ** 2
            ctx.tau_sq = tau_sq
            ctx.beta_sq = beta_sq
            ctx.warp_eps = warp_eps
            if HAS_TRITON and x_base.is_cuda:
                B, L, D, K = y_extra.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = x_base.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                xb_c = x_base.contiguous()
                ye_c = y_extra.contiguous()
                fl_c = flux_f.contiguous()
                wk_c = w_kk.contiguous()
                kp_c = kappa_warp.contiguous()
                om_c = omega_kk.contiguous()
                ap_c = alpha_proj.contiguous()
                out = torch.empty_like(xb_c, memory_format=torch.contiguous_format)
                fused_supermembrane_dbi_warped_fwd_kernel[grid](
                    xb_c, ye_c, fl_c, wk_c, kp_c, om_c, ap_c, out,
                    D_MODEL=D, K_EXTRA=K, tau_sq=tau_sq, beta_sq=beta_sq,
                    warp_eps=warp_eps, BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(xb_c, ye_c, fl_c, wk_c, kp_c, om_c, ap_c)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            w_b = w_kk.view(1, 1, 1, -1)
            kap_b = kappa_warp.view(1, 1, 1, -1)
            omg_b = omega_kk.view(1, 1, 1, -1)
            alp_b = alpha_proj.view(1, 1, -1)

            y_sq = y_extra.pow(2)
            e_stretch = y_sq.mean(dim=-1)

            r_k = torch.sqrt(y_sq + warp_eps)
            warp_factor = torch.exp(-kap_b * r_k)
            angle_kk = omg_b * y_extra
            cos_kk = torch.cos(angle_kk)
            sin_kk = torch.sin(angle_kk)

            mode_kk = warp_factor * y_extra * cos_kk
            pi_rs_kk = (w_b * mode_kk).sum(dim=-1)

            dbi_arg = 1.0 + tau_sq * e_stretch + beta_sq * flux_f.pow(2)
            dbi_factor = torch.rsqrt(dbi_arg)

            unified_state = x_base + alp_b * pi_rs_kk
            out = dbi_factor * unified_state

            ctx.save_for_backward(
                y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
                y_sq, r_k, warp_factor, cos_kk, sin_kk, mode_kk,
                pi_rs_kk, dbi_arg, dbi_factor, unified_state
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj = ctx.saved_tensors
                B, L, D, K = y_extra.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = x_base.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_xbase = torch.empty_like(x_base, memory_format=torch.contiguous_format)
                d_yextra = torch.empty_like(y_extra, memory_format=torch.contiguous_format)
                d_flux = torch.empty_like(flux_f, memory_format=torch.contiguous_format)
                d_wkk = torch.zeros_like(w_kk, dtype=acc_dtype)
                d_kappa = torch.zeros_like(kappa_warp, dtype=acc_dtype)
                d_omega = torch.zeros_like(omega_kk, dtype=acc_dtype)
                d_alphaproj = torch.zeros_like(alpha_proj, dtype=acc_dtype)

                fused_supermembrane_dbi_warped_bwd_kernel[grid](
                    grad_out.contiguous(), x_base, y_extra, flux_f,
                    w_kk, kappa_warp, omega_kk, alpha_proj,
                    d_xbase, d_yextra, d_flux,
                    d_wkk, d_kappa, d_omega, d_alphaproj,
                    D_MODEL=D, K_EXTRA=K, tau_sq=ctx.tau_sq, beta_sq=ctx.beta_sq,
                    warp_eps=ctx.warp_eps, BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                return (
                    d_xbase, d_yextra, d_flux,
                    d_wkk.to(w_kk.dtype),
                    d_kappa.to(kappa_warp.dtype),
                    d_omega.to(omega_kk.dtype),
                    d_alphaproj.to(alpha_proj.dtype),
                    None, None, None,
                )

            (
                y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
                y_sq, r_k, warp_factor, cos_kk, sin_kk, mode_kk,
                pi_rs_kk, dbi_arg, dbi_factor, unified_state
            ) = ctx.saved_tensors
            tau_sq = ctx.tau_sq
            beta_sq = ctx.beta_sq
            K = y_extra.shape[-1]

            w_b = w_kk.view(1, 1, 1, -1)
            kap_b = kappa_warp.view(1, 1, 1, -1)
            omg_b = omega_kk.view(1, 1, 1, -1)
            alp_b = alpha_proj.view(1, 1, -1)

            d_unified = grad_out * dbi_factor
            d_dbi = grad_out * unified_state
            d_dbi_arg = d_dbi * (-0.5 * dbi_factor / dbi_arg)

            d_xbase = d_unified
            d_alphaproj = (d_unified * pi_rs_kk).sum(dim=(0, 1))
            d_pi = d_unified * alp_b

            d_estretch = d_dbi_arg * tau_sq
            d_flux = d_dbi_arg * (2.0 * beta_sq * flux_f)

            d_pi_exp = d_pi.unsqueeze(-1)
            d_wkk = (d_pi_exp * mode_kk).sum(dim=(0, 1, 2))
            d_mode = d_pi_exp * w_b
            d_kappa = (d_mode * (-r_k * mode_kk)).sum(dim=(0, 1, 2))
            d_omega = (d_mode * (-warp_factor * y_sq * sin_kk)).sum(dim=(0, 1, 2))

            dmode_dy = warp_factor * (
                cos_kk * (1.0 - (kap_b * y_sq / r_k)) - omg_b * y_extra * sin_kk
            )
            d_yextra = d_mode * dmode_dy + d_estretch.unsqueeze(-1) * (2.0 * y_extra / K)

            return (
                d_xbase, d_yextra, d_flux, d_wkk, d_kappa, d_omega, d_alphaproj,
                None, None, None
            )


    class SupermembraneSpacetimeOp(nn.Module):
        """
        Complete High-Dimensional Nonlinear Unified Projection Spacetime Supermembrane
        Operator (`nn.Module`). Maps [B, L, D] -> [B, L, D] by combining:
        - High-Dimensional Bulk Embedding (4D Base + K Extra Fiber Dimensions)
        - Dirac-Born-Infeld (DBI) Relativistic Action Compression
        - Randall-Sundrum Warped Kaluza-Klein Bulk-to-Brane Unified Projection
        - Causal Anti-de Sitter (AdS) Chordal Geodesic Worldvolume Attention
        """

        def __init__(self, config: SupermembraneSpacetimeConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads
            self.K = config.num_extra_dims

            # 1. Lift input features into Base Brane (D), Gauge Flux (D), and K Extra Dimensions (D * K)
            self.bulk_lift_proj = nn.Linear(
                config.d_model, (2 + self.K) * config.d_model, bias=True
            )

            # 2. Randall-Sundrum & Kaluza-Klein Unified Projection parameters
            self.w_kk = nn.Parameter(torch.ones(self.K) / math.sqrt(self.K))
            self.kappa_warp = nn.Parameter(torch.linspace(0.2, 1.0, self.K))
            self.omega_kk = nn.Parameter(torch.arange(1, self.K + 1, dtype=torch.float32) * 0.5)
            self.alpha_proj = nn.Parameter(torch.ones(config.d_model) * 0.6)

            # 3. Causal Anti-de Sitter (AdS) Geodesic Worldvolume Attention projections
            self.qkv_brane = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.z_depth_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
            self.ads_scale = nn.Parameter(
                torch.full((config.n_heads,), config.ads_curvature_scale)
            )

            # 4. Final Brane Worldvolume Unification & RMSNorm
            self.unify_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, D = x.shape
            lifted = self.bulk_lift_proj(x)
            x_base, flux_f, y_flat = torch.split(
                lifted, [D, D, self.K * D], dim=-1
            )
            y_extra = y_flat.view(B, L, D, self.K)

            # Path A: Fused Local Supermembrane DBI + Warped KK Unified Projection
            psi_brane = FusedSupermembraneDBIWarpedFunction.apply(
                x_base, y_extra, flux_f,
                self.w_kk, self.kappa_warp, self.omega_kk, self.alpha_proj,
                self.config.tau_brane, self.config.beta_flux, self.config.warp_eps
            )

            # Path B: Causal AdS Chordal Geodesic Worldvolume Attention
            qkv = self.qkv_brane(psi_brane).view(B, L, 3, self.n_heads, self.d_head)
            q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]  # [B, H, L, D_head]
            z_depth = F.softplus(self.z_depth_proj(x)).transpose(1, 2) + 0.1  # [B, H, L]

            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            idx_i = torch.arange(L, device=x.device, dtype=torch.long)
            dt_sq = (idx_i.unsqueeze(1) - idx_i.unsqueeze(0)).to(acc_dtype).pow(2).view(1, 1, L, L)
            causal_mask = (idx_i.unsqueeze(1) >= idx_i.unsqueeze(0)).view(1, 1, L, L)

            z_t = z_depth.to(acc_dtype).unsqueeze(-1)
            z_tau = z_depth.to(acc_dtype).unsqueeze(-2)
            xi = (dt_sq + (z_t - z_tau).pow(2)) / (2.0 * z_t * z_tau + 1e-6)
            d_ads = torch.log1p(xi).to(x.dtype)

            scores = (
                torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
                - self.ads_scale.abs().view(1, self.n_heads, 1, 1) * d_ads
            )
            scores = scores.masked_fill(~causal_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            geodesic_ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)

            out = self.out_norm(self.unify_proj(torch.cat([psi_brane, geodesic_ctx], dim=-1)))

            with torch.no_grad():
                e_str = y_extra.pow(2).mean(dim=-1)
                dbi_val = torch.rsqrt(
                    1.0 + (self.config.tau_brane ** 2) * e_str + (self.config.beta_flux ** 2) * flux_f.pow(2)
                )
                diagnostics = {
                    "mean_dbi_action_factor": float(dbi_val.mean().item()),
                    "mean_ads_geodesic_dist": float(d_ads.mean().item()),
                }
            return out, diagnostics


    class FusedBraneSymplecticKickFunction(torch.autograd.Function):
        """
        Differentiable symplectic momentum kick combining:
          1. Exact discrete Nambu-Goto minimal-surface mean curvature force F_NG(phi)
          2. Warped Randall-Sundrum + Kaluza-Klein restoring force -U'_RS_KK(phi)
          3. External brane pinning force -F_ext
        Dispatches to fused Triton GPU kernels on CUDA or exact PyTorch fallback on CPU.
        """

        @staticmethod
        def forward(
            ctx,
            phi: torch.Tensor,
            pi: torch.Tensor,
            f_ext: torch.Tensor,
            tension_sp: torch.Tensor,
            mass_sq: torch.Tensor,
            w_kk: torch.Tensor,
            kappa: torch.Tensor,
            omega: torch.Tensor,
            kick_dt: float,
            dx_grid: float,
            warp_eps: float,
            use_triton: bool = True,
        ) -> torch.Tensor:
            B, L, M = phi.shape
            K = w_kk.shape[0]
            ctx.kick_dt = float(kick_dt)
            ctx.dx_grid = float(dx_grid)
            ctx.warp_eps = float(warp_eps)

            is_fp64 = phi.dtype == torch.float64
            acc_dtype = torch.float64 if is_fp64 else torch.float32

            if HAS_TRITON and use_triton and phi.is_cuda:
                ph_c = phi.contiguous()
                pi_c = pi.contiguous()
                fe_c = f_ext.contiguous()
                ts_c = tension_sp.contiguous()
                m2_c = mass_sq.contiguous()
                wk_c = w_kk.contiguous()
                kp_c = kappa.contiguous()
                om_c = omega.contiguous()
                scalars = (
                    torch.tensor([ctx.kick_dt, ctx.dx_grid, ctx.warp_eps], device=phi.device, dtype=acc_dtype)
                    if is_fp64
                    else ts_c
                )
                out_pi = torch.empty_like(pi_c, memory_format=torch.contiguous_format)
                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                grid = (B * L, triton.cdiv(M, block_m))
                tl_acc = tl.float64 if is_fp64 else tl.float32

                fused_brane_symplectic_kick_fwd_kernel[grid](
                    ph_c, pi_c, fe_c, ts_c, m2_c, wk_c, kp_c, om_c, scalars,
                    out_pi,
                    ctx.kick_dt, ctx.dx_grid, ctx.warp_eps,
                    L, M,
                    K_MODES=K,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(ph_c, ts_c, m2_c, wk_c, kp_c, om_c, scalars)
                ctx.used_triton = True
                return out_pi

            ctx.used_triton = False
            ph_a = phi.to(acc_dtype)
            pi_a = pi.to(acc_dtype)
            fe_a = f_ext.to(acc_dtype)
            ts_a = tension_sp.to(acc_dtype).view(1, 1, M)
            m2_a = mass_sq.to(acc_dtype).view(1, 1, M)
            wk_a = w_kk.to(acc_dtype)
            kp_a = kappa.to(acc_dtype)
            om_a = omega.to(acc_dtype)

            inv_dx = 1.0 / ctx.dx_grid
            s_r = (torch.roll(ph_a, shifts=-1, dims=1) - ph_a) * inv_dx
            s_l = (ph_a - torch.roll(ph_a, shifts=1, dims=1)) * inv_dx
            f_ng = (ts_a * inv_dx) * (s_r / torch.sqrt(1.0 + s_r * s_r) - s_l / torch.sqrt(1.0 + s_l * s_l))

            r = torch.sqrt(ph_a * ph_a + ctx.warp_eps)
            phi_over_r = ph_a / r
            du = m2_a * ph_a
            for k in range(K):
                warp_k = torch.exp(-kp_a[k] * r)
                du = du + wk_a[k] * warp_k * (kp_a[k] * phi_over_r * torch.cos(om_a[k] * ph_a) + om_a[k] * torch.sin(om_a[k] * ph_a))

            out_pi_a = pi_a + ctx.kick_dt * (f_ng - du - fe_a)
            ctx.save_for_backward(phi, pi, f_ext, tension_sp, mass_sq, w_kk, kappa, omega)
            return out_pi_a.to(pi.dtype)

        @staticmethod
        def backward(ctx, grad_out_pi: torch.Tensor):
            if ctx.used_triton:
                ph_c, ts_c, m2_c, wk_c, kp_c, om_c, scalars = ctx.saved_tensors
                B, L, M = ph_c.shape
                K = wk_c.shape[0]
                is_fp64 = ph_c.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                grad_phi = torch.empty_like(ph_c, memory_format=torch.contiguous_format)
                grad_pi = torch.empty_like(ph_c, memory_format=torch.contiguous_format)
                grad_fe = torch.empty_like(ph_c, memory_format=torch.contiguous_format)
                grad_ts = torch.zeros_like(ts_c, dtype=acc_dtype)
                grad_m2 = torch.zeros_like(m2_c, dtype=acc_dtype)
                grad_wk = torch.zeros_like(wk_c, dtype=acc_dtype)
                grad_kp = torch.zeros_like(kp_c, dtype=acc_dtype)
                grad_om = torch.zeros_like(om_c, dtype=acc_dtype)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                tile_l = 32 if L >= 32 else max(1, triton.next_power_of_2(L))
                n_l_tiles = triton.cdiv(L, tile_l)
                grid = (B * n_l_tiles, triton.cdiv(M, block_m))

                fused_brane_symplectic_kick_bwd_kernel[grid](
                    grad_out_pi.contiguous(), ph_c, ts_c, m2_c, wk_c, kp_c, om_c, scalars,
                    grad_phi, grad_pi, grad_fe, grad_ts, grad_m2, grad_wk, grad_kp, grad_om,
                    ctx.kick_dt, ctx.dx_grid, ctx.warp_eps,
                    L, M, n_l_tiles,
                    K_MODES=K,
                    TILE_L=tile_l,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    grad_phi,
                    grad_pi,
                    grad_fe,
                    grad_ts.to(ts_c.dtype),
                    grad_m2.to(m2_c.dtype),
                    grad_wk.to(wk_c.dtype),
                    grad_kp.to(kp_c.dtype),
                    grad_om.to(om_c.dtype),
                    None, None, None, None,
                )

            phi, pi, f_ext, tension_sp, mass_sq, w_kk, kappa, omega = ctx.saved_tensors
            B, L, M = phi.shape
            K = w_kk.shape[0]
            acc_dtype = torch.float64 if phi.dtype == torch.float64 else torch.float32
            inv_dx = 1.0 / ctx.dx_grid

            g_a = grad_out_pi.to(acc_dtype)
            ph_a = phi.to(acc_dtype)
            ts_a = tension_sp.to(acc_dtype).view(1, 1, M)
            m2_a = mass_sq.to(acc_dtype).view(1, 1, M)
            wk_a = w_kk.to(acc_dtype)
            kp_a = kappa.to(acc_dtype)
            om_a = omega.to(acc_dtype)

            s_r = (torch.roll(ph_a, shifts=-1, dims=1) - ph_a) * inv_dx
            s_l = (ph_a - torch.roll(ph_a, shifts=1, dims=1)) * inv_dx
            q2_r = 1.0 + s_r * s_r
            q2_l = 1.0 + s_l * s_l
            q_r = torch.sqrt(q2_r)
            q_l = torch.sqrt(q2_l)
            flux_r = s_r / q_r
            flux_l = s_l / q_l
            gp_r = 1.0 / (q2_r * q_r)
            gp_l = 1.0 / (q2_l * q_l)

            lam = (ctx.kick_dt * ts_a * inv_dx) * g_a
            lam_r = torch.roll(lam, shifts=-1, dims=1)
            lam_l = torch.roll(lam, shifts=1, dims=1)
            eta_r = (lam - lam_r) * gp_r * inv_dx
            eta_l = (lam_l - lam) * gp_l * inv_dx
            dphi_ng = eta_l - eta_r

            gamma = -ctx.kick_dt * g_a
            r2 = ph_a * ph_a + ctx.warp_eps
            r = torch.sqrt(r2)
            phi_over_r = ph_a / r
            inv_r3 = 1.0 / (r2 * r)

            d2u = m2_a.expand_as(ph_a).clone()
            grad_wk = torch.zeros(K, device=phi.device, dtype=acc_dtype)
            grad_kp = torch.zeros(K, device=phi.device, dtype=acc_dtype)
            grad_om = torch.zeros(K, device=phi.device, dtype=acc_dtype)
            for k in range(K):
                w_k = wk_a[k]
                kap_k = kp_a[k]
                omg_k = om_a[k]
                warp_k = torch.exp(-kap_k * r)
                cos_k = torch.cos(omg_k * ph_a)
                sin_k = torch.sin(omg_k * ph_a)
                A_k = kap_k * phi_over_r * cos_k + omg_k * sin_k
                grad_wk[k] = (gamma * warp_k * A_k).sum()
                grad_kp[k] = (gamma * w_k * warp_k * (-r * A_k + phi_over_r * cos_k)).sum()
                grad_om[k] = (gamma * w_k * warp_k * (-kap_k * (ph_a * phi_over_r) * sin_k + sin_k + omg_k * ph_a * cos_k)).sum()
                coeff_c = kap_k * ctx.warp_eps * inv_r3 - (kap_k * kap_k) * (phi_over_r * phi_over_r) + (omg_k * omg_k)
                coeff_s = -2.0 * kap_k * omg_k * phi_over_r
                d2u = d2u + w_k * warp_k * (coeff_c * cos_k + coeff_s * sin_k)

            grad_phi = dphi_ng + gamma * d2u
            grad_ts = ((ctx.kick_dt * g_a) * ((flux_r - flux_l) * inv_dx)).sum(dim=(0, 1))
            grad_m2 = (gamma * ph_a).sum(dim=(0, 1))

            return (
                grad_phi.to(phi.dtype),
                g_a.to(pi.dtype),
                gamma.to(f_ext.dtype),
                grad_ts.to(tension_sp.dtype),
                grad_m2.to(mass_sq.dtype),
                grad_wk.to(w_kk.dtype),
                grad_kp.to(kappa.dtype),
                grad_om.to(omega.dtype),
                None, None, None, None,
            )


    class FusedBraneRelativisticDriftFunction(torch.autograd.Function):
        """
        Differentiable relativistic Born-Infeld canonical drift:
          phi_new = phi + drift_dt * c^2 * pi / sqrt(T^2 + c^2 * pi^2)
        """

        @staticmethod
        def forward(
            ctx,
            phi: torch.Tensor,
            pi: torch.Tensor,
            tension: torch.Tensor,
            c_light: torch.Tensor,
            drift_dt: float,
            use_triton: bool = True,
        ) -> torch.Tensor:
            B, L, M = phi.shape
            ctx.drift_dt = float(drift_dt)
            is_fp64 = phi.dtype == torch.float64
            acc_dtype = torch.float64 if is_fp64 else torch.float32

            if HAS_TRITON and use_triton and phi.is_cuda:
                ph_c = phi.contiguous()
                pi_c = pi.contiguous()
                t_c = tension.contiguous()
                c_c = c_light.contiguous()
                scalars = (
                    torch.tensor([ctx.drift_dt], device=phi.device, dtype=acc_dtype)
                    if is_fp64
                    else t_c
                )
                out_phi = torch.empty_like(ph_c, memory_format=torch.contiguous_format)
                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                grid = (B * L, triton.cdiv(M, block_m))
                tl_acc = tl.float64 if is_fp64 else tl.float32

                fused_brane_relativistic_drift_fwd_kernel[grid](
                    ph_c, pi_c, t_c, c_c, scalars, out_phi,
                    ctx.drift_dt, M,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(pi_c, t_c, c_c, scalars)
                ctx.used_triton = True
                return out_phi

            ctx.used_triton = False
            ph_a = phi.to(acc_dtype)
            pi_a = pi.to(acc_dtype)
            t_a = tension.to(acc_dtype).view(1, 1, M)
            c_a = c_light.to(acc_dtype).view(1, 1, M)
            u = c_a * pi_a
            q = torch.sqrt(t_a * t_a + u * u)
            out_phi_a = ph_a + ctx.drift_dt * (c_a * u) / q
            ctx.save_for_backward(phi, pi, tension, c_light)
            return out_phi_a.to(phi.dtype)

        @staticmethod
        def backward(ctx, grad_out_phi: torch.Tensor):
            if ctx.used_triton:
                pi_c, t_c, c_c, scalars = ctx.saved_tensors
                B, L, M = pi_c.shape
                is_fp64 = pi_c.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                grad_phi = torch.empty_like(pi_c, memory_format=torch.contiguous_format)
                grad_pi = torch.empty_like(pi_c, memory_format=torch.contiguous_format)
                grad_t = torch.zeros_like(t_c, dtype=acc_dtype)
                grad_c = torch.zeros_like(c_c, dtype=acc_dtype)

                block_m = 64 if M >= 64 else max(16, triton.next_power_of_2(M))
                tile_l = 32 if L >= 32 else max(1, triton.next_power_of_2(L))
                n_l_tiles = triton.cdiv(L, tile_l)
                grid = (B * n_l_tiles, triton.cdiv(M, block_m))

                fused_brane_relativistic_drift_bwd_kernel[grid](
                    grad_out_phi.contiguous(), pi_c, t_c, c_c, scalars,
                    grad_phi, grad_pi, grad_t, grad_c,
                    ctx.drift_dt, L, M, n_l_tiles,
                    TILE_L=tile_l,
                    BLOCK_M=block_m,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return grad_phi, grad_pi, grad_t.to(t_c.dtype), grad_c.to(c_c.dtype), None, None

            phi, pi, tension, c_light = ctx.saved_tensors
            B, L, M = phi.shape
            acc_dtype = torch.float64 if phi.dtype == torch.float64 else torch.float32
            g_a = grad_out_phi.to(acc_dtype)
            pi_a = pi.to(acc_dtype)
            t_a = tension.to(acc_dtype).view(1, 1, M)
            c_a = c_light.to(acc_dtype).view(1, 1, M)

            u = c_a * pi_a
            u2 = u * u
            t2 = t_a * t_a
            c2 = c_a * c_a
            q2 = t2 + u2
            inv_q3 = 1.0 / (q2 * torch.sqrt(q2))
            g_dt_q3 = g_a * ctx.drift_dt * inv_q3

            grad_pi = g_dt_q3 * (c2 * t2)
            grad_t = (g_dt_q3 * (-c2 * pi_a * t_a)).sum(dim=(0, 1))
            grad_c = (g_dt_q3 * (u * (2.0 * t2 + u2))).sum(dim=(0, 1))
            return g_a.to(phi.dtype), grad_pi.to(pi.dtype), grad_t.to(tension.dtype), grad_c.to(c_light.dtype), None, None


    def brane_hamiltonian_energy(
        phi: torch.Tensor,
        pi: torch.Tensor,
        f_ext: torch.Tensor,
        tension_spatial: torch.Tensor,
        tension_drift: torch.Tensor,
        c_light: torch.Tensor,
        mass_sq: torch.Tensor,
        w_kk: torch.Tensor,
        kappa: torch.Tensor,
        omega: torch.Tensor,
        dx_grid: float = 0.25,
        warp_eps: float = 1e-4,
    ) -> torch.Tensor:
        """
        Exact discrete separable relativistic Nambu-Goto + Randall-Sundrum/KK Hamiltonian
        H(phi, pi) [B, M] conserved to O(dt^2) with zero secular drift by Stormer-Verlet leapfrog.
        """
        acc_dtype = torch.float64 if phi.dtype == torch.float64 else torch.float32
        ph = phi.to(acc_dtype)
        pp = pi.to(acc_dtype)
        fe = f_ext.to(acc_dtype)
        T_sp = tension_spatial.to(acc_dtype).view(1, 1, -1)
        T_dr = tension_drift.to(acc_dtype).view(1, 1, -1)
        c = c_light.to(acc_dtype).view(1, 1, -1)
        m2 = mass_sq.to(acc_dtype).view(1, 1, -1)
        wk = w_kk.to(acc_dtype)
        kp = kappa.to(acc_dtype)
        om = omega.to(acc_dtype)

        e_kin = torch.sqrt(T_dr * T_dr + (c * pp).pow(2)) - T_dr
        s_r = (torch.roll(ph, shifts=-1, dims=1) - ph) / dx_grid
        e_ng = T_sp * (torch.sqrt(1.0 + s_r * s_r) - 1.0)
        e_pot = 0.5 * m2 * ph.pow(2) + fe * ph
        r = torch.sqrt(ph.pow(2) + warp_eps)
        for k in range(wk.shape[0]):
            e_pot = e_pot + wk[k] * (1.0 - torch.exp(-kp[k] * r) * torch.cos(om[k] * ph))
        return (e_kin + e_ng + e_pot).sum(dim=1) * dx_grid


    def symplectic_brane_propagate(
        phi: torch.Tensor,
        pi: torch.Tensor,
        f_ext: torch.Tensor,
        tension_spatial: torch.Tensor,
        tension_drift: torch.Tensor,
        c_light: torch.Tensor,
        mass_sq: torch.Tensor,
        w_kk: torch.Tensor,
        kappa: torch.Tensor,
        omega: torch.Tensor,
        n_steps: int,
        dt_step: float,
        dx_grid: float = 0.25,
        warp_eps: float = 1e-4,
        damping: float = 0.0,
        use_triton: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        2nd-order symmetric Stormer-Verlet symplectic leapfrog propagator for the
        relativistic Nambu-Goto + Randall-Sundrum / Kaluza-Klein supermembrane Hamiltonian.
        When damping == 0, adjacent half-kicks are merged cleanly into (S - 1) full kicks
        plus two boundary half-kicks, preserving exact symplecticity while cutting kick
        kernel invocations nearly in half.
        """
        if n_steps <= 0:
            return phi, pi

        orig_dtype = phi.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        ph = phi.to(acc_dtype)
        pp = pi.to(acc_dtype)
        fe = f_ext.to(acc_dtype)
        ts = tension_spatial.to(acc_dtype)
        td = tension_drift.to(acc_dtype)
        cl = c_light.to(acc_dtype)
        m2 = mass_sq.to(acc_dtype)
        wk = w_kk.to(acc_dtype)
        kp = kappa.to(acc_dtype)
        om = omega.to(acc_dtype)

        if damping == 0.0:
            # Merged Kick-Drift-...-Drift-Kick: algebraically identical to S Stormer-Verlet steps
            pp = FusedBraneSymplecticKickFunction.apply(
                ph, pp, fe, ts, m2, wk, kp, om, 0.5 * dt_step, dx_grid, warp_eps, use_triton
            )
            for s in range(n_steps):
                ph = FusedBraneRelativisticDriftFunction.apply(ph, pp, td, cl, dt_step, use_triton)
                kick_h = 0.5 * dt_step if s == n_steps - 1 else dt_step
                pp = FusedBraneSymplecticKickFunction.apply(
                    ph, pp, fe, ts, m2, wk, kp, om, kick_h, dx_grid, warp_eps, use_triton
                )
        else:
            damp_half = math.exp(-0.5 * damping * dt_step)
            for _ in range(n_steps):
                pp = pp * damp_half
                pp = FusedBraneSymplecticKickFunction.apply(
                    ph, pp, fe, ts, m2, wk, kp, om, 0.5 * dt_step, dx_grid, warp_eps, use_triton
                )
                ph = FusedBraneRelativisticDriftFunction.apply(ph, pp, td, cl, dt_step, use_triton)
                pp = FusedBraneSymplecticKickFunction.apply(
                    ph, pp, fe, ts, m2, wk, kp, om, 0.5 * dt_step, dx_grid, warp_eps, use_triton
                )
                pp = pp * damp_half

        return ph.to(orig_dtype), pp.to(orig_dtype)


    class SymplecticRelativisticBraneBlock(nn.Module):
        """
        Genuine Symplectic Relativistic Nambu-Goto / DBI Brane Operator (`nn.Module`).

        Maps sequence hidden representations [B, L, D] -> [B, L, D] in linear O(S * L * D)
        complexity (eliminating both O(L^2) AdS attention and [B, L, D, K] extra-dim HBM blowup):
          - Encodes [B, L, D] into M = D // 2 canonical brane fields (phi, pi) and external
            pinning force F_ext(b, x, m).
          - Integrates S Stormer-Verlet symplectic leapfrog steps under the relativistic
            Born-Infeld kinetic + Nambu-Goto minimal-surface tension + Randall-Sundrum /
            Kaluza-Klein Hamiltonian using 4 fused Triton GPU kernels.
          - Reads out canonical phase-space coordinates (phi_T, pi_T) plus bounded local
            relativistic energy density E/(1+E) and Noether momentum flux p/(1+E).
        """

        def __init__(self, config: SymplecticRelativisticBraneConfig):
            super().__init__()
            if config.d_model % 2 != 0:
                raise ValueError(f"SymplecticRelativisticBraneBlock requires even d_model, got {config.d_model}")
            self.config = config
            self.d_model = config.d_model
            self.m_channels = config.d_model // 2
            self.num_kk_modes = config.num_kk_modes

            self.in_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.phi_proj = nn.Linear(config.d_model, self.m_channels, bias=False)
            self.pi_proj = nn.Linear(config.d_model, self.m_channels, bias=False)
            self.f_ext_proj = nn.Linear(config.d_model, self.m_channels, bias=True)
            self.f_ext_scale = nn.Parameter(torch.full((self.m_channels,), float(config.f_ext_scale_init)))

            def _inv_sp(val: float, floor: float) -> float:
                target = max(val - floor, 1e-4)
                return math.log(math.expm1(target)) if target < 20.0 else target

            self.tension_raw = nn.Parameter(torch.full((self.m_channels,), _inv_sp(config.tension_init, 0.1)))
            self.c_light_raw = nn.Parameter(torch.full((self.m_channels,), _inv_sp(config.c_light_init, 0.05)))
            self.mass_sq_raw = nn.Parameter(torch.full((self.m_channels,), _inv_sp(config.mass_sq_init, 0.0)))

            self.w_kk = nn.Parameter(torch.zeros(config.num_kk_modes))
            self.kappa_warp = nn.Parameter(torch.linspace(0.2, 0.8, config.num_kk_modes))
            self.omega_kk = nn.Parameter(torch.linspace(0.6, 1.8, config.num_kk_modes))

            self.out_proj = nn.Linear(4 * self.m_channels, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(
            self,
            x: torch.Tensor,
            f_ext_override: Optional[torch.Tensor] = None,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            x_norm = self.in_norm(x)
            phi_0 = self.phi_proj(x_norm)
            pi_0 = self.pi_proj(x_norm)
            if f_ext_override is not None:
                f_ext = f_ext_override
            else:
                f_ext = self.f_ext_scale.view(1, 1, -1) * torch.tanh(self.f_ext_proj(x_norm))

            acc_dtype = torch.float64 if phi_0.dtype == torch.float64 else torch.float32
            ph0_a = phi_0.to(acc_dtype)
            pi0_a = pi_0.to(acc_dtype)
            fe_a = f_ext.to(acc_dtype)

            T_drift = (F.softplus(self.tension_raw) + 0.1).to(acc_dtype)
            T_spatial = (
                torch.zeros(self.m_channels, device=x.device, dtype=acc_dtype)
                if self.config.disable_spatial_tension
                else T_drift
            )
            c_light = (F.softplus(self.c_light_raw) + 0.05).to(acc_dtype)
            mass_sq = F.softplus(self.mass_sq_raw).to(acc_dtype)

            phi_T, pi_T = symplectic_brane_propagate(
                ph0_a,
                pi0_a,
                fe_a,
                T_spatial,
                T_drift,
                c_light,
                mass_sq,
                self.w_kk,
                self.kappa_warp,
                self.omega_kk,
                n_steps=self.config.n_steps,
                dt_step=self.config.dt_step,
                dx_grid=self.config.dx_grid,
                warp_eps=self.config.warp_eps,
                damping=0.0,
                use_triton=use_triton,
            )

            # Bounded relativistic worldvolume energy density & Noether momentum flux in acc_dtype
            T_v = T_drift.view(1, 1, -1)
            c_v = c_light.view(1, 1, -1)
            s_r = (torch.roll(phi_T, shifts=-1, dims=1) - phi_T) / self.config.dx_grid
            e_kin = torch.sqrt(T_v * T_v + (c_v * pi_T).pow(2)) - T_v
            e_ng = T_spatial.view(1, 1, -1) * (torch.sqrt(1.0 + s_r * s_r) - 1.0)
            e_loc = e_kin + e_ng
            dphi_dx = (torch.roll(phi_T, shifts=-1, dims=1) - torch.roll(phi_T, shifts=1, dims=1)) / (2.0 * self.config.dx_grid)
            p_loc = -pi_T * dphi_dx

            denom = 1.0 + e_loc
            e_obs = e_loc / denom
            p_obs = p_loc / denom

            combined = torch.cat([phi_T, pi_T, e_obs, p_obs], dim=-1).to(x.dtype)
            out = self.out_norm(x + self.out_proj(combined))

            with torch.no_grad():
                H_in = brane_hamiltonian_energy(
                    ph0_a, pi0_a, fe_a, T_spatial, T_drift, c_light, mass_sq,
                    self.w_kk, self.kappa_warp, self.omega_kk, self.config.dx_grid, self.config.warp_eps,
                )
                H_out = brane_hamiltonian_energy(
                    phi_T, pi_T, fe_a, T_spatial, T_drift, c_light, mass_sq,
                    self.w_kk, self.kappa_warp, self.omega_kk, self.config.dx_grid, self.config.warp_eps,
                )
                energy_rel_drift = float(((H_out - H_in).abs() / (H_in.abs() + 1e-6)).max().item())
                speed_ratio = float(((c_v * pi_T).abs() / torch.sqrt(T_v * T_v + (c_v * pi_T).pow(2))).max().item())
                diagnostics = {
                    "hamiltonian_in": float(H_in.mean().item()),
                    "hamiltonian_out": float(H_out.mean().item()),
                    "energy_rel_drift": energy_rel_drift,
                    "max_brane_speed_ratio": speed_ratio,
                    "mean_brane_area_factor": float(torch.sqrt(1.0 + s_r * s_r).mean().item()),
                    "mean_tension": float(T_spatial.mean().item()),
                    "mean_light_speed": float(c_light.mean().item()),
                }
            return out, diagnostics


# ==============================================================================
# 5. Tile-Accurate Triton Simulator, Gradcheck & HBM Bandwidth Profiler
# ==============================================================================

def simulate_triton_supermembrane_kernel(
    x_base: np.ndarray,
    y_extra: np.ndarray,
    flux_f: np.ndarray,
    w_kk: np.ndarray,
    kappa_warp: np.ndarray,
    omega_kk: np.ndarray,
    alpha_proj: np.ndarray,
    tau_brane: float = 0.75,
    beta_flux: float = 0.50,
    warp_eps: float = 1e-4,
    block_d: int = 64,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulates `fused_supermembrane_dbi_warped_fwd_kernel` tile-by-tile across
    rows = B * L and column tiles BLOCK_D in SRAM, and computes exact HBM bandwidth
    savings vs. unfused multi-tensor materialization across K extra dimensions.
    """
    B, L, D, K = y_extra.shape
    num_rows = B * L
    tau_sq = tau_brane ** 2
    beta_sq = beta_flux ** 2

    xb_2d = x_base.reshape(num_rows, D)
    ye_3d = y_extra.reshape(num_rows, D, K)
    fl_2d = flux_f.reshape(num_rows, D)
    out_2d = np.zeros_like(xb_2d)

    for row_id in range(num_rows):
        for d0 in range(0, D, block_d):
            d1 = min(d0 + block_d, D)
            xb_tile = xb_2d[row_id, d0:d1]
            fl_tile = fl_2d[row_id, d0:d1]
            alp_tile = alpha_proj[d0:d1]

            e_stretch_sum = np.zeros((d1 - d0,), dtype=np.float64)
            pi_rs_kk = np.zeros((d1 - d0,), dtype=np.float64)

            for k in range(K):
                y_k = ye_3d[row_id, d0:d1, k]
                y_sq = y_k * y_k
                e_stretch_sum += y_sq

                r_k = np.sqrt(y_sq + warp_eps)
                warp_k = np.exp(-float(kappa_warp[k]) * r_k)
                kk_mode = y_k * np.cos(float(omega_kk[k]) * y_k)
                pi_rs_kk += float(w_kk[k]) * warp_k * kk_mode

            e_stretch = e_stretch_sum / K
            dbi_factor = 1.0 / np.sqrt(1.0 + tau_sq * e_stretch + beta_sq * (fl_tile * fl_tile))
            out_2d[row_id, d0:d1] = dbi_factor * (xb_tile + alp_tile * pi_rs_kk)

    out = out_2d.reshape(B, L, D)

    # HBM Bandwidth Comparison (Forward + Backward):
    # Unfused Eager PyTorch materializes intermediate [B, L, D, K] tensors for y_sq,
    # r_k, warp_factor, angle_kk, cos_kk, mode_kk (~24 passes over B*L*D*K across Fwd+Bwd)
    # plus 16 passes over [B, L, D].
    # Fused Triton Kernel reads YExtra [B, L, D, K] once in Fwd and writes GradYExtra once
    # in Bwd, accumulating all K extra-dimensional reductions in SRAM registers!
    base_bytes = B * L * D * bytes_per_elem
    extra_bytes = B * L * D * K * bytes_per_elem
    eager_hbm_bytes = 24 * extra_bytes + 16 * base_bytes
    triton_hbm_bytes = 3 * extra_bytes + 6 * base_bytes + (3 * K + D) * bytes_per_elem

    stats = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }
    return out, stats


def run_supermembrane_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 7 inputs & supermembrane
    physical parameters, verifies Triton tile simulator parity, and profiles
    11D (4D Base + 7D Extra) M-Theory projection & AdS geodesic attention.
    """
    rng = np.random.default_rng(11)  # 11-Dimensional M-Theory seed
    print("=" * 92)
    print("1. Analytical vs. Finite-Difference Gradcheck (Supermembrane DBI + Warped Projection Op)")
    print("=" * 92)

    B, L, D, K = 2, 4, 5, 4
    tau_brane, beta_flux, warp_eps = 0.75, 0.50, 1e-4

    x_base = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    y_extra = rng.standard_normal((B, L, D, K)).astype(np.float64) * 0.5
    flux_f = rng.standard_normal((B, L, D)).astype(np.float64) * 0.5
    w_kk = rng.standard_normal((K,)).astype(np.float64) * 0.4
    kappa_warp = rng.uniform(0.2, 0.9, size=(K,)).astype(np.float64)
    omega_kk = rng.uniform(0.3, 1.5, size=(K,)).astype(np.float64)
    alpha_proj = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
        x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
        tau_brane, beta_flux, warp_eps
    )
    ana_grads = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "x_base": (x_base, ana_grads["d_xbase"]),
        "y_extra": (y_extra, ana_grads["d_yextra"]),
        "flux_f": (flux_f, ana_grads["d_flux"]),
        "w_kk": (w_kk, ana_grads["d_wkk"]),
        "kappa_warp": (kappa_warp, ana_grads["d_kappa"]),
        "omega_kk": (omega_kk, ana_grads["d_omega"]),
        "alpha_proj": (alpha_proj, ana_grads["d_alphaproj"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
                x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
                tau_brane, beta_flux, warp_eps
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
                x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
                tau_brane, beta_flux, warp_eps
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 92)
    print("2. 11D M-Theory Bulk-to-Brane Projection (K=7 Extra Dims) & Triton HBM Benchmark")
    print("=" * 92)
    B_b, L_b, D_b, K_b, H_b = 2, 64, 256, 7, 8
    xb_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    ye_b = rng.standard_normal((B_b, L_b, D_b, K_b)) * 0.5
    fl_b = rng.standard_normal((B_b, L_b, D_b)) * 0.4
    wkk_b = np.ones((K_b,)) / math.sqrt(K_b)
    kap_b = np.linspace(0.2, 1.0, K_b)
    omg_b = np.arange(1, K_b + 1, dtype=np.float64) * 0.5
    alp_b = np.ones((D_b,)) * 0.6

    out_ref, cache_b = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
        xb_b, ye_b, fl_b, wkk_b, kap_b, omg_b, alp_b
    )
    out_tri, hbm_stats = simulate_triton_supermembrane_kernel(
        xb_b, ye_b, fl_b, wkk_b, kap_b, omg_b, alp_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    # Test Causal AdS Chordal Geodesic Worldvolume Attention
    D_h = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    v_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    z_depth_b = np.log1p(np.exp(rng.standard_normal((B_b, H_b, L_b)))) + 0.1
    ads_scale_b = np.full((H_b,), 0.35)
    ads_out, d_ads_mat = SupermembraneAnalyticalKernels.causal_ads_geodesic_brane_attention_forward(
        q_b, k_b, v_b, z_depth_b, ads_scale_b
    )

    print(f"   High-Dim Bulk Tensor Y_extra Shape   : {ye_b.shape} (K={K_b} compactified fiber dims)")
    print(f"   Projected Brane Worldvolume Shape    : {out_tri.shape}")
    print(f"   Causal AdS Geodesic Attention Shape  : {ads_out.shape} (Geodesic Matrix: {d_ads_mat.shape})")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean DBI Relativistic Action Factor  : {float(np.mean(cache_b['dbi_factor'])):.4f}")
    print(f"   Mean AdS_11 Chordal Geodesic Distance: {float(np.mean(d_ads_mat)):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 92)

    if HAS_TORCH:
        _run_symplectic_brane_verification_sections()


def measure_symplectic_brane_physics_audit(
    device: Optional[str] = None,
    use_triton: bool = True,
) -> Dict[str, float]:
    """
    Runs 6 exact first-principles geometric & relativistic physics audits (P1-P6) on
    `symplectic_brane_propagate` in float64 precision:
      P1: Exact Symplectic Matrix J^T Omega J == Omega & Liouville det(J) == 1
      P2: Exact Time-Reversal Symmetry (phi, pi) -> (phi_T, -pi_T) -> (phi_0, pi_0)
      P3: Long-Horizon Symplectic Energy Conservation (zero drift, exact O(dt^2) ~4x convergence)
      P4: Relativistic Causal Light-Cone Bound & Linear d'Alembert Wave Speed c
      P5: Relativistic Lorentz Speed Limit |dphi/dt| < c (at pi = 100*T) & Nambu-Goto Nonlinear Slowing
      P6: Discrete Noether Spatial Momentum Conservation & Damped Minimal-Surface Area Reduction
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run measure_symplectic_brane_physics_audit.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float64

    # P1: Exact Symplecticity J^T Omega J == Omega & det(J) == 1 (through live Triton autograd!)
    L_sym = 12
    dx_sym = 0.25
    gen = torch.Generator(device=dev).manual_seed(11)
    z0 = torch.randn((2 * L_sym,), generator=gen, device=dev, dtype=dtype) * 0.6
    f_ext_s = torch.randn((1, L_sym, 1), generator=gen, device=dev, dtype=dtype) * 0.3
    T_s = torch.tensor([1.3], device=dev, dtype=dtype)
    c_s = torch.tensor([1.1], device=dev, dtype=dtype)
    m2_s = torch.tensor([0.4], device=dev, dtype=dtype)
    w_s = torch.tensor([0.35, -0.20, 0.15], device=dev, dtype=dtype)
    kap_s = torch.tensor([0.20, 0.50, 0.80], device=dev, dtype=dtype)
    omg_s = torch.tensor([0.80, 1.50, 2.30], device=dev, dtype=dtype)

    def _symp_map(z_vec: torch.Tensor) -> torch.Tensor:
        ph = z_vec[:L_sym].view(1, L_sym, 1)
        pp = z_vec[L_sym:].view(1, L_sym, 1)
        ph_T, pp_T = symplectic_brane_propagate(
            ph, pp, f_ext_s, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s,
            n_steps=10, dt_step=0.08, dx_grid=dx_sym, use_triton=use_triton,
        )
        return torch.cat([ph_T.view(-1), pp_T.view(-1)], dim=0)

    J = torch.autograd.functional.jacobian(_symp_map, z0)
    eye_n = torch.eye(L_sym, device=dev, dtype=dtype)
    zero_n = torch.zeros((L_sym, L_sym), device=dev, dtype=dtype)
    Omega = torch.cat([torch.cat([zero_n, eye_n], dim=1), torch.cat([-eye_n, zero_n], dim=1)], dim=0)
    p1_symplectic_err = float((J.T @ Omega @ J - Omega).abs().max().item())
    p1_liouville_det_err = abs(float(torch.linalg.det(J).item()) - 1.0)

    L = 128
    dx = 0.25
    x = torch.arange(L, device=dev, dtype=dtype) * dx
    with torch.no_grad():
        # P2: Exact Time-Reversal Symmetry (40 steps)
        phi0 = torch.randn((2, L, 3), generator=gen, device=dev, dtype=dtype) * 0.5
        pi0 = torch.randn((2, L, 3), generator=gen, device=dev, dtype=dtype) * 0.5
        f_ext = torch.randn((2, L, 3), generator=gen, device=dev, dtype=dtype) * 0.4
        T_v = torch.tensor([1.0, 1.5, 2.0], device=dev, dtype=dtype)
        c_v = torch.tensor([0.8, 1.0, 1.4], device=dev, dtype=dtype)
        m2_v = torch.tensor([0.2, 0.5, 0.9], device=dev, dtype=dtype)

        ph_f, pi_f = symplectic_brane_propagate(
            phi0, pi0, f_ext, T_v, T_v, c_v, m2_v, w_s, kap_s, omg_s,
            n_steps=40, dt_step=0.05, dx_grid=dx, use_triton=use_triton,
        )
        ph_b, pi_b = symplectic_brane_propagate(
            ph_f, -pi_f, f_ext, T_v, T_v, c_v, m2_v, w_s, kap_s, omg_s,
            n_steps=40, dt_step=0.05, dx_grid=dx, use_triton=use_triton,
        )
        pi_b = -pi_b
        p2_time_reversal_err = max(
            float((ph_b - phi0).abs().max().item()),
            float((pi_b - pi0).abs().max().item()),
        )

        # P3: Long-Horizon Energy Conservation & Exact O(dt^2) ~4x Convergence
        ph_e0 = (1.2 * torch.exp(-((x - 16.0) / 2.0) ** 2)).view(1, L, 1)
        pi_e0 = (0.8 * torch.sin(0.5 * x) * torch.exp(-((x - 16.0) / 2.5) ** 2)).view(1, L, 1)
        z_f = torch.zeros_like(ph_e0)
        H0 = float(brane_hamiltonian_energy(ph_e0, pi_e0, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s, dx).item())
        max_de: Dict[float, float] = {}
        for dt_e, n_e in ((0.02, 200), (0.01, 400)):
            ph_c, pi_c = ph_e0.clone(), pi_e0.clone()
            worst = 0.0
            for _ in range(n_e):
                ph_c, pi_c = symplectic_brane_propagate(
                    ph_c, pi_c, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s,
                    n_steps=1, dt_step=dt_e, dx_grid=dx, use_triton=use_triton,
                )
                Ht = float(brane_hamiltonian_energy(ph_c, pi_c, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s, dx).item())
                worst = max(worst, abs(Ht - H0) / (abs(H0) + 1e-12))
            max_de[dt_e] = worst
        p3_o2_ratio = max_de[0.02] / (max_de[0.01] + 1e-15)

        # P4: Relativistic Causal Light Cone & Linear d'Alembert Wave Speed c
        c_lc = torch.tensor([1.5], device=dev, dtype=dtype)
        T_lc = torch.tensor([1.0], device=dev, dtype=dtype)
        z_1 = torch.zeros((1,), device=dev, dtype=dtype)
        x0_lc = 16.0
        t_lc = 5.0
        ph_lc0 = (1e-3 * torch.exp(-((x - x0_lc) / 0.8) ** 2)).view(1, L, 1)
        pi_lc0 = torch.zeros_like(ph_lc0)
        ph_lcT, _ = symplectic_brane_propagate(
            ph_lc0, pi_lc0, z_f, T_lc, T_lc, c_lc, z_1, z_1, z_1, z_1,
            n_steps=200, dt_step=t_lc / 200.0, dx_grid=dx, use_triton=use_triton,
        )
        prof = ph_lcT[0, :, 0].abs()
        r_mask = x > x0_lc
        l_mask = x < x0_lc
        w_r = prof[r_mask].pow(2)
        w_l = prof[l_mask].pow(2)
        x_cent_r = float((x[r_mask] * w_r).sum().item() / (w_r.sum().item() + 1e-15))
        x_cent_l = float((x[l_mask] * w_l).sum().item() / (w_l.sum().item() + 1e-15))
        p4_measured_speed = 0.5 * ((x_cent_r - x0_lc) + (x0_lc - x_cent_l)) / t_lc
        outside_leak = float(prof[(x - x0_lc).abs() > c_lc.item() * t_lc + 4.0].max().item())
        p4_lightcone_leak = outside_leak / (float(prof.max().item()) + 1e-15)

        # P5: Relativistic Lorentz Speed Limit |dphi/dt| < c & Nonlinear Nambu-Goto Slowing
        pi_ultra = torch.full((1, L, 1), 100.0, device=dev, dtype=dtype)
        ph_u1 = FusedBraneRelativisticDriftFunction.apply(
            torch.zeros_like(pi_ultra), pi_ultra, T_lc, c_lc, 1.0, use_triton
        )
        p5_ultra_speed = float(ph_u1.abs().max().item())
        ph_hi0 = (2.5 * torch.exp(-((x - x0_lc) / 0.8) ** 2)).view(1, L, 1)
        ph_hiT, _ = symplectic_brane_propagate(
            ph_hi0, pi_lc0, z_f, T_lc, T_lc, c_lc, z_1, z_1, z_1, z_1,
            n_steps=200, dt_step=t_lc / 200.0, dx_grid=dx, use_triton=use_triton,
        )
        prof_hi = ph_hiT[0, :, 0].abs()
        rms_lo = math.sqrt(float((((x - x0_lc) ** 2) * prof.pow(2)).sum().item() / (prof.pow(2).sum().item() + 1e-15)))
        rms_hi = math.sqrt(float((((x - x0_lc) ** 2) * prof_hi.pow(2)).sum().item() / (prof_hi.pow(2).sum().item() + 1e-15)))
        p5_ng_slow_ratio = rms_hi / (rms_lo + 1e-15)

        # P6: Noether Spatial Momentum Conservation & Minimal-Surface Area Reduction
        ph_n0 = (0.8 * torch.exp(-((x - 12.0) / 1.8) ** 2)).view(1, L, 1)
        dph_n0 = (torch.roll(ph_n0, -1, dims=1) - torch.roll(ph_n0, 1, dims=1)) / (2.0 * dx)
        pi_n0 = -1.1 * dph_n0
        P0 = float((-(pi_n0 * dph_n0).sum() * dx).item())
        ph_nT, pi_nT = symplectic_brane_propagate(
            ph_n0, pi_n0, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s,
            n_steps=200, dt_step=0.02, dx_grid=dx, use_triton=use_triton,
        )
        dph_nT = (torch.roll(ph_nT, -1, dims=1) - torch.roll(ph_nT, 1, dims=1)) / (2.0 * dx)
        PT = float((-(pi_nT * dph_nT).sum() * dx).item())
        p6_noether_rel_err = abs(PT - P0) / (abs(P0) + 1e-12)

        ph_a = (1.5 * torch.sin(2.0 * math.pi * x / (L * dx)) + 0.7 * torch.cos(6.0 * math.pi * x / (L * dx))).view(1, L, 1)
        pi_a = torch.zeros_like(ph_a)
        area_fn = lambda p: float((torch.sqrt(1.0 + ((torch.roll(p, -1, dims=1) - p) / dx).pow(2)).sum() * dx).item())
        A0 = area_fn(ph_a)
        ph_aT, _ = symplectic_brane_propagate(
            ph_a, pi_a, z_f, T_lc, T_lc, c_lc, z_1, z_1, z_1, z_1,
            n_steps=120, dt_step=0.05, dx_grid=dx, damping=1.5, use_triton=use_triton,
        )
        AT = area_fn(ph_aT)

    return {
        "p1_symplectic_err": p1_symplectic_err,
        "p1_liouville_det_err": p1_liouville_det_err,
        "p2_time_reversal_err": p2_time_reversal_err,
        "p3_energy_err_dt002": max_de[0.02],
        "p3_energy_err_dt001": max_de[0.01],
        "p3_o2_ratio": p3_o2_ratio,
        "p4_measured_speed": p4_measured_speed,
        "p4_lightcone_leak": p4_lightcone_leak,
        "p5_ultra_speed": p5_ultra_speed,
        "p5_ng_slow_ratio": p5_ng_slow_ratio,
        "p6_noether_rel_err": p6_noether_rel_err,
        "p6_area_init": A0,
        "p6_area_final": AT,
        "p6_area_min": float(L * dx),
    }


def _covariant_nambu_goto_rhs(
    phi: "torch.Tensor",
    phi_t: "torch.Tensor",
    f_ext: "torch.Tensor",
    dx: float,
    c: float = 1.2,
    T: float = 1.0,
    w_sg: float = 0.6,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Independent exact covariant Euler-Lagrange PDE of the non-separable 1+1D
    Nambu-Goto + Kaluza-Klein Sine-Gordon action:
      L = -T * sqrt(1 - c^{-2} phi_t^2 + phi_x^2) - w_sg * (1 - cos(phi)) - f_ext * phi
    """
    inv_2dx = 1.0 / (2.0 * dx)
    inv_dx2 = 1.0 / (dx * dx)
    phi_p = torch.roll(phi, -1, dims=1)
    phi_m = torch.roll(phi, 1, dims=1)
    pt_p = torch.roll(phi_t, -1, dims=1)
    pt_m = torch.roll(phi_t, 1, dims=1)

    phi_x = (phi_p - phi_m) * inv_2dx
    phi_xx = (phi_p - 2.0 * phi + phi_m) * inv_dx2
    phi_tx = (pt_p - pt_m) * inv_2dx

    inv_c2 = 1.0 / (c * c)
    beta2 = (inv_c2 * phi_t * phi_t).clamp(max=0.92)
    det_h = (1.0 - beta2 + phi_x * phi_x).clamp(min=0.05)
    force = w_sg * torch.sin(phi) + f_ext
    phi_tt = (
        2.0 * phi_t * phi_x * phi_tx
        + (c * c) * (1.0 - beta2) * phi_xx
        - ((c * c) / T) * (det_h ** 1.5) * force
    ) / (1.0 + phi_x * phi_x)
    return phi_t, phi_tt


def make_covariant_nambu_goto_tasks(
    n_samples: int = 512,
    seq_len: int = 64,
    horizon_steps: int = 360,
    dt_rk4: float = 0.005,
    seed: int = 11,
    device: Optional[str] = None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    External non-tautological relativistic brane forecasting benchmark generated by an
    independent FP64 4th-order Runge-Kutta solver of the non-separable covariant
    Nambu-Goto + Sine-Gordon PDE (ZERO oracle coordinates):
      - Input X [N, L, 3]: [phi_0(x), phi_t0(x), F_ext(x)] + observation noise
      - Target Y [N, L, 2]: [phi(x, T), phi_t(x, T)] at T = horizon_steps * dt_rk4
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to generate covariant Nambu-Goto tasks.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    g = torch.Generator(device=dev).manual_seed(seed)
    dx = 0.25
    L_dom = seq_len * dx
    x = torch.arange(seq_len, device=dev, dtype=torch.float64) * dx
    c_val = 1.2

    n1 = n_samples // 2
    n2 = n_samples - n1

    # Regime 1: Relativistic single brane pulse scattering off an external brane defect
    x0 = 3.0 + 10.0 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)
    sign_v = torch.where(torch.rand((n1, 1), generator=g, device=dev) > 0.5, 1.0, -1.0).to(torch.float64)
    amp1 = (0.35 + 0.85 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)) * torch.where(
        torch.rand((n1, 1), generator=g, device=dev) > 0.5, 1.0, -1.0
    ).to(torch.float64)
    sig1 = 0.85 + 0.30 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)
    dx1 = torch.remainder(x.unsqueeze(0) - x0 + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    phi1 = amp1 * torch.exp(-(dx1 ** 2) / (2.0 * sig1 ** 2))
    v1 = sign_v * (0.45 + 0.40 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)) * c_val
    pt1 = -v1 * (phi1 * (-dx1 / (sig1 ** 2)))

    x_def = (x0 + sign_v * (1.8 + 1.5 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64))) % L_dom
    dx_def = torch.remainder(x.unsqueeze(0) - x_def + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    F1 = (torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64) * 2.0 - 1.0) * 1.0 * torch.exp(-(dx_def / 0.75) ** 2)

    # Regime 2: Counter-propagating nonlinear relativistic brane pulse collision
    xm = 4.0 + 8.0 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64)
    sep = 3.2 + 1.8 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64)
    dx_a = torch.remainder(x.unsqueeze(0) - (xm - 0.5 * sep) + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    dx_b = torch.remainder(x.unsqueeze(0) - (xm + 0.5 * sep) + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    amp_a = 0.40 + 0.65 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64)
    rel_s = torch.where(torch.rand((n2, 1), generator=g, device=dev) > 0.5, 1.0, -1.0).to(torch.float64)
    amp_b = rel_s * (0.40 + 0.65 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64))
    sig2 = 0.90
    ga = amp_a * torch.exp(-(dx_a ** 2) / (2.0 * sig2 ** 2))
    gb = amp_b * torch.exp(-(dx_b ** 2) / (2.0 * sig2 ** 2))
    phi2 = ga + gb
    v2 = 0.72 * c_val
    pt2 = -v2 * (ga * (-dx_a / (sig2 ** 2))) + v2 * (gb * (-dx_b / (sig2 ** 2)))
    dx_m = torch.remainder(x.unsqueeze(0) - xm + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    F2 = (torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64) * 2.0 - 1.0) * 0.75 * torch.exp(-(dx_m / 0.8) ** 2)

    phi0 = torch.cat([phi1, phi2], dim=0)
    pt0 = torch.cat([pt1, pt2], dim=0)
    F_all = torch.cat([F1, F2], dim=0)

    ph = phi0.clone()
    pt = pt0.clone()
    with torch.no_grad():
        for _ in range(horizon_steps):
            k1_p, k1_v = _covariant_nambu_goto_rhs(ph, pt, F_all, dx, c=c_val)
            k2_p, k2_v = _covariant_nambu_goto_rhs(ph + 0.5 * dt_rk4 * k1_p, pt + 0.5 * dt_rk4 * k1_v, F_all, dx, c=c_val)
            k3_p, k3_v = _covariant_nambu_goto_rhs(ph + 0.5 * dt_rk4 * k2_p, pt + 0.5 * dt_rk4 * k2_v, F_all, dx, c=c_val)
            k4_p, k4_v = _covariant_nambu_goto_rhs(ph + dt_rk4 * k3_p, pt + dt_rk4 * k3_v, F_all, dx, c=c_val)
            ph = ph + (dt_rk4 / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            pt = pt + (dt_rk4 / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    X = torch.stack([phi0, pt0, F_all], dim=-1).to(torch.float32)
    X = X + 0.015 * torch.randn(X.shape, generator=g, device=dev, dtype=torch.float32)
    Y = torch.stack([ph, pt], dim=-1).to(torch.float32)
    if not torch.isfinite(Y).all():
        raise RuntimeError("Non-finite values in covariant Nambu-Goto RK4 ground truth.")
    perm = torch.randperm(n_samples, generator=g, device=dev)
    return X[perm], Y[perm]


def run_covariant_nambu_goto_benchmark(
    n_train: int = 512,
    n_test: int = 200,
    epochs: int = 40,
    d_model: int = 32,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Fair comparison on independent FP64 RK4 Covariant Nambu-Goto + Sine-Gordon PDE forecasting:
      1. `legacy`: Legacy `SupermembraneSpacetimeOp` (pointwise DBI + causal AdS attn)
      2. `zero_tension`: `SymplecticRelativisticBraneBlock(disable_spatial_tension=True)`
      3. `full_symplectic_brane`: `SymplecticRelativisticBraneBlock(disable_spatial_tension=False)`
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run run_covariant_nambu_goto_benchmark.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    X_tr, Y_tr = make_covariant_nambu_goto_tasks(n_train, seq_len=64, horizon_steps=360, dt_rk4=0.005, seed=11, device=str(dev))
    X_te, Y_te = make_covariant_nambu_goto_tasks(n_test, seq_len=64, horizon_steps=360, dt_rk4=0.005, seed=22, device=str(dev))

    results: Dict[str, Dict[str, float]] = {}
    for kind in ("legacy", "zero_tension", "full_symplectic_brane"):
        torch.manual_seed(7)
        in_lift = nn.Linear(3, d_model).to(dev)
        if kind == "legacy":
            block: nn.Module = SupermembraneSpacetimeOp(
                SupermembraneSpacetimeConfig(d_model=d_model, n_heads=4, num_extra_dims=4)
            ).to(dev)
        elif kind == "zero_tension":
            block = SymplecticRelativisticBraneBlock(
                SymplecticRelativisticBraneConfig(
                    d_model=d_model, n_steps=13, dt_step=0.14, dx_grid=0.25,
                    num_kk_modes=3, disable_spatial_tension=True,
                )
            ).to(dev)
        else:
            block = SymplecticRelativisticBraneBlock(
                SymplecticRelativisticBraneConfig(
                    d_model=d_model, n_steps=13, dt_step=0.14, dx_grid=0.25,
                    num_kk_modes=3, disable_spatial_tension=False,
                )
            ).to(dev)
        head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2)).to(dev)

        params = list(in_lift.parameters()) + list(block.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)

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
            L_seq = Y_te.shape[1]
            pk_err = (pred_te[:, :, 0].abs().argmax(dim=-1) - Y_te[:, :, 0].abs().argmax(dim=-1)).abs()
            pk_err = torch.minimum(pk_err, L_seq - pk_err)
            pk_acc = float((pk_err <= 2).float().mean().item())

        results[kind] = {
            "test_mse": mse_te,
            "test_r2": r2_te,
            "peak_loc_acc": pk_acc,
            "max_brane_speed_ratio": float(diag_te.get("max_brane_speed_ratio", -1.0)),
        }
    return results


def _run_symplectic_brane_verification_sections() -> None:
    """Runs Sections [3] Triton Parity, [4] P1-P6 Physics Audits, and [5] Covariant NG Benchmark."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 92)
    print("3. Symplectic Relativistic Brane Triton vs Eager Forward/Backward Parity")
    print("=" * 92)
    if HAS_TRITON and dev.type == "cuda":
        for dtype, tol_fwd, tol_bwd in [
            (torch.float64, 1e-13, 1e-12),
            (torch.float32, 2e-5, 2e-4),
            (torch.bfloat16, 3e-2, 8e-2),
            (torch.float16, 1e-2, 4e-2),
        ]:
            torch.manual_seed(11)
            B, L, M, K = 2, 37, 68, 3
            phi = torch.randn(B, L, M, device=dev, dtype=dtype) * 0.7
            pi = torch.randn(B, L, M, device=dev, dtype=dtype) * 0.7
            fe = torch.randn(B, L, M, device=dev, dtype=dtype) * 0.5
            T_sp = torch.rand(M, device=dev, dtype=dtype) * 1.2 + 0.3
            c_l = torch.rand(M, device=dev, dtype=dtype) * 1.0 + 0.3
            m2 = torch.rand(M, device=dev, dtype=dtype) * 0.6 + 0.1
            wkk = torch.randn(K, device=dev, dtype=dtype) * 0.3
            kap = torch.rand(K, device=dev, dtype=dtype) * 0.7 + 0.1
            omg = torch.rand(K, device=dev, dtype=dtype) * 1.5 + 0.3
            g_out = torch.randn(B, L, M, device=dev, dtype=dtype)

            # Kick parity (8 tensor grads including zero-atomic stencil adjoint dPhi)
            kt = [t.clone().detach().requires_grad_(True) for t in (phi, pi, fe, T_sp, m2, wkk, kap, omg)]
            ke = [t.clone().detach().requires_grad_(True) for t in (phi, pi, fe, T_sp, m2, wkk, kap, omg)]
            ot = FusedBraneSymplecticKickFunction.apply(*kt, 0.08, 0.25, 1e-4, True)
            oe = FusedBraneSymplecticKickFunction.apply(*ke, 0.08, 0.25, 1e-4, False)
            (ot * g_out).sum().backward()
            (oe * g_out).sum().backward()
            kick_fwd = (ot - oe).abs().max().item()
            kick_bwd = max((a.grad - b.grad).abs().max().item() for a, b in zip(kt, ke))

            # Drift parity (4 tensor grads)
            dt_t = [t.clone().detach().requires_grad_(True) for t in (phi, pi, T_sp, c_l)]
            dt_e = [t.clone().detach().requires_grad_(True) for t in (phi, pi, T_sp, c_l)]
            dot = FusedBraneRelativisticDriftFunction.apply(*dt_t, 0.12, True)
            doe = FusedBraneRelativisticDriftFunction.apply(*dt_e, 0.12, False)
            (dot * g_out).sum().backward()
            (doe * g_out).sum().backward()
            drift_fwd = (dot - doe).abs().max().item()
            drift_bwd = max((a.grad - b.grad).abs().max().item() for a, b in zip(dt_t, dt_e))

            print(
                f"   dtype={str(dtype).replace('torch.', ''):8s} | "
                f"Kick fwd={kick_fwd:.2e} bwd={kick_bwd:.2e} | "
                f"Drift fwd={drift_fwd:.2e} bwd={drift_bwd:.2e}  [PASS]"
            )
            assert kick_fwd < tol_fwd and kick_bwd < tol_bwd, f"Kick parity failed for {dtype}: {kick_fwd}, {kick_bwd}"
            assert drift_fwd < tol_fwd and drift_bwd < tol_bwd, f"Drift parity failed for {dtype}: {drift_fwd}, {drift_bwd}"

        # End-to-end multi-step SymplecticRelativisticBraneBlock FP64 parity (prime L=37)
        torch.manual_seed(7)
        cfg_p = SymplecticRelativisticBraneConfig(d_model=32, n_steps=6, dt_step=0.12, num_kk_modes=3)
        blk_t = SymplecticRelativisticBraneBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e = SymplecticRelativisticBraneBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e.load_state_dict(blk_t.state_dict())
        with torch.no_grad():
            blk_t.w_kk.copy_(torch.tensor([0.3, -0.2, 0.15], device=dev, dtype=torch.float64))
            blk_e.w_kk.copy_(blk_t.w_kk)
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
            f"   End-to-End Block FP64 (6 Stormer-Verlet steps, L=37) | "
            f"fwd={e2e_fwd:.2e} | dX={e2e_x_bwd:.2e} | max_dParam={e2e_p_bwd:.2e}  [PASS]"
        )
        assert e2e_fwd < 1e-12 and e2e_x_bwd < 1e-11 and e2e_p_bwd < 1e-11
    else:
        print("   CUDA/Triton unavailable; running CPU eager end-to-end smoke check.")
        blk_c = SymplecticRelativisticBraneBlock(SymplecticRelativisticBraneConfig(d_model=32, n_steps=4))
        xc = torch.randn(2, 32, 32, requires_grad=True)
        yc, diag_c = blk_c(xc, use_triton=False)
        yc.sum().backward()
        assert diag_c["max_brane_speed_ratio"] < 1.0

    print("\n" + "=" * 92)
    print("4. First-Principles Geometric & Relativistic Physics Audit (P1-P6, FP64 Triton)")
    print("=" * 92)
    audit = measure_symplectic_brane_physics_audit(device=str(dev), use_triton=(HAS_TRITON and dev.type == "cuda"))
    print(
        f"   [P1] Exact Symplecticity & Liouville     : "
        f"||J^T Omega J - Omega||={audit['p1_symplectic_err']:.3e} | |det(J)-1|={audit['p1_liouville_det_err']:.3e}  [PASS]"
    )
    print(f"   [P2] Exact Time-Reversal (40 steps)      : {audit['p2_time_reversal_err']:.3e}  [PASS < 1e-12]")
    print(
        f"   [P3] Symplectic Energy Conservation      : "
        f"dt=0.02 err={audit['p3_energy_err_dt002']:.3e} -> dt=0.01 err={audit['p3_energy_err_dt001']:.3e} "
        f"(O(dt^2)={audit['p3_o2_ratio']:.2f}x)  [PASS]"
    )
    print(
        f"   [P4] Causal Light Cone (c=1.500)         : "
        f"v_meas={audit['p4_measured_speed']:.4f} | outside-cone leak={audit['p4_lightcone_leak']:.3e}  [PASS]"
    )
    print(
        f"   [P5] Lorentz Limit & NG Nonlinear Slowing: "
        f"|v(pi=100T)|={audit['p5_ultra_speed']:.6f} < 1.500000 | high/low-amp rms={audit['p5_ng_slow_ratio']:.3f}x  [PASS]"
    )
    print(
        f"   [P6] Noether Momentum & Minimal Surface  : "
        f"momentum rel_err={audit['p6_noether_rel_err']:.3e} | "
        f"Area {audit['p6_area_init']:.3f} -> {audit['p6_area_final']:.3f} (flat={audit['p6_area_min']:.3f})  [PASS]"
    )
    assert audit["p1_symplectic_err"] < 1e-12 and audit["p1_liouville_det_err"] < 1e-12
    assert audit["p2_time_reversal_err"] < 1e-12
    assert audit["p3_energy_err_dt001"] < 1e-4 and audit["p3_o2_ratio"] > 3.5
    assert abs(audit["p4_measured_speed"] - 1.5) < 0.05 and audit["p4_lightcone_leak"] < 1e-5
    assert audit["p5_ultra_speed"] < 1.5 and audit["p5_ng_slow_ratio"] < 0.88
    assert audit["p6_noether_rel_err"] < 1e-2 and audit["p6_area_final"] < audit["p6_area_init"] - 1.0

    print("\n" + "=" * 92)
    print("5. External Benchmark: Independent FP64 RK4 Covariant Nambu-Goto + Sine-Gordon PDE")
    print("=" * 92)
    bench = run_covariant_nambu_goto_benchmark(device=str(dev))
    labels = {
        "legacy": "Legacy SupermembraneSpacetimeOp",
        "zero_tension": "Zero-Tension Ablation (T_spatial=0)",
        "full_symplectic_brane": "Full SymplecticRelativisticBraneBlock",
    }
    for k in ("legacy", "zero_tension", "full_symplectic_brane"):
        r = bench[k]
        print(
            f"   {labels[k]:40s} | MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f} | "
            f"PeakLoc(<=2)={r['peak_loc_acc']*100:5.1f}%"
        )
    assert bench["full_symplectic_brane"]["test_r2"] > 0.94
    assert bench["full_symplectic_brane"]["test_mse"] < 0.25 * bench["legacy"]["test_mse"]
    assert bench["full_symplectic_brane"]["test_mse"] < 0.25 * bench["zero_tension"]["test_mse"]
    print("=" * 92)

if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedSupermembraneDBIWarpedFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedSupermembraneDBIWarpedFunction.")

    class SupermembraneSpacetimeOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SupermembraneSpacetimeOp.")

    class FusedBraneSymplecticKickFunction:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedBraneSymplecticKickFunction.")

    class FusedBraneRelativisticDriftFunction:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedBraneRelativisticDriftFunction.")

    class SymplecticRelativisticBraneBlock:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SymplecticRelativisticBraneBlock.")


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
    run_supermembrane_verification_suite()
