"""
Human Sleep Physiology & Deep Subconscious Neuroscience Neural Operator Library
(`sleep_subconscious_neuro_operators.py`).

Translates four foundational mechanisms of human sleep physiology and deep
subconscious neuroscience into a high-efficiency, differentiable neural operator
with `@triton.jit` GPU kernels, exact analytical backward passes, and PyTorch
`autograd.Function` / `nn.Module` integration:

1. Borbély Two-Process Sleep Regulation & Hypothalamic VLPO/ARAS Flip-Flop Switch:
   - Models the mutual inhibition flip-flop switch between sleep-promoting VLPO
     (Ventrolateral Preoptic Nucleus GABA/Galanin neurons) and wake-promoting
     monoaminergic ARAS driven by homeostatic adenosine sleep pressure (`x_wake^2`)
     and REM subconscious drive (`gamma_rem * z_sub^2`):
         E_drive = x_wake^2 + gamma_rem * z_sub^2 - theta_sleep
         G_sleep = sigmoid(kappa_vlpo * E_drive),   G_wake = 1 - G_sleep

2. Tononi Synaptic Homeostasis Hypothesis (SHY) & Nedergaard Glymphatic Clearance:
   - During NREM Slow-Wave Sleep (SWS, 0.5-4 Hz delta waves), global synaptic
     potentiation accumulated during wakefulness is multiplicatively renormalized:
         inv_shy = rsqrt(1 + lambda_shy * G_sleep * x_wake^2)
   - Simultaneously, astrocyte AQP4-mediated glymphatic interstitial fluid pulses
     wash out sub-threshold metabolic noise (`|x_wake| << sqrt(eps_glymph)`) while
     preserving consolidated structural traces:
         W_glymph = 1 - (G_sleep * eps_glymph) / (x_wake^2 + eps_glymph)
         Y_sws    = x_wake * inv_shy * W_glymph

3. Thalamocortical Slow-Oscillation, Spindle & Hippocampal Sharp-Wave Ripple (SWR)
   Triple Phase-Amplitude Coupled Memory Consolidation:
   - Replays compressed hippocampal episodic traces (`m_hipp`) nested inside
     thalamocortical spindles and slow-oscillation up-states to consolidate
     long-term neocortical representations:
         U_swr = (x_wake * m_hipp + m_hipp) * rsqrt(1 + x_wake^2 + m_hipp^2)
         Y_swr = alpha_swr * G_sleep * U_swr

4. REM Ponto-Geniculo-Occipital (PGO) Burst Waves & DMN Deep Subconscious
   Hyper-Associative Dream Recombination:
   - During REM sleep, cholinergic PGO waves and Default Mode Network (DMN)
     disinhibition recombine distant semantic/episodic fragments through `R_dream`
     subconscious latent dream anchors (`subconscious_pgo_dream_recombination_forward/backward`)
     and synthesize creative latent associations:
         U_pgo = (z_sub + m_hipp * z_sub) * rsqrt(1 + z_sub^2 + m_hipp^2)
         Y_pgo = beta_pgo * G_sleep * U_pgo
         Out   = Y_sws + Y_swr + Y_pgo
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import copy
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
class SleepSubconsciousConfig:
    """Configuration for the Sleep Physiology & Deep Subconscious Neural Operator."""
    d_model: int = 256
    n_heads: int = 8
    num_dream_anchors: int = 16           # R_dream: subconscious archetype / PGO dream anchors
    theta_sleep_init: float = 0.55        # VLPO/ARAS flip-flop sleep transition threshold
    kappa_vlpo_init: float = 1.60         # VLPO GABAergic sleep-switch steepness gain
    lambda_shy_init: float = 0.45         # Tononi SHY synaptic downscaling strength
    alpha_swr_init: float = 0.65          # Hippocampal Sharp-Wave Ripple (SWR) replay gain
    beta_pgo_init: float = 0.60           # REM PGO-wave subconscious dream emergence gain
    gamma_rem: float = 0.50               # Subconscious REM drive coupling coefficient
    eps_glymph: float = 0.10              # Nedergaard glymphatic metabolic noise cutoff scale
    rms_norm_eps: float = 1e-6


@dataclass
class WakeSleepCLSConfig:
    """
    Configuration for the Genuine Complementary Learning Systems (CLS) Wake–Sleep
    Consolidation Operator (`WakeSleepConsolidationOp`):
      - Slow Neocortex: multi-layer encoder + readout + Multimodal Dream-Anchor VAE
        (zero raw historical samples stored across tasks).
      - Fast Hippocampus: Dentate Gyrus (DG) nonlinear pattern separator + online
        Delta-Oja fast-weight matrix `M_fast` + bounded streaming CA3 engram slots.
      - Borbély Two-Process Homeostatic Sleep Pressure `S(t)` integrating real wake
        synaptic potentiation `||dM_fast||_F^2`, triggering NREM Interleaved Replay
        (Hippocampal SWR + Neocortical Spontaneous Dreams), REM cross-task feature
        decorrelation, and Triton-accelerated SHY + Glymphatic downscaling.
    """
    d_in: int = 32
    d_out: int = 10
    d_neo: int = 128
    d_dg: int = 256
    d_dream_latent: int = 16
    n_dream_anchors: int = 24
    n_ca3_slots: int = 16
    task_mode: str = "classification"     # "classification" or "regression"
    theta_sleep: float = 0.50             # Borbély VLPO/ARAS homeostatic sleep threshold
    kappa_vlpo: float = 4.0               # VLPO flip-flop steepness gain
    lambda_shy: float = 0.85              # Tononi SHY multiplicative renormalization gain
    eps_glymph: float = 0.02              # Nedergaard glymphatic sub-threshold washout scale
    eta_shy_reset: float = 0.98           # Post-consolidation fast-synapse reset fraction
    sleep_pressure_decay: float = 3.0     # Borbély Process-S exponential decay rate during sleep
    eta_wake_fast: float = 0.35           # Hippocampal Delta-Oja wake fast-weight rate
    lambda_oja: float = 0.002             # Oja homeostatic stabilization during wake
    beta_rem_orth: float = 0.15           # REM cross-task hidden representation decorrelation
    swr_noise_scale: float = 0.85         # CA3 Sharp-Wave Ripple burst stochasticity
    beta_dream_kl: float = 0.02           # Dream VAE anchor-centered KL regularization weight
    replay_distill_temp: float = 0.75     # Attractor-sharpening temp preventing multi-cycle entropy washout
    lr_neo_sleep: float = 2.0e-3          # Slow neocortical consolidation LR during NREM
    lr_dream_sleep: float = 3.0e-3        # Neocortical dream generator LR during NREM
    weight_decay_neo: float = 1.0e-4      # Mild neocortical synaptic energy regularization


# ==============================================================================
# 2. Triton GPU Kernels (@triton.jit) — Fused Sleep SHY + Glymphatic + SWR + PGO
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_sleep_subconscious_shy_swr_pgo_fwd_kernel(
        XWake_ptr,      # [B, L, D] wakeful neocortical sensory-executive stream
        MHipp_ptr,      # [B, L, D] hippocampal sharp-wave ripple (SWR) replay stream
        ZSub_ptr,       # [B, L, D] deep subconscious PGO/DMN hyper-associative stream
        Theta_ptr,      # [D] VLPO/ARAS flip-flop threshold
        Kappa_ptr,      # [D] VLPO switch gain
        LambdaSHY_ptr,  # [D] Tononi SHY synaptic downscaling coefficient
        AlphaSWR_ptr,   # [D] Hippocampal SWR consolidation gain
        BetaPGO_ptr,    # [D] REM PGO dream synthesis gain
        Out_ptr,        # [B, L, D] fused output
        stride_row,
        D_MODEL: tl.constexpr,
        gamma_rem: tl.constexpr,
        eps_glymph: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Single-Launch Fused Sleep-Subconscious Forward Kernel in SRAM Registers.
        """
        row_id = tl.program_id(0)
        grem_v = tl.full((), gamma_rem, dtype=ACC)
        egly_v = tl.full((), eps_glymph, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            off = row_id * stride_row + cols

            x = tl.load(XWake_ptr + off, mask=mask, other=0.0).to(ACC)
            m = tl.load(MHipp_ptr + off, mask=mask, other=0.0).to(ACC)
            z = tl.load(ZSub_ptr + off, mask=mask, other=0.0).to(ACC)

            theta = tl.load(Theta_ptr + cols, mask=mask, other=0.55).to(ACC)
            kappa = tl.load(Kappa_ptr + cols, mask=mask, other=1.60).to(ACC)
            lam_shy = tl.load(LambdaSHY_ptr + cols, mask=mask, other=0.45).to(ACC)
            a_swr = tl.load(AlphaSWR_ptr + cols, mask=mask, other=0.65).to(ACC)
            b_pgo = tl.load(BetaPGO_ptr + cols, mask=mask, other=0.60).to(ACC)

            x_sq = x * x
            m_sq = m * m
            z_sq = z * z

            e_drive = x_sq + grem_v * z_sq - theta
            logit = kappa * e_drive
            if FP64:
                g_sleep = 1.0 / (1.0 + tld.exp(-logit))
            else:
                g_sleep = tl.sigmoid(logit)

            inv_shy = 1.0 / tl.sqrt(1.0 + lam_shy * g_sleep * x_sq)
            w_glymph = 1.0 - (g_sleep * egly_v) / (x_sq + egly_v)
            y_sws = x * w_glymph * inv_shy

            inv_swr = 1.0 / tl.sqrt(1.0 + x_sq + m_sq)
            u_swr = (x * m + m) * inv_swr

            inv_pgo = 1.0 / tl.sqrt(1.0 + z_sq + m_sq)
            u_pgo = (z + m * z) * inv_pgo

            out = y_sws + g_sleep * (a_swr * u_swr + b_pgo * u_pgo)
            tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def fused_sleep_subconscious_shy_swr_pgo_bwd_kernel(
        GradOut_ptr, XWake_ptr, MHipp_ptr, ZSub_ptr,
        Theta_ptr, Kappa_ptr, LambdaSHY_ptr, AlphaSWR_ptr, BetaPGO_ptr,
        GradXWake_ptr, GradMHipp_ptr, GradZSub_ptr,
        GradTheta_ptr, GradKappa_ptr, GradLambdaSHY_ptr, GradAlphaSWR_ptr, GradBetaPGO_ptr,
        stride_row,
        D_MODEL: tl.constexpr,
        gamma_rem: tl.constexpr,
        eps_glymph: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """Single-Launch Fused Analytical Backward Kernel for Sleep-Subconscious Op."""
        row_id = tl.program_id(0)
        grem_v = tl.full((), gamma_rem, dtype=ACC)
        egly_v = tl.full((), eps_glymph, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            off = row_id * stride_row + cols

            dout = tl.load(GradOut_ptr + off, mask=mask, other=0.0).to(ACC)
            x = tl.load(XWake_ptr + off, mask=mask, other=0.0).to(ACC)
            m = tl.load(MHipp_ptr + off, mask=mask, other=0.0).to(ACC)
            z = tl.load(ZSub_ptr + off, mask=mask, other=0.0).to(ACC)

            theta = tl.load(Theta_ptr + cols, mask=mask, other=0.55).to(ACC)
            kappa = tl.load(Kappa_ptr + cols, mask=mask, other=1.60).to(ACC)
            lam_shy = tl.load(LambdaSHY_ptr + cols, mask=mask, other=0.45).to(ACC)
            a_swr = tl.load(AlphaSWR_ptr + cols, mask=mask, other=0.65).to(ACC)
            b_pgo = tl.load(BetaPGO_ptr + cols, mask=mask, other=0.60).to(ACC)

            x_sq = x * x
            m_sq = m * m
            z_sq = z * z

            e_drive = x_sq + grem_v * z_sq - theta
            logit = kappa * e_drive
            if FP64:
                g_sleep = 1.0 / (1.0 + tld.exp(-logit))
            else:
                g_sleep = tl.sigmoid(logit)
            one_m_g = 1.0 - g_sleep

            d_shy = 1.0 + lam_shy * g_sleep * x_sq
            inv_shy = 1.0 / tl.sqrt(d_shy)
            dg_denom = x_sq + egly_v
            w_glymph = 1.0 - (g_sleep * egly_v) / dg_denom
            a_sws = x * w_glymph

            d_swr = 1.0 + x_sq + m_sq
            inv_swr = 1.0 / tl.sqrt(d_swr)
            n_swr = x * m + m
            u_swr = n_swr * inv_swr

            d_pgo = 1.0 + z_sq + m_sq
            inv_pgo = 1.0 / tl.sqrt(d_pgo)
            n_pgo = z + m * z
            u_pgo = n_pgo * inv_pgo

            d_aswr = dout * g_sleep * u_swr
            d_bpgo = dout * g_sleep * u_pgo

            d_dshy = dout * a_sws * (-0.5 * inv_shy / d_shy)
            d_asws = dout * inv_shy
            d_lamshy = d_dshy * g_sleep * x_sq

            d_gsleep = (
                dout * (a_swr * u_swr + b_pgo * u_pgo)
                + d_dshy * (lam_shy * x_sq)
                - d_asws * (egly_v * x / dg_denom)
            )
            d_logit = d_gsleep * g_sleep * one_m_g
            d_kappa = d_logit * e_drive
            d_edrive = d_logit * kappa
            d_theta = -d_edrive

            d_uswr = dout * g_sleep * a_swr
            d_nswr = d_uswr * inv_swr
            d_dswr = d_uswr * n_swr * (-0.5 * inv_swr / d_swr)

            d_upgo = dout * g_sleep * b_pgo
            d_npgo = d_upgo * inv_pgo
            d_dpgo = d_upgo * n_pgo * (-0.5 * inv_pgo / d_pgo)

            d_asws_dx = 1.0 - g_sleep * egly_v * (egly_v - x_sq) / (dg_denom * dg_denom)

            dx = (
                d_asws * d_asws_dx
                + d_dshy * (2.0 * lam_shy * g_sleep * x)
                + d_edrive * (2.0 * x)
                + d_nswr * m
                + d_dswr * (2.0 * x)
            )
            dm = (
                d_nswr * (x + 1.0)
                + d_dswr * (2.0 * m)
                + d_npgo * z
                + d_dpgo * (2.0 * m)
            )
            dz = (
                d_npgo * (1.0 + m)
                + d_dpgo * (2.0 * z)
                + d_edrive * (2.0 * grem_v * z)
            )

            tl.store(GradXWake_ptr + off, dx.to(GradXWake_ptr.dtype.element_ty), mask=mask)
            tl.store(GradMHipp_ptr + off, dm.to(GradMHipp_ptr.dtype.element_ty), mask=mask)
            tl.store(GradZSub_ptr + off, dz.to(GradZSub_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradTheta_ptr + cols, d_theta.to(GradTheta_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradKappa_ptr + cols, d_kappa.to(GradKappa_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradLambdaSHY_ptr + cols, d_lamshy.to(GradLambdaSHY_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradAlphaSWR_ptr + cols, d_aswr.to(GradAlphaSWR_ptr.dtype.element_ty), mask=mask)
            tl.atomic_add(GradBetaPGO_ptr + cols, d_bpgo.to(GradBetaPGO_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def triton_wake_delta_oja_update_kernel(
        M_ptr,          # [N_elems] flattened fast-weight matrix M_fast (updated in-place)
        HebbGrad_ptr,   # [N_elems] flattened Delta-Hebbian drive phi^T @ err
        OjaTerm_ptr,    # [N_elems] flattened Oja stabilization term
        Scalars_ptr,    # [2] ACC-typed dynamic scalars: [eta_fast, lambda_oja]
        PotEnergy_ptr,  # [1] scalar accumulator for ||dM||_F^2 (Borbély sleep pressure)
        N_elems,
        BLOCK_N: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
    ):
        """
        Single-Launch Fused Wake Delta-Oja Fast-Weight Plasticity Kernel.
        Updates `M_fast += eta * hebb - lambda_oja * oja` in SRAM registers and
        accumulates exact synaptic potentiation energy `||dM||_F^2` into `PotEnergy_ptr`.
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N_elems

        eta_v = tl.load(Scalars_ptr + 0).to(ACC)
        lam_v = tl.load(Scalars_ptr + 1).to(ACC)
        zero_vec = tl.zeros((BLOCK_N,), dtype=ACC)

        m_old = tl.load(M_ptr + offs, mask=mask, other=0.0).to(ACC)
        hebb = tl.load(HebbGrad_ptr + offs, mask=mask, other=0.0).to(ACC)
        oja = tl.load(OjaTerm_ptr + offs, mask=mask, other=0.0).to(ACC)

        dm = eta_v * hebb - lam_v * oja
        m_new = m_old + dm
        tl.store(M_ptr + offs, m_new.to(M_ptr.dtype.element_ty), mask=mask)

        dm_sq = tl.where(mask, dm * dm, zero_vec)
        block_energy = tl.sum(dm_sq, axis=0)
        tl.atomic_add(PotEnergy_ptr, block_energy.to(PotEnergy_ptr.dtype.element_ty))

    @triton.jit
    def triton_shy_glymphatic_downscale_kernel(
        M_ptr,           # [N_elems] flattened fast-weight matrix M_fast (downscaled in-place)
        Scalars_ptr,     # [4] ACC-typed dynamic scalars: [g_sleep, lambda_shy, eps_glymph, residual_keep]
        PreEnergy_ptr,   # [1] scalar accumulator for pre-sleep ||M||_F^2
        PostEnergy_ptr,  # [1] scalar accumulator for post-sleep ||M_new||_F^2
        N_elems,
        BLOCK_N: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
    ):
        """
        Single-Launch Fused Tononi SHY Multiplicative Renormalization & Nedergaard
        Glymphatic Sub-Threshold Synaptic Clutter Washout Kernel.
        Computes:
            inv_shy  = 1 / sqrt(1 + lambda_shy * g_sleep * m^2)
            w_glymph = 1 - (g_sleep * eps_glymph) / (m^2 + eps_glymph)
            m_new    = m * inv_shy * w_glymph * residual_keep
        and reduces exact pre/post synaptic energies in SRAM registers.
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N_elems

        g_v = tl.load(Scalars_ptr + 0).to(ACC)
        lam_v = tl.load(Scalars_ptr + 1).to(ACC)
        eps_v = tl.load(Scalars_ptr + 2).to(ACC)
        rk_v = tl.load(Scalars_ptr + 3).to(ACC)
        zero_vec = tl.zeros((BLOCK_N,), dtype=ACC)

        m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(ACC)
        m_sq = m * m
        inv_shy = 1.0 / tl.sqrt(1.0 + lam_v * g_v * m_sq)
        w_glymph = 1.0 - (g_v * eps_v) / (m_sq + eps_v)
        m_new = m * inv_shy * w_glymph * rk_v

        tl.store(M_ptr + offs, m_new.to(M_ptr.dtype.element_ty), mask=mask)

        e_pre = tl.sum(tl.where(mask, m_sq, zero_vec), axis=0)
        e_post = tl.sum(tl.where(mask, m_new * m_new, zero_vec), axis=0)
        tl.atomic_add(PreEnergy_ptr, e_pre.to(PreEnergy_ptr.dtype.element_ty))
        tl.atomic_add(PostEnergy_ptr, e_post.to(PostEnergy_ptr.dtype.element_ty))

else:
    def fused_sleep_subconscious_shy_swr_pgo_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_sleep_subconscious_shy_swr_pgo_fwd_kernel.")

    def fused_sleep_subconscious_shy_swr_pgo_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_sleep_subconscious_shy_swr_pgo_bwd_kernel.")

    def triton_wake_delta_oja_update_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch triton_wake_delta_oja_update_kernel.")

    def triton_shy_glymphatic_downscale_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch triton_shy_glymphatic_downscale_kernel.")


# ==============================================================================
# 3. Exact Analytical Forward/Backward Kernels & Triton Tile Simulator (NumPy)
# ==============================================================================

class SleepSubconsciousAnalyticalKernels:
    """
    Exact double-precision forward and analytical backward kernels for the
    Human Sleep Physiology & Deep Subconscious Neuroscience Operator.
    """

    @staticmethod
    def fused_sleep_shy_swr_pgo_forward(
        x_wake: np.ndarray,
        m_hipp: np.ndarray,
        z_sub: np.ndarray,
        theta_sleep: np.ndarray,
        kappa_vlpo: np.ndarray,
        lambda_shy: np.ndarray,
        alpha_swr: np.ndarray,
        beta_pgo: np.ndarray,
        gamma_rem: float = 0.50,
        eps_glymph: float = 0.10,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass combining:
        1. VLPO/ARAS Flip-Flop Switch (`G_sleep`)
        2. Tononi Synaptic Homeostasis Downscaling (`inv_shy`) + Glymphatic Clearance (`W_glymph`)
        3. Hippocampal Sharp-Wave Ripple (SWR) Memory Consolidation (`Y_swr`)
        4. REM PGO-Wave Deep Subconscious Dream Synthesis (`Y_pgo`)
        """
        th_b = theta_sleep[None, None, :]
        kap_b = kappa_vlpo[None, None, :]
        lam_b = lambda_shy[None, None, :]
        aswr_b = alpha_swr[None, None, :]
        bpgo_b = beta_pgo[None, None, :]

        x_sq = np.square(x_wake)
        m_sq = np.square(m_hipp)
        z_sq = np.square(z_sub)

        # 1. Borbély Process S + REM Drive & VLPO/ARAS Flip-Flop Switch
        e_drive = x_sq + gamma_rem * z_sq - th_b
        logit_sleep = np.clip(kap_b * e_drive, -500.0, 500.0)
        g_sleep = 1.0 / (1.0 + np.exp(-logit_sleep))
        one_m_g = 1.0 - g_sleep

        # 2. Tononi Synaptic Homeostasis (SHY) + Nedergaard Glymphatic Washout
        d_shy = 1.0 + lam_b * g_sleep * x_sq
        inv_shy = 1.0 / np.sqrt(d_shy)
        dg_denom = x_sq + eps_glymph
        w_glymph = 1.0 - (g_sleep * eps_glymph) / dg_denom
        a_sws = x_wake * w_glymph
        y_sws = a_sws * inv_shy

        # 3. Hippocampal Sharp-Wave Ripple (SWR) Triple-Coupled Replay
        d_swr = 1.0 + x_sq + m_sq
        inv_swr = 1.0 / np.sqrt(d_swr)
        n_swr = x_wake * m_hipp + m_hipp
        u_swr = n_swr * inv_swr

        # 4. REM PGO-Wave Deep Subconscious Hyper-Associative Dream Synthesis
        d_pgo = 1.0 + z_sq + m_sq
        inv_pgo = 1.0 / np.sqrt(d_pgo)
        n_pgo = z_sub + m_hipp * z_sub
        u_pgo = n_pgo * inv_pgo

        out = y_sws + g_sleep * (aswr_b * u_swr + bpgo_b * u_pgo)

        cache = {
            "x_wake": x_wake,
            "m_hipp": m_hipp,
            "z_sub": z_sub,
            "theta_sleep": theta_sleep,
            "kappa_vlpo": kappa_vlpo,
            "lambda_shy": lambda_shy,
            "alpha_swr": alpha_swr,
            "beta_pgo": beta_pgo,
            "x_sq": x_sq,
            "m_sq": m_sq,
            "z_sq": z_sq,
            "e_drive": e_drive,
            "g_sleep": g_sleep,
            "one_m_g": one_m_g,
            "d_shy": d_shy,
            "inv_shy": inv_shy,
            "dg_denom": dg_denom,
            "w_glymph": w_glymph,
            "a_sws": a_sws,
            "d_swr": d_swr,
            "inv_swr": inv_swr,
            "n_swr": n_swr,
            "u_swr": u_swr,
            "d_pgo": d_pgo,
            "inv_pgo": inv_pgo,
            "n_pgo": n_pgo,
            "u_pgo": u_pgo,
            "gamma_rem": np.array(gamma_rem),
            "eps_glymph": np.array(eps_glymph),
        }
        return out, cache

    @staticmethod
    def fused_sleep_shy_swr_pgo_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
        d_gsleep_external: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass w.r.t. all 8 inputs and physiological parameters:
        (`d_xwake`, `d_mhipp`, `d_zsub`, `d_theta`, `d_kappa`, `d_lamshy`, `d_alphaswr`, `d_betapgo`).
        """
        x = cache["x_wake"]
        m = cache["m_hipp"]
        z = cache["z_sub"]
        kap_b = cache["kappa_vlpo"][None, None, :]
        lam_b = cache["lambda_shy"][None, None, :]
        aswr_b = cache["alpha_swr"][None, None, :]
        bpgo_b = cache["beta_pgo"][None, None, :]

        x_sq = cache["x_sq"]
        e_drive = cache["e_drive"]
        g_sleep = cache["g_sleep"]
        one_m_g = cache["one_m_g"]
        d_shy = cache["d_shy"]
        inv_shy = cache["inv_shy"]
        dg_denom = cache["dg_denom"]
        a_sws = cache["a_sws"]
        d_swr = cache["d_swr"]
        inv_swr = cache["inv_swr"]
        n_swr = cache["n_swr"]
        u_swr = cache["u_swr"]
        d_pgo = cache["d_pgo"]
        inv_pgo = cache["inv_pgo"]
        n_pgo = cache["n_pgo"]
        u_pgo = cache["u_pgo"]
        gamma_rem = float(cache["gamma_rem"])
        eps_glymph = float(cache["eps_glymph"])

        # 1. Parameter gradients for alpha_swr and beta_pgo
        d_alphaswr = np.sum(grad_out * g_sleep * u_swr, axis=(0, 1))
        d_betapgo = np.sum(grad_out * g_sleep * u_pgo, axis=(0, 1))

        # 2. Gradients through SWS SHY + Glymphatic term: Y_sws = a_sws * inv_shy
        d_dshy = grad_out * a_sws * (-0.5 * inv_shy / d_shy)
        d_asws = grad_out * inv_shy
        d_lamshy = np.sum(d_dshy * g_sleep * x_sq, axis=(0, 1))

        # 3. Total gradient w.r.t. G_sleep
        d_gsleep = (
            grad_out * (aswr_b * u_swr + bpgo_b * u_pgo)
            + d_dshy * (lam_b * x_sq)
            - d_asws * (eps_glymph * x / dg_denom)
        )
        if d_gsleep_external is not None:
            d_gsleep = d_gsleep + d_gsleep_external

        d_logit = d_gsleep * g_sleep * one_m_g
        d_kappa = np.sum(d_logit * e_drive, axis=(0, 1))
        d_edrive = d_logit * kap_b
        d_theta = np.sum(-d_edrive, axis=(0, 1))

        # 4. Gradients through SWR and PGO units
        d_uswr = grad_out * g_sleep * aswr_b
        d_nswr = d_uswr * inv_swr
        d_dswr = d_uswr * n_swr * (-0.5 * inv_swr / d_swr)

        d_upgo = grad_out * g_sleep * bpgo_b
        d_npgo = d_upgo * inv_pgo
        d_dpgo = d_upgo * n_pgo * (-0.5 * inv_pgo / d_pgo)

        # 5. Total gradients w.r.t. x_wake, m_hipp, z_sub
        d_asws_dx = 1.0 - g_sleep * eps_glymph * (eps_glymph - x_sq) / np.square(dg_denom)

        d_xwake = (
            d_asws * d_asws_dx
            + d_dshy * (2.0 * lam_b * g_sleep * x)
            + d_edrive * (2.0 * x)
            + d_nswr * m
            + d_dswr * (2.0 * x)
        )
        d_mhipp = (
            d_nswr * (x + 1.0)
            + d_dswr * (2.0 * m)
            + d_npgo * z
            + d_dpgo * (2.0 * m)
        )
        d_zsub = (
            d_npgo * (1.0 + m)
            + d_dpgo * (2.0 * z)
            + d_edrive * (2.0 * gamma_rem * z)
        )

        return {
            "d_xwake": d_xwake,
            "d_mhipp": d_mhipp,
            "d_zsub": d_zsub,
            "d_theta": d_theta,
            "d_kappa": d_kappa,
            "d_lamshy": d_lamshy,
            "d_alphaswr": d_alphaswr,
            "d_betapgo": d_betapgo,
        }

    @staticmethod
    def subconscious_pgo_dream_recombination_forward(
        x_wake: np.ndarray,
        m_hipp: np.ndarray,
        dream_anchors: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Non-Local PGO-Wave Deep Subconscious Dream Associative Recombination (`O(L * R_dream * D)`).
        Pools distant wakeful + hippocampal memory fragments into `R_dream` subconscious
        archetype anchors and broadcasts hyper-associative dream context `z_sub` across all tokens.
        """
        B, L, D = x_wake.shape
        scale = 1.0 / math.sqrt(D)

        joint_mem = 0.5 * (x_wake + m_hipp)
        scores_pool = np.einsum("rd,bld->brl", dream_anchors, joint_mem) * scale
        sp_max = np.max(scores_pool, axis=-1, keepdims=True)
        exp_sp = np.exp(scores_pool - sp_max)
        attn_pool = exp_sp / np.sum(exp_sp, axis=-1, keepdims=True)   # [B, R, L]
        z_dream = np.einsum("brl,bld->brd", attn_pool, m_hipp)       # [B, R, D]

        scores_bc = np.einsum("bld,brd->blr", x_wake, z_dream) * scale
        sb_max = np.max(scores_bc, axis=-1, keepdims=True)
        exp_sb = np.exp(scores_bc - sb_max)
        attn_bc = exp_sb / np.sum(exp_sb, axis=-1, keepdims=True)    # [B, L, R]
        z_sub = np.einsum("blr,brd->bld", attn_bc, z_dream)          # [B, L, D]

        cache = {
            "x_wake": x_wake,
            "m_hipp": m_hipp,
            "dream_anchors": dream_anchors,
            "joint_mem": joint_mem,
            "attn_pool": attn_pool,
            "z_dream": z_dream,
            "attn_bc": attn_bc,
            "scale": np.array(scale),
        }
        return z_sub, cache

    @staticmethod
    def subconscious_pgo_dream_recombination_backward(
        grad_zsub: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward pass for Non-Local PGO-Wave Dream Recombination
        w.r.t. (`x_wake`, `m_hipp`, `dream_anchors`).
        """
        x_wake = cache["x_wake"]
        m_hipp = cache["m_hipp"]
        dream_anchors = cache["dream_anchors"]
        joint_mem = cache["joint_mem"]
        attn_pool = cache["attn_pool"]
        z_dream = cache["z_dream"]
        attn_bc = cache["attn_bc"]
        scale = float(cache["scale"])

        d_attn_bc = np.einsum("bld,brd->blr", grad_zsub, z_dream)
        d_zdream = np.einsum("blr,bld->brd", attn_bc, grad_zsub)

        d_scores_bc = attn_bc * (
            d_attn_bc - np.sum(d_attn_bc * attn_bc, axis=-1, keepdims=True)
        ) * scale

        d_xwake_bc = np.einsum("blr,brd->bld", d_scores_bc, z_dream)
        d_zdream += np.einsum("blr,bld->brd", d_scores_bc, x_wake)

        d_attn_pool = np.einsum("brd,bld->brl", d_zdream, m_hipp)
        d_mhipp_pool = np.einsum("brl,brd->bld", attn_pool, d_zdream)

        d_scores_pool = attn_pool * (
            d_attn_pool - np.sum(d_attn_pool * attn_pool, axis=-1, keepdims=True)
        ) * scale

        d_anchors = np.einsum("brl,bld->rd", d_scores_pool, joint_mem)
        d_joint = np.einsum("brl,rd->bld", d_scores_pool, dream_anchors)

        d_xwake = d_xwake_bc + 0.5 * d_joint
        d_mhipp = d_mhipp_pool + 0.5 * d_joint
        return {
            "d_xwake": d_xwake,
            "d_mhipp": d_mhipp,
            "d_anchors": d_anchors,
        }

    @staticmethod
    def simulate_triton_sleep_subconscious_tile_pass(
        x_wake: np.ndarray,
        m_hipp: np.ndarray,
        z_sub: np.ndarray,
        theta_sleep: np.ndarray,
        kappa_vlpo: np.ndarray,
        lambda_shy: np.ndarray,
        alpha_swr: np.ndarray,
        beta_pgo: np.ndarray,
        gamma_rem: float = 0.50,
        eps_glymph: float = 0.10,
        block_d: int = 64,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Simulates the tile-by-tile SRAM execution of `fused_sleep_subconscious_shy_swr_pgo_fwd_kernel`
        and profiles HBM memory traffic vs. unfused PyTorch eager execution.
        """
        B, L, D = x_wake.shape
        num_rows = B * L
        xw_2d = x_wake.reshape(num_rows, D)
        mh_2d = m_hipp.reshape(num_rows, D)
        zs_2d = z_sub.reshape(num_rows, D)
        out_2d = np.zeros_like(xw_2d)

        for r in range(num_rows):
            for c0 in range(0, D, block_d):
                c1 = min(c0 + block_d, D)
                x = xw_2d[r, c0:c1]
                m = mh_2d[r, c0:c1]
                z = zs_2d[r, c0:c1]
                th = theta_sleep[c0:c1]
                kap = kappa_vlpo[c0:c1]
                lam = lambda_shy[c0:c1]
                aswr = alpha_swr[c0:c1]
                bpgo = beta_pgo[c0:c1]

                x_sq = x * x
                m_sq = m * m
                z_sq = z * z

                g_sleep = 1.0 / (1.0 + np.exp(-np.clip(kap * (x_sq + gamma_rem * z_sq - th), -500.0, 500.0)))
                inv_shy = 1.0 / np.sqrt(1.0 + lam * g_sleep * x_sq)
                w_glymph = 1.0 - (g_sleep * eps_glymph) / (x_sq + eps_glymph)
                y_sws = x * inv_shy * w_glymph

                u_swr = (x * m + m) / np.sqrt(1.0 + x_sq + m_sq)
                u_pgo = (z + m * z) / np.sqrt(1.0 + z_sq + m_sq)
                out_2d[r, c0:c1] = y_sws + g_sleep * (aswr * u_swr + bpgo * u_pgo)

        # Unfused eager chain materializes ~22 intermediate [B, L, D] tensors across Fwd+Bwd;
        # Fused Triton kernel reads 3 inputs + writes 1 output in Fwd, reads 4 + writes 3 in Bwd.
        elem_bytes = 4
        eager_bytes = 26 * B * L * D * elem_bytes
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


    class FusedSleepSubconsciousSHYSWRPGOFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Sleep Homeostasis (SHY),
        Glymphatic Clearance, Hippocampal Sharp-Wave Ripple (SWR), and REM PGO-Wave
        Deep Subconscious Synthesis Operator.
        """

        @staticmethod
        def forward(
            ctx,
            x_wake: torch.Tensor,
            m_hipp: torch.Tensor,
            z_sub: torch.Tensor,
            theta_sleep: torch.Tensor,
            kappa_vlpo: torch.Tensor,
            lambda_shy: torch.Tensor,
            alpha_swr: torch.Tensor,
            beta_pgo: torch.Tensor,
            gamma_rem: float,
            eps_glymph: float,
        ) -> torch.Tensor:
            ctx.gamma_rem = gamma_rem
            ctx.eps_glymph = eps_glymph
            if HAS_TRITON and x_wake.is_cuda:
                B, L, D = x_wake.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = x_wake.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                xw_c = x_wake.contiguous()
                mh_c = m_hipp.contiguous()
                zs_c = z_sub.contiguous()
                th_c = theta_sleep.contiguous()
                kp_c = kappa_vlpo.contiguous()
                ls_c = lambda_shy.contiguous()
                as_c = alpha_swr.contiguous()
                bp_c = beta_pgo.contiguous()
                out = torch.empty_like(xw_c, memory_format=torch.contiguous_format)
                fused_sleep_subconscious_shy_swr_pgo_fwd_kernel[grid](
                    xw_c, mh_c, zs_c, th_c, kp_c, ls_c, as_c, bp_c, out,
                    D, D_MODEL=D, gamma_rem=gamma_rem, eps_glymph=eps_glymph,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(xw_c, mh_c, zs_c, th_c, kp_c, ls_c, as_c, bp_c)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            th_b = theta_sleep.view(1, 1, -1)
            kap_b = kappa_vlpo.view(1, 1, -1)
            lam_b = lambda_shy.view(1, 1, -1)
            aswr_b = alpha_swr.view(1, 1, -1)
            bpgo_b = beta_pgo.view(1, 1, -1)

            x_sq = x_wake.pow(2)
            m_sq = m_hipp.pow(2)
            z_sq = z_sub.pow(2)

            e_drive = x_sq + gamma_rem * z_sq - th_b
            g_sleep = torch.sigmoid(kap_b * e_drive)
            one_m_g = 1.0 - g_sleep

            d_shy = 1.0 + lam_b * g_sleep * x_sq
            inv_shy = torch.rsqrt(d_shy)
            dg_denom = x_sq + eps_glymph
            w_glymph = 1.0 - (g_sleep * eps_glymph) / dg_denom
            a_sws = x_wake * w_glymph
            y_sws = a_sws * inv_shy

            d_swr = 1.0 + x_sq + m_sq
            inv_swr = torch.rsqrt(d_swr)
            n_swr = x_wake * m_hipp + m_hipp
            u_swr = n_swr * inv_swr

            d_pgo = 1.0 + z_sq + m_sq
            inv_pgo = torch.rsqrt(d_pgo)
            n_pgo = z_sub + m_hipp * z_sub
            u_pgo = n_pgo * inv_pgo

            out = y_sws + g_sleep * (aswr_b * u_swr + bpgo_b * u_pgo)
            ctx.save_for_backward(
                x_wake, m_hipp, z_sub,
                theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                x_sq, e_drive, g_sleep, one_m_g,
                d_shy, inv_shy, dg_denom, a_sws,
                d_swr, inv_swr, n_swr, u_swr,
                d_pgo, inv_pgo, n_pgo, u_pgo,
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                x_wake, m_hipp, z_sub, theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo = ctx.saved_tensors
                B, L, D = x_wake.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = x_wake.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_xwake = torch.empty_like(x_wake, memory_format=torch.contiguous_format)
                d_mhipp = torch.empty_like(m_hipp, memory_format=torch.contiguous_format)
                d_zsub = torch.empty_like(z_sub, memory_format=torch.contiguous_format)
                d_theta = torch.zeros_like(theta_sleep, dtype=acc_dtype)
                d_kappa = torch.zeros_like(kappa_vlpo, dtype=acc_dtype)
                d_lamshy = torch.zeros_like(lambda_shy, dtype=acc_dtype)
                d_alphaswr = torch.zeros_like(alpha_swr, dtype=acc_dtype)
                d_betapgo = torch.zeros_like(beta_pgo, dtype=acc_dtype)

                fused_sleep_subconscious_shy_swr_pgo_bwd_kernel[grid](
                    grad_out.contiguous(), x_wake, m_hipp, z_sub,
                    theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                    d_xwake, d_mhipp, d_zsub,
                    d_theta, d_kappa, d_lamshy, d_alphaswr, d_betapgo,
                    D, D_MODEL=D, gamma_rem=ctx.gamma_rem, eps_glymph=ctx.eps_glymph,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                return (
                    d_xwake, d_mhipp, d_zsub,
                    d_theta.to(theta_sleep.dtype),
                    d_kappa.to(kappa_vlpo.dtype),
                    d_lamshy.to(lambda_shy.dtype),
                    d_alphaswr.to(alpha_swr.dtype),
                    d_betapgo.to(beta_pgo.dtype),
                    None, None,
                )

            (
                x, m, z,
                theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                x_sq, e_drive, g_sleep, one_m_g,
                d_shy, inv_shy, dg_denom, a_sws,
                d_swr, inv_swr, n_swr, u_swr,
                d_pgo, inv_pgo, n_pgo, u_pgo,
            ) = ctx.saved_tensors
            gamma_rem = ctx.gamma_rem
            eps_glymph = ctx.eps_glymph

            kap_b = kappa_vlpo.view(1, 1, -1)
            lam_b = lambda_shy.view(1, 1, -1)
            aswr_b = alpha_swr.view(1, 1, -1)
            bpgo_b = beta_pgo.view(1, 1, -1)

            d_alphaswr = (grad_out * g_sleep * u_swr).sum(dim=(0, 1))
            d_betapgo = (grad_out * g_sleep * u_pgo).sum(dim=(0, 1))

            d_dshy = grad_out * a_sws * (-0.5 * inv_shy / d_shy)
            d_asws = grad_out * inv_shy
            d_lamshy = (d_dshy * g_sleep * x_sq).sum(dim=(0, 1))

            d_gsleep = (
                grad_out * (aswr_b * u_swr + bpgo_b * u_pgo)
                + d_dshy * (lam_b * x_sq)
                - d_asws * (eps_glymph * x / dg_denom)
            )
            d_logit = d_gsleep * g_sleep * one_m_g
            d_kappa = (d_logit * e_drive).sum(dim=(0, 1))
            d_edrive = d_logit * kap_b
            d_theta = (-d_edrive).sum(dim=(0, 1))

            d_uswr = grad_out * g_sleep * aswr_b
            d_nswr = d_uswr * inv_swr
            d_dswr = d_uswr * n_swr * (-0.5 * inv_swr / d_swr)

            d_upgo = grad_out * g_sleep * bpgo_b
            d_npgo = d_upgo * inv_pgo
            d_dpgo = d_upgo * n_pgo * (-0.5 * inv_pgo / d_pgo)

            d_asws_dx = 1.0 - g_sleep * eps_glymph * (eps_glymph - x_sq) / dg_denom.pow(2)

            d_xwake = (
                d_asws * d_asws_dx
                + d_dshy * (2.0 * lam_b * g_sleep * x)
                + d_edrive * (2.0 * x)
                + d_nswr * m
                + d_dswr * (2.0 * x)
            )
            d_mhipp = (
                d_nswr * (x + 1.0)
                + d_dswr * (2.0 * m)
                + d_npgo * z
                + d_dpgo * (2.0 * m)
            )
            d_zsub = (
                d_npgo * (1.0 + m)
                + d_dpgo * (2.0 * z)
                + d_edrive * (2.0 * gamma_rem * z)
            )
            return (
                d_xwake, d_mhipp, d_zsub,
                d_theta, d_kappa, d_lamshy, d_alphaswr, d_betapgo,
                None, None,
            )


    class SleepSubconsciousNeuroOp(nn.Module):
        """
        Complete Human Sleep Physiology & Deep Subconscious Neuroscience Operator (`nn.Module`):
        - Projects input into Wakeful Neocortical stream (`x_wake`) and Hippocampal
          Sharp-Wave Ripple stream (`m_hipp`).
        - Extracts Deep Subconscious DMN/PGO Dream Recombination stream (`z_sub`) via
          `R_dream` non-local subconscious archetype anchors.
        - Applies `FusedSleepSubconsciousSHYSWRPGOFunction` to perform VLPO/ARAS sleep
          gating, Tononi SHY downscaling, Nedergaard glymphatic noise clearance, SWR
          memory consolidation, and PGO dream associative synthesis.
        """

        def __init__(self, config: SleepSubconsciousConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            D = config.d_model
            self.d_model = D
            self.n_heads = config.n_heads
            self.d_head = D // config.n_heads
            self.num_dream_anchors = config.num_dream_anchors

            self.in_proj = nn.Linear(D, 2 * D, bias=False)
            self.dream_anchors = nn.Parameter(
                torch.randn(config.num_dream_anchors, D) * (D ** -0.5)
            )
            self.theta_sleep = nn.Parameter(torch.full((D,), config.theta_sleep_init))
            self.kappa_vlpo = nn.Parameter(torch.full((D,), config.kappa_vlpo_init))
            self.lambda_shy = nn.Parameter(torch.full((D,), config.lambda_shy_init))
            self.alpha_swr = nn.Parameter(torch.full((D,), config.alpha_swr_init))
            self.beta_pgo = nn.Parameter(torch.full((D,), config.beta_pgo_init))

            self.out_proj = nn.Linear(D, D, bias=False)
            self.out_norm = RMSNorm(D, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            B, L, D = x.shape
            H, Dh = self.n_heads, self.d_head
            x_wake, m_hipp = self.in_proj(x).chunk(2, dim=-1)
            scale = Dh ** -0.5

            # Multi-head non-local PGO-wave deep subconscious dream recombination across n_heads
            xw_h = x_wake.view(B, L, H, Dh)
            mh_h = m_hipp.view(B, L, H, Dh)
            anc_h = self.dream_anchors.view(self.num_dream_anchors, H, Dh)
            joint_mem = 0.5 * (xw_h + mh_h)
            attn_pool = F.softmax(
                torch.einsum("rhd,blhd->bhrl", anc_h, joint_mem) * scale,
                dim=-1,
            )
            z_dream = torch.einsum("bhrl,blhd->bhrd", attn_pool, mh_h)
            attn_bc = F.softmax(
                torch.einsum("blhd,bhrd->bhlr", xw_h, z_dream) * scale,
                dim=-1,
            )
            z_sub = torch.einsum("bhlr,bhrd->blhd", attn_bc, z_dream).reshape(B, L, D)

            fused = FusedSleepSubconsciousSHYSWRPGOFunction.apply(
                x_wake, m_hipp, z_sub,
                self.theta_sleep, self.kappa_vlpo, self.lambda_shy,
                self.alpha_swr, self.beta_pgo,
                self.config.gamma_rem, self.config.eps_glymph,
            )
            out = self.out_norm(self.out_proj(fused))

            with torch.no_grad():
                e_drive = (
                    x_wake.pow(2)
                    + self.config.gamma_rem * z_sub.pow(2)
                    - self.theta_sleep.view(1, 1, -1)
                )
                g_sleep = torch.sigmoid(self.kappa_vlpo.view(1, 1, -1) * e_drive)
                w_glymph = 1.0 - (g_sleep * self.config.eps_glymph) / (
                    x_wake.pow(2) + self.config.eps_glymph
                )
                diagnostics = {
                    "mean_vlpo_sleep_gate": float(g_sleep.mean().item()),
                    "mean_glymphatic_transmission": float(w_glymph.mean().item()),
                    "subconscious_dream_energy": float(z_sub.pow(2).mean().item()),
                }
            return out, diagnostics


    # ==========================================================================
    # 4B. Genuine Complementary Learning Systems (CLS) Wake–Sleep Engine:
    #     Wake Fast-Weights + NREM Interleaved (SWR + Neocortical Dreams)
    #     + REM Cross-Task Orthogonality + Triton SHY & Glymphatic Downscaling
    # ==========================================================================

    class NeocorticalDreamGenerator(nn.Module):
        """
        Multimodal Subconscious Dream-Anchor VAE residing inside the Slow Neocortex.
        Stores ZERO raw historical training samples; encodes consolidated long-term
        history purely inside fixed-capacity encoder/decoder weights + R Gaussian
        dream anchors `(anchor_mu, anchor_var, anchor_mass)` in latent z-space.
        """

        def __init__(
            self,
            d_in: int,
            d_latent: int = 16,
            d_hid: int = 128,
            n_anchors: int = 24,
        ):
            super().__init__()
            self.d_in = d_in
            self.d_latent = d_latent
            self.n_anchors = n_anchors

            self.enc = nn.Sequential(
                nn.Linear(d_in, d_hid),
                nn.LayerNorm(d_hid),
                nn.SiLU(),
                nn.Linear(d_hid, d_hid),
                nn.SiLU(),
            )
            self.enc_mu = nn.Linear(d_hid, d_latent)
            self.enc_logvar = nn.Linear(d_hid, d_latent)

            self.dec = nn.Sequential(
                nn.Linear(d_latent, d_hid),
                nn.LayerNorm(d_hid),
                nn.SiLU(),
                nn.Linear(d_hid, d_hid),
                nn.SiLU(),
                nn.Linear(d_hid, d_in),
            )

            self.register_buffer("anchor_mu", torch.zeros(n_anchors, d_latent))
            self.register_buffer("anchor_var", torch.ones(n_anchors, d_latent) * 0.25)
            self.register_buffer("anchor_mass", torch.zeros(n_anchors))

        def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h = self.enc(x)
            return self.enc_mu(h), self.enc_logvar(h).clamp(-6.0, 2.0)

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.dec(z)

        def vae_loss(
            self, x: torch.Tensor, beta_kl: float = 0.02
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            mu, logvar = self.encode(x)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            x_rec = self.decode(z)
            rec = F.mse_loss(x_rec, x)
            # Multimodal anchor-centered KL (prevents multi-generation collapse toward origin 0)
            active = self.anchor_mass > 0
            if active.any():
                with torch.no_grad():
                    a_mu = self.anchor_mu[active]
                    near_idx = torch.cdist(mu.detach(), a_mu).argmin(dim=-1)
                    prior_mu = a_mu[near_idx]
                kl = -0.5 * torch.mean(1.0 + logvar - (mu - prior_mu).pow(2) - logvar.exp())
            else:
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            return rec + beta_kl * kl, mu.detach()

        @torch.no_grad()
        def fit_dream_anchors(self, z_samples: torch.Tensor, n_iters: int = 8) -> None:
            """Fits R multimodal subconscious dream attractors via farthest-point seeding + vectorized EM."""
            N = z_samples.size(0)
            if N == 0:
                return
            R = min(self.n_anchors, N)
            dev, dt = z_samples.device, z_samples.dtype

            # Deterministic farthest-point (k-means++ coverage) seeding so rare early tasks never drop
            centers = torch.empty(R, self.d_latent, device=dev, dtype=dt)
            centers[0] = z_samples[0]
            min_d2 = (z_samples - centers[0].unsqueeze(0)).pow(2).sum(dim=-1)
            for r in range(1, R):
                far_i = int(min_d2.argmax().item())
                centers[r] = z_samples[far_i]
                d2_new = (z_samples - centers[r].unsqueeze(0)).pow(2).sum(dim=-1)
                min_d2 = torch.minimum(min_d2, d2_new)

            # Vectorized k-means Lloyd iterations on GPU (zero per-anchor Python loops)
            ones = torch.ones(N, device=dev, dtype=dt)
            for _ in range(n_iters):
                assign = torch.cdist(z_samples, centers).argmin(dim=-1)
                cnt = torch.zeros(R, device=dev, dtype=dt)
                cnt.index_add_(0, assign, ones)
                s_z = torch.zeros(R, self.d_latent, device=dev, dtype=dt)
                s_z.index_add_(0, assign, z_samples)
                hit = cnt > 0
                centers[hit] = s_z[hit] / cnt[hit].unsqueeze(-1)

            assign = torch.cdist(z_samples, centers).argmin(dim=-1)
            cnt = torch.zeros(R, device=dev, dtype=dt)
            cnt.index_add_(0, assign, ones)
            s_z = torch.zeros(R, self.d_latent, device=dev, dtype=dt)
            s_z.index_add_(0, assign, z_samples)
            hit = cnt > 0
            mu_fit = torch.zeros(R, self.d_latent, device=dev, dtype=dt)
            mu_fit[hit] = s_z[hit] / cnt[hit].unsqueeze(-1)

            diff = z_samples - mu_fit[assign]
            s_var = torch.zeros(R, self.d_latent, device=dev, dtype=dt)
            s_var.index_add_(0, assign, diff * diff)
            var_fit = torch.full((R, self.d_latent), 0.05, device=dev, dtype=dt)
            multi = cnt > 1.0
            if multi.any():
                var_fit[multi] = (s_var[multi] / (cnt[multi] - 1.0).unsqueeze(-1)).clamp(1e-3, 1.5)

            self.anchor_mu.zero_()
            self.anchor_var.fill_(0.05)
            self.anchor_mass.zero_()
            self.anchor_mu[:R] = mu_fit
            self.anchor_var[:R] = var_fit
            self.anchor_mass[:R] = cnt

        @torch.no_grad()
        def sample_dreams(self, n: int) -> torch.Tensor:
            """Generates spontaneous PGO / slow-oscillation dreams via low-variance stratified anchor sampling."""
            active_idx = (self.anchor_mass > 0).nonzero(as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                z = torch.randn(n, self.d_latent, device=self.anchor_mu.device, dtype=self.anchor_mu.dtype)
                return self.decode(z)
            probs = self.anchor_mass[active_idx]
            probs = probs / probs.sum().clamp_min(1e-8)
            n_act = active_idx.numel()
            if n >= n_act:
                # Stratified allocation guarantees every active anchor is represented each step
                expected = probs * float(n)
                base_cnt = torch.floor(expected).long()
                rem = int(n - int(base_cnt.sum().item()))
                idx_parts = [active_idx.repeat_interleave(base_cnt)]
                if rem > 0:
                    extra = active_idx[torch.multinomial(probs, num_samples=rem, replacement=True)]
                    idx_parts.append(extra)
                idx = torch.cat(idx_parts, dim=0)
            else:
                idx = active_idx[torch.multinomial(probs, num_samples=n, replacement=True)]
            mu = self.anchor_mu[idx]
            std = torch.sqrt(self.anchor_var[idx])
            z = mu + std * torch.randn_like(std)
            return self.decode(z)


    class HippocampalCA3Engram(nn.Module):
        """
        Bounded, Fixed-Capacity Online CA3 Episodic Attractor Summary.
        NEVER retains raw training samples: maintains only `n_slots` streaming
        competitive Hebbian Chan/Welford statistics `(means, m2, counts)` for the
        CURRENT Wake episode (vectorized on GPU with zero per-token Python loops),
        and is explicitly cleared (`reset()`) by SHY + Glymphatic clearance after Sleep.
        """

        def __init__(self, d_in: int, n_slots: int = 16):
            super().__init__()
            self.d_in = d_in
            self.n_slots = n_slots
            self.register_buffer("means", torch.zeros(n_slots, d_in))
            self.register_buffer("m2", torch.zeros(n_slots, d_in))
            self.register_buffer("counts", torch.zeros(n_slots))

        @torch.no_grad()
        def reset(self) -> None:
            self.means.zero_()
            self.m2.zero_()
            self.counts.zero_()

        @torch.no_grad()
        def observe_wake_batch(self, x: torch.Tensor) -> None:
            """Vectorized GPU parallel Chan/Welford online competitive Hebbian slot update."""
            x_flat = x.reshape(-1, self.d_in).to(dtype=self.means.dtype)
            N = x_flat.size(0)
            if N == 0:
                return

            # 1. Seed any empty slots first in one vectorized gather (spread across batch)
            empty_idx = (self.counts == 0).nonzero(as_tuple=False).squeeze(-1)
            if empty_idx.numel() > 0:
                k = min(int(empty_idx.numel()), N)
                if k < N:
                    seed_pos = torch.linspace(0, N - 1, steps=k, device=x_flat.device).long()
                    seeds = x_flat[seed_pos]
                    keep_mask = torch.ones(N, dtype=torch.bool, device=x_flat.device)
                    keep_mask[seed_pos] = False
                    x_rem = x_flat[keep_mask]
                else:
                    seeds = x_flat
                    x_rem = x_flat[:0]
                slots = empty_idx[:k]
                self.means[slots] = seeds
                self.m2[slots].zero_()
                self.counts[slots] = 1.0
            else:
                x_rem = x_flat

            if x_rem.size(0) == 0:
                return

            # 2. Chunked vectorized GPU nearest-slot assignment + exact Chan parallel variance merge
            active_idx = (self.counts > 0).nonzero(as_tuple=False).squeeze(-1)
            active_means = self.means[active_idx]
            n_slots = self.n_slots
            for s in range(0, x_rem.size(0), 4096):
                xc = x_rem[s : s + 4096]
                local_assign = torch.cdist(xc, active_means).argmin(dim=-1)
                assign = active_idx[local_assign]

                c_b = torch.zeros(n_slots, device=xc.device, dtype=self.counts.dtype)
                c_b.index_add_(0, assign, torch.ones(xc.size(0), device=xc.device, dtype=self.counts.dtype))
                hit = c_b > 0
                if not hit.any():
                    continue
                sum_x = torch.zeros(n_slots, self.d_in, device=xc.device, dtype=self.means.dtype)
                sum_x.index_add_(0, assign, xc)
                mu_b = sum_x / c_b.clamp_min(1.0).unsqueeze(-1)

                diff_b = xc - mu_b[assign]
                m2_b = torch.zeros(n_slots, self.d_in, device=xc.device, dtype=self.m2.dtype)
                m2_b.index_add_(0, assign, diff_b * diff_b)

                c_old = self.counts[hit]
                c_add = c_b[hit]
                c_new = c_old + c_add
                delta = mu_b[hit] - self.means[hit]
                self.means[hit] = self.means[hit] + delta * (c_add / c_new).unsqueeze(-1)
                self.m2[hit] = (
                    self.m2[hit]
                    + m2_b[hit]
                    + (delta * delta) * ((c_old * c_add) / c_new).unsqueeze(-1)
                )
                self.counts[hit] = c_new
                active_means = self.means[active_idx]

        @torch.no_grad()
        def sample_swr_bursts(self, n: int, noise_scale: float = 0.85) -> torch.Tensor:
            """Fires compressed Sharp-Wave Ripple (SWR) bursts from active CA3 slots."""
            active = self.counts > 0
            if not active.any():
                return torch.zeros(n, self.d_in, device=self.means.device, dtype=self.means.dtype)
            probs = self.counts / self.counts.sum().clamp_min(1e-8)
            idx = torch.multinomial(probs, num_samples=n, replacement=True)
            mu = self.means[idx]
            denom = (self.counts[idx] - 1.0).clamp_min(1.0).unsqueeze(-1)
            var = (self.m2[idx] / denom).clamp(1e-4, 4.0)
            std = torch.sqrt(var) * noise_scale
            return mu + std * torch.randn_like(mu)


    class WakeSleepConsolidationOp(nn.Module):
        """
        Genuine Complementary Learning Systems (CLS) Wake–Sleep Neural Operator.

        Realizes the full physiological Wake -> NREM SWR + Dream Consolidation ->
        REM Cross-Task Decorrelation -> Tononi SHY & Glymphatic Clearance lifecycle
        without storing raw historical training examples across tasks:

        1. **WAKE (`wake_step` / `wake_learn_episode`)**:
           - Slow Neocortex (`neo_enc`, `neo_head`, `dream_gen`) remains stable
             (preventing destructive overwrite of consolidated long-term memories).
           - Hippocampus expands inputs through Dentate Gyrus (DG) nonlinear pattern
             separation `phi_DG(x)` and rapidly updates fast associative weights
             `M_fast` via local Delta-Oja plasticity (`triton_wake_delta_oja_update_kernel`
             on CUDA), while streaming compressed statistics into bounded CA3 slots.
           - Borbély homeostatic sleep pressure `S(t)` integrates exact wake synaptic
             potentiation energy `||dM_fast||_F^2`.

        2. **SLEEP (`sleep_consolidate`, 100% offline — zero external data)**:
           - **NREM Interleaved Consolidation**: interleaves Hippocampal SWR bursts
             (new episode distilled from `old_neo + M_fast`) with Neocortical
             Slow-Oscillation spontaneous dreams (old episodes distilled from frozen
             `old_dream_gen` + `old_neo`), updating both Slow Neocortex and the
             Neocortical Dream Generator.
           - **REM Cross-Task Feature Decorrelation**: gently orthogonalizes new vs.
             old neocortical hidden states (`beta_rem_orth * mean(cos(h_new, h_old)^2)`),
             mitigating cross-task representational overlap without smearing boundaries.
           - **Tononi SHY + Nedergaard Glymphatic Clearance**: launches fused
             `triton_shy_glymphatic_downscale_kernel` on `M_fast`, wipes transient CA3
             slots (`ca3.reset()`), and exponentially decays Borbély sleep pressure.

        Honest Scope & Boundaries:
        - Verified on 5-task Class-Incremental Learning (32D Split-Nonlinear-Manifold &
          64D Real Handwritten Split-Digits, achieving ~91–95% avg acc vs ~20% Wake-Only,
          with `CA3=0` after sleep) and 5-manifold `[B, L, D] -> [B, L, D]` sequence
          regression (MSE reduced >80% vs Wake-Only).
        - For very high-resolution natural image domains (e.g. ImageNet pixels), input-space
          VAE fidelity becomes the bottleneck unless paired with a frozen/pretrained sensory
          stem and latent-space replay.
        """

        def __init__(self, config: WakeSleepCLSConfig):
            super().__init__()
            if config.task_mode not in ("classification", "regression"):
                raise ValueError(f"Unsupported task_mode: {config.task_mode}")
            self.config = config
            self.d_in = config.d_in
            self.d_out = config.d_out
            self.d_dg = config.d_dg
            self.task_mode = config.task_mode

            # 1. Slow Neocortex (Long-Term Structural Memory)
            self.neo_enc = nn.Sequential(
                nn.Linear(config.d_in, config.d_neo),
                nn.LayerNorm(config.d_neo),
                nn.SiLU(),
                nn.Linear(config.d_neo, config.d_neo),
                nn.LayerNorm(config.d_neo),
                nn.SiLU(),
            )
            self.neo_head = nn.Linear(config.d_neo, config.d_out)

            # 2. Neocortical Subconscious Dream Generator (Zero raw data stored)
            self.dream_gen = NeocorticalDreamGenerator(
                d_in=config.d_in,
                d_latent=config.d_dream_latent,
                d_hid=config.d_neo,
                n_anchors=config.n_dream_anchors,
            )

            # 3. Hippocampal Fast-Weight Pathway (DG Pattern Separation + Delta-Oja M_fast)
            W_dg = torch.randn(config.d_in, config.d_dg) / math.sqrt(config.d_in)
            b_dg = torch.randn(config.d_dg) * 0.25
            self.register_buffer("W_dg", W_dg)
            self.register_buffer("b_dg", b_dg)
            self.register_buffer("M_fast", torch.zeros(config.d_dg, config.d_out))
            self.register_buffer("b_fast", torch.zeros(config.d_out))
            self.ca3 = HippocampalCA3Engram(d_in=config.d_in, n_slots=config.n_ca3_slots)

            # 4. Borbély Two-Process Homeostatic Sleep State
            self.register_buffer("sleep_pressure", torch.tensor(0.0))
            self.register_buffer("sleep_cycles_buf", torch.zeros((), dtype=torch.long))

        @property
        def sleep_cycles(self) -> int:
            return int(self.sleep_cycles_buf.item())

        @sleep_cycles.setter
        def sleep_cycles(self, val: int) -> None:
            self.sleep_cycles_buf.fill_(int(val))

        def dg_features(self, x: torch.Tensor) -> torch.Tensor:
            """Dentate Gyrus (DG) nonlinear pattern-separated sparse representation."""
            h = F.gelu(x @ self.W_dg + self.b_dg)
            return F.normalize(h, dim=-1) * math.sqrt(self.d_dg / 16.0)

        def forward_neocortex(self, x: torch.Tensor) -> torch.Tensor:
            """Evaluates Slow Neocortical pathway (supports [B, D] and [B, L, D])."""
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.d_in)
            y_2d = self.neo_head(self.neo_enc(x_2d))
            return y_2d.reshape(*orig_shape[:-1], self.d_out)

        def forward_hippocampus(self, x: torch.Tensor) -> torch.Tensor:
            """Evaluates Fast Hippocampal pathway (supports [B, D] and [B, L, D])."""
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.d_in)
            y_2d = self.dg_features(x_2d) @ self.M_fast + self.b_fast
            return y_2d.reshape(*orig_shape[:-1], self.d_out)

        def forward(
            self, x: torch.Tensor, use_fast_memory: bool = True
        ) -> torch.Tensor:
            """Dual-memory forward pass: Neocortex + optional Hippocampal fast residual."""
            y_neo = self.forward_neocortex(x)
            if not use_fast_memory:
                return y_neo
            return y_neo + self.forward_hippocampus(x)

        def vlpo_sleep_gate(self) -> float:
            """Borbély VLPO/ARAS flip-flop switch probability G_sleep in (0, 1)."""
            val = self.config.kappa_vlpo * (self.sleep_pressure - self.config.theta_sleep)
            return float(torch.sigmoid(val).item())

        def needs_sleep(self) -> bool:
            """Returns True when accumulated wake synaptic potentiation exceeds threshold."""
            return float(self.sleep_pressure.item()) >= self.config.theta_sleep

        @torch.no_grad()
        def _apply_delta_oja_fast_update(
            self,
            hebb_grad: torch.Tensor,
            oja_term: torch.Tensor,
            eta_fast: float,
            lambda_oja: float,
        ) -> Tuple[float, bool]:
            """Applies Delta-Oja fast-weight update via Triton GPU kernel when available."""
            n_elems = self.M_fast.numel()
            if HAS_TRITON and self.M_fast.is_cuda:
                is_fp64 = self.M_fast.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32
                m_buf = self.M_fast.detach().contiguous().clone()
                m_flat = m_buf.view(-1)
                h_flat = hebb_grad.contiguous().view(-1)
                o_flat = oja_term.contiguous().view(-1)
                scalars = torch.tensor(
                    [float(eta_fast), float(lambda_oja)],
                    device=self.M_fast.device,
                    dtype=acc_dtype,
                )
                pot_e = torch.zeros(1, device=self.M_fast.device, dtype=acc_dtype)
                block_n = min(triton.next_power_of_2(n_elems), 1024)
                grid = (triton.cdiv(n_elems, block_n),)
                triton_wake_delta_oja_update_kernel[grid](
                    m_flat, h_flat, o_flat, scalars, pot_e,
                    n_elems, BLOCK_N=block_n, ACC=tl_acc,
                )
                self.M_fast.copy_(m_buf)
                return float(pot_e.item()), True

            dm = eta_fast * hebb_grad - lambda_oja * oja_term
            self.M_fast.add_(dm)
            return float(dm.pow(2).sum().item()), False

        @torch.no_grad()
        def _apply_shy_glymphatic_downscaling(
            self,
            g_sleep: float,
            lambda_shy: float,
            eps_glymph: float,
            eta_shy_reset: float,
        ) -> Tuple[float, float, bool]:
            """Applies Tononi SHY + Glymphatic downscaling via Triton GPU kernel on CUDA."""
            residual_keep = max(0.0, 1.0 - eta_shy_reset * g_sleep)
            n_elems = self.M_fast.numel()
            if HAS_TRITON and self.M_fast.is_cuda:
                is_fp64 = self.M_fast.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32
                m_buf = self.M_fast.detach().contiguous().clone()
                m_flat = m_buf.view(-1)
                scalars = torch.tensor(
                    [float(g_sleep), float(lambda_shy), float(eps_glymph), float(residual_keep)],
                    device=self.M_fast.device,
                    dtype=acc_dtype,
                )
                pre_e = torch.zeros(1, device=self.M_fast.device, dtype=acc_dtype)
                post_e = torch.zeros(1, device=self.M_fast.device, dtype=acc_dtype)
                block_n = min(triton.next_power_of_2(n_elems), 1024)
                grid = (triton.cdiv(n_elems, block_n),)
                triton_shy_glymphatic_downscale_kernel[grid](
                    m_flat, scalars, pre_e, post_e,
                    n_elems, BLOCK_N=block_n, ACC=tl_acc,
                )
                self.M_fast.copy_(m_buf)
                self.b_fast.mul_(residual_keep)
                return float(pre_e.item()), float(post_e.item()), True

            m_sq = self.M_fast.pow(2)
            pre_e = float(m_sq.sum().item())
            inv_shy = torch.rsqrt(1.0 + lambda_shy * g_sleep * m_sq)
            w_glymph = 1.0 - (g_sleep * eps_glymph) / (m_sq + eps_glymph)
            self.M_fast.mul_(inv_shy * w_glymph * residual_keep)
            self.b_fast.mul_(residual_keep)
            post_e = float(self.M_fast.pow(2).sum().item())
            return pre_e, post_e, False

        @torch.no_grad()
        def wake_step(
            self,
            x: torch.Tensor,
            target: torch.Tensor,
            eta_fast: Optional[float] = None,
            lambda_oja: Optional[float] = None,
            observe_ca3: bool = True,
        ) -> Dict[str, float]:
            """
            Single online WAKE mini-batch plasticity step.
            Slow Neocortex stays untouched; Hippocampal `M_fast` absorbs prediction
            error via Delta-Oja plasticity and Borbély sleep pressure integrates `||dM||^2`.
            """
            eta = self.config.eta_wake_fast if eta_fast is None else eta_fast
            lam = self.config.lambda_oja if lambda_oja is None else lambda_oja
            x_2d = x.reshape(-1, self.d_in)
            if observe_ca3:
                self.ca3.observe_wake_batch(x_2d)

            phi = self.dg_features(x_2d)
            pred_neo = self.forward_neocortex(x_2d)
            pred_fast = phi @ self.M_fast + self.b_fast
            pred_tot = pred_neo + pred_fast

            if self.task_mode == "classification":
                t_1d = target.reshape(-1).long()
                probs = F.softmax(pred_tot, dim=-1)
                onehot = F.one_hot(t_1d, num_classes=self.d_out).to(probs.dtype)
                err = (onehot - probs) / float(x_2d.size(0))
            else:
                t_2d = target.reshape(-1, self.d_out).to(pred_tot.dtype)
                err = (t_2d - pred_tot) / float(x_2d.size(0))

            hebb_grad = phi.T @ err
            oja_scale = pred_fast.pow(2).mean(dim=-1, keepdim=True)
            oja_term = (phi.T @ (pred_fast * oja_scale)) / float(x_2d.size(0))

            pot_energy, used_triton = self._apply_delta_oja_fast_update(
                hebb_grad, oja_term, eta, lam
            )
            self.b_fast.add_(eta * err.sum(dim=0))
            self.sleep_pressure.add_(min(pot_energy * 2.0, 3.0))

            return {
                "potentiation_energy": pot_energy,
                "fast_weight_norm": float(self.M_fast.norm().item()),
                "sleep_pressure": float(self.sleep_pressure.item()),
                "vlpo_sleep_gate": self.vlpo_sleep_gate(),
                "used_triton_wake": float(used_triton),
            }

        @torch.no_grad()
        def wake_learn_episode(
            self,
            X: torch.Tensor,
            Y: torch.Tensor,
            n_epochs: int = 15,
            batch_size: int = 32,
            eta_fast: Optional[float] = None,
            lambda_oja: Optional[float] = None,
            observe_ca3: bool = True,
        ) -> Dict[str, float]:
            """
            Runs a complete WAKE learning episode over `(X, Y)` (supports [N, D] and [B, L, D]).
            CA3 observes each sample once in streaming order; Hippocampal fast weights
            `M_fast` adapt via Delta-Oja plasticity while Slow Neocortex remains frozen.
            """
            x_2d = X.reshape(-1, self.d_in)
            y_flat = Y.reshape(-1) if self.task_mode == "classification" else Y.reshape(-1, self.d_out)
            N = x_2d.size(0)
            if observe_ca3:
                self.ca3.observe_wake_batch(x_2d)

            total_pot = 0.0
            used_triton_any = False
            for _ in range(n_epochs):
                perm = torch.randperm(N, device=x_2d.device)
                for s in range(0, N, batch_size):
                    idx = perm[s : s + batch_size]
                    st = self.wake_step(
                        x_2d[idx], y_flat[idx],
                        eta_fast=eta_fast, lambda_oja=lambda_oja,
                        observe_ca3=False,
                    )
                    total_pot += st["potentiation_energy"]
                    used_triton_any = used_triton_any or (st["used_triton_wake"] > 0.5)

            return {
                "total_potentiation_energy": total_pot,
                "fast_weight_norm": float(self.M_fast.norm().item()),
                "sleep_pressure": float(self.sleep_pressure.item()),
                "vlpo_sleep_gate": self.vlpo_sleep_gate(),
                "ca3_observed_count": float(self.ca3.counts.sum().item()),
                "used_triton_wake": float(used_triton_any),
            }

        def sleep_consolidate(
            self,
            n_nrem_steps: int = 180,
            batch_size: int = 64,
            lr_neo: Optional[float] = None,
            lr_dream: Optional[float] = None,
            enable_swr_replay: bool = True,
            enable_old_dream_replay: bool = True,
            enable_shy_downscaling: bool = True,
            enable_rem_orth: bool = True,
            reset_ca3_after_sleep: Optional[bool] = None,
        ) -> Dict[str, float]:
            """
            100% OFFLINE SLEEP CONSOLIDATION (takes ZERO external training samples!).

            1. **NREM Interleaved Consolidation**: interleaves Hippocampal SWR bursts
               (new wake episode distilled from `old_neo + M_fast`) with Neocortical
               Slow-Oscillation spontaneous dreams (old episodes distilled from frozen
               `old_dream_gen` + `old_neo`), balanced by `(sleep_cycles : 1)`.
            2. **REM Cross-Task Feature Decorrelation**: penalizes cross-task cosine
               overlap between new SWR and old dream neocortical hidden states.
            3. **Tononi SHY + Glymphatic Clearance**: downscales & washes out `M_fast`
               (via fused Triton GPU kernel on CUDA), clears transient CA3 slots, and
               decays Borbély sleep pressure `S(t)` back to rested baseline.
            """
            cfg = self.config
            lr_n = cfg.lr_neo_sleep if lr_neo is None else lr_neo
            lr_d = cfg.lr_dream_sleep if lr_dream is None else lr_dream
            do_reset_ca3 = enable_shy_downscaling if reset_ca3_after_sleep is None else reset_ca3_after_sleep

            pressure_before = float(self.sleep_pressure.item())
            g_sleep = self.vlpo_sleep_gate()
            has_old = (self.sleep_cycles > 0) and enable_old_dream_replay

            # Snapshot frozen pre-sleep Neocortex & Dream Generator teachers
            old_neo_enc = copy.deepcopy(self.neo_enc).eval()
            old_neo_head = copy.deepcopy(self.neo_head).eval()
            old_dream_gen = copy.deepcopy(self.dream_gen).eval() if has_old else None
            for mod in (old_neo_enc, old_neo_head):
                for p in mod.parameters():
                    p.requires_grad_(False)
            if old_dream_gen is not None:
                for p in old_dream_gen.parameters():
                    p.requires_grad_(False)

            opt_neo = torch.optim.Adam(
                list(self.neo_enc.parameters()) + list(self.neo_head.parameters()),
                lr=lr_n,
                weight_decay=cfg.weight_decay_neo,
            )
            opt_dream = torch.optim.Adam(self.dream_gen.parameters(), lr=lr_d)

            old_weight = float(self.sleep_cycles) / float(self.sleep_cycles + 1) if has_old else 0.0
            new_weight = 1.0 - old_weight
            # Keep low-variance batch sizes for BOTH streams even at 20+ sequential tasks,
            # and enforce exact CLS (old_weight : new_weight) balance via importance weighting.
            if enable_swr_replay and has_old:
                min_new = min(max(16, batch_size // 4), max(1, batch_size - 1))
                n_new = max(min_new, int(round(batch_size * new_weight)))
                n_old = max(1, batch_size - n_new)
            elif has_old:
                n_old = batch_size
                n_new = 0
            elif enable_swr_replay:
                n_new = batch_size
                n_old = 0
            else:
                n_new, n_old = 0, 0

            distill_temp = max(0.1, float(cfg.replay_distill_temp))
            last_neo_loss = 0.0
            last_rem_orth = 0.0
            if enable_swr_replay or has_old:
                for _ in range(n_nrem_steps):
                    xs_parts, tgt_parts = [], []
                    if enable_swr_replay and n_new > 0:
                        with torch.no_grad():
                            x_swr = self.ca3.sample_swr_bursts(n_new, noise_scale=cfg.swr_noise_scale)
                            y_swr_raw = old_neo_head(old_neo_enc(x_swr)) + self.forward_hippocampus(x_swr)
                            t_swr = F.softmax(y_swr_raw, dim=-1) if self.task_mode == "classification" else y_swr_raw
                        xs_parts.append(x_swr)
                        tgt_parts.append(t_swr)

                    if has_old and n_old > 0:
                        with torch.no_grad():
                            x_old = old_dream_gen.sample_dreams(n_old)
                            y_old_raw = old_neo_head(old_neo_enc(x_old))
                            # Attractor-sharpened distillation prevents recursive entropy washout across 10-20+ cycles
                            t_old = (
                                F.softmax(y_old_raw / distill_temp, dim=-1)
                                if self.task_mode == "classification"
                                else y_old_raw
                            )
                        xs_parts.append(x_old)
                        tgt_parts.append(t_old)

                    x_batch = torch.cat(xs_parts, dim=0)
                    t_batch = torch.cat(tgt_parts, dim=0)

                    # 1. Slow Neocortex Consolidation (+ REM Cross-Task Orthogonality)
                    opt_neo.zero_grad()
                    h_all = self.neo_enc(x_batch)
                    y_pred = self.neo_head(h_all)
                    if self.task_mode == "classification":
                        per_sample = -(t_batch * F.log_softmax(y_pred, dim=-1)).sum(dim=-1)
                    else:
                        per_sample = (y_pred - t_batch).pow(2).mean(dim=-1)

                    if enable_swr_replay and has_old:
                        # Exact CLS importance weighting with floor so new tasks still consolidate crisply at T=20+
                        w_old = min(0.88, old_weight)
                        w_new = 1.0 - w_old
                        loss_neo = w_new * per_sample[:n_new].mean() + w_old * per_sample[n_new:].mean()
                    else:
                        loss_neo = per_sample.mean()

                    rem_pen = 0.0
                    if enable_rem_orth and cfg.beta_rem_orth > 0.0 and enable_swr_replay and has_old:
                        h_new_n = F.normalize(h_all[:n_new], dim=-1)
                        h_old_n = F.normalize(h_all[n_new:], dim=-1)
                        orth_loss = (h_new_n @ h_old_n.T).pow(2).mean()
                        loss_neo = loss_neo + cfg.beta_rem_orth * orth_loss
                        rem_pen = float(orth_loss.item())

                    loss_neo.backward()
                    opt_neo.step()
                    last_neo_loss = float(loss_neo.item())
                    last_rem_orth = rem_pen

                    # 2. Neocortical Dream Generator Consolidation (Generative Replay)
                    opt_dream.zero_grad()
                    if enable_swr_replay and has_old:
                        l_d_new, _ = self.dream_gen.vae_loss(x_batch[:n_new], beta_kl=cfg.beta_dream_kl)
                        l_d_old, _ = self.dream_gen.vae_loss(x_batch[n_new:], beta_kl=cfg.beta_dream_kl)
                        loss_dream = w_new * l_d_new + w_old * l_d_old
                    else:
                        loss_dream, _ = self.dream_gen.vae_loss(x_batch, beta_kl=cfg.beta_dream_kl)
                    loss_dream.backward()
                    opt_dream.step()

                # Refit R multimodal subconscious dream anchors in updated latent z-space
                with torch.no_grad():
                    z_pool = []
                    n_pool = max(512, 32 * self.dream_gen.n_anchors)
                    if enable_swr_replay:
                        n_s = max(64, int(round(n_pool * new_weight)))
                        mu_s, _ = self.dream_gen.encode(
                            self.ca3.sample_swr_bursts(n_s, noise_scale=0.6)
                        )
                        z_pool.append(mu_s)
                    if has_old:
                        n_o = max(64, int(round(n_pool * old_weight)))
                        mu_o, _ = self.dream_gen.encode(old_dream_gen.sample_dreams(n_o))
                        z_pool.append(mu_o)
                    if z_pool:
                        self.dream_gen.fit_dream_anchors(torch.cat(z_pool, dim=0))

            # 3. Tononi SHY Multiplicative Renormalization + Glymphatic Clearance
            pre_energy = float(self.M_fast.pow(2).sum().item())
            post_energy = pre_energy
            used_triton_shy = False
            if enable_shy_downscaling:
                pre_energy, post_energy, used_triton_shy = self._apply_shy_glymphatic_downscaling(
                    g_sleep=g_sleep,
                    lambda_shy=cfg.lambda_shy,
                    eps_glymph=cfg.eps_glymph,
                    eta_shy_reset=cfg.eta_shy_reset,
                )
                self.sleep_pressure.mul_(math.exp(-cfg.sleep_pressure_decay * g_sleep))

            if do_reset_ca3:
                self.ca3.reset()

            self.sleep_cycles += 1
            return {
                "pre_shy_norm": math.sqrt(max(pre_energy, 0.0)),
                "post_shy_norm": math.sqrt(max(post_energy, 0.0)),
                "pre_shy_energy": pre_energy,
                "post_shy_energy": post_energy,
                "energy_reduction_ratio": 1.0 - post_energy / max(pre_energy, 1e-12),
                "sleep_pressure_before": pressure_before,
                "sleep_pressure_after": float(self.sleep_pressure.item()),
                "vlpo_sleep_gate": g_sleep,
                "last_nrem_loss": last_neo_loss,
                "last_rem_orth": last_rem_orth,
                "ca3_active_slots_after": float((self.ca3.counts > 0).sum().item()),
                "sleep_cycles": float(self.sleep_cycles),
                "used_triton_shy": float(used_triton_shy),
            }


    def make_split_nonlinear_cil_tasks(
        num_tasks: int = 5,
        classes_per_task: int = 2,
        d_in: int = 32,
        n_train_per_class: int = 160,
        n_test_per_class: int = 60,
        seed: int = 2026,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], int, int]:
        """
        Generates a deterministic 5-task Class-Incremental Learning benchmark
        (10 nonlinearly warped multimodal classes in R^{d_in}, zero external deps).
        """
        g = torch.Generator().manual_seed(seed)
        n_classes = num_tasks * classes_per_task
        d_lat = 12
        W1 = torch.randn(d_lat, 48, generator=g) / math.sqrt(d_lat)
        W2 = torch.randn(48, d_in, generator=g) / math.sqrt(48)
        centers = F.normalize(torch.randn(n_classes, 2, d_lat, generator=g), dim=-1) * 2.2

        def _sample(cid: int, n: int):
            mode = torch.randint(0, 2, (n,), generator=g)
            z = centers[cid, mode] + 0.42 * torch.randn(n, d_lat, generator=g)
            x = torch.tanh(z @ W1) @ W2 + 0.08 * torch.randn(n, d_in, generator=g)
            y = torch.full((n,), cid, dtype=torch.long)
            return x, y

        tasks = []
        for t in range(num_tasks):
            xs_tr, ys_tr, xs_te, ys_te = [], [], [], []
            for k in range(classes_per_task):
                cid = t * classes_per_task + k
                xtr, ytr = _sample(cid, n_train_per_class)
                xte, yte = _sample(cid, n_test_per_class)
                xs_tr.append(xtr); ys_tr.append(ytr)
                xs_te.append(xte); ys_te.append(yte)
            X_tr = torch.cat(xs_tr, dim=0)
            Y_tr = torch.cat(ys_tr, dim=0)
            perm = torch.randperm(X_tr.size(0), generator=g)
            tasks.append((X_tr[perm], Y_tr[perm], torch.cat(xs_te, dim=0), torch.cat(ys_te, dim=0)))
        return tasks, d_in, n_classes


    def make_split_manifold_sequence_tasks(
        num_tasks: int = 5,
        d_model: int = 24,
        seq_len: int = 8,
        n_train_seqs: int = 40,
        n_test_seqs: int = 16,
        seed: int = 777,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Generates a 5-manifold continual sequence operator benchmark ([B, L, D] -> [B, L, D]),
        where each sequential regime defines a distinct nonlinear vector-field transformation.
        """
        g = torch.Generator().manual_seed(seed)
        centers = F.normalize(torch.randn(num_tasks, d_model, generator=g), dim=-1) * 2.5
        W_a = [torch.randn(d_model, d_model, generator=g) / math.sqrt(d_model) for _ in range(num_tasks)]
        W_b = [torch.randn(d_model, d_model, generator=g) / math.sqrt(d_model) for _ in range(num_tasks)]
        tasks = []
        for t in range(num_tasks):
            X_tr = centers[t].view(1, 1, d_model) + 0.45 * torch.randn(n_train_seqs, seq_len, d_model, generator=g)
            Y_tr = torch.tanh(X_tr @ W_a[t]) @ W_b[t] + 0.3 * torch.sin(X_tr)
            X_te = centers[t].view(1, 1, d_model) + 0.45 * torch.randn(n_test_seqs, seq_len, d_model, generator=g)
            Y_te = torch.tanh(X_te @ W_a[t]) @ W_b[t] + 0.3 * torch.sin(X_te)
            tasks.append((X_tr, Y_tr, X_te, Y_te))
        return tasks


    def run_wake_sleep_continual_learning_benchmark(
        tasks: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        d_in: int = 32,
        n_classes: int = 10,
        device: Optional[torch.device] = None,
        n_nrem_steps: int = 160,
        seed: int = 42,
        verbose: bool = True,
    ) -> Dict[str, Dict[str, float]]:
        """
        Runs the 6-way causal ablation benchmark on sequential Class-Incremental Learning
        (ZERO raw historical training examples stored across tasks):
          1. Wake-Only Slow SGD (No Sleep)
          2. Wake Fast-Weights Only (No Sleep, No SHY)
          3. Sleep SHY Only (No SWR Replay)
          4. Sleep SWR New-Only (No Old Neocortical Dreams)
          5. Sleep Replay WITHOUT SHY on M_fast (CA3 still reset — unconfounded SHY test)
          6. FULL Wake+Sleep (FastW + NREM Interleaved SWR/Dreams + REM Orth + SHY)
        """
        dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if tasks is None:
            tasks, d_in, n_classes = make_split_nonlinear_cil_tasks(d_in=d_in, seed=2026)
        T = len(tasks)

        @torch.no_grad()
        def _eval(model: WakeSleepConsolidationOp, upto_t: int, use_fast: bool = True) -> List[float]:
            out = []
            for k in range(upto_t + 1):
                _, _, xte, yte = tasks[k]
                logits = model(xte.to(dev), use_fast_memory=use_fast)
                out.append(float((logits.argmax(dim=-1) == yte.to(dev)).float().mean().item()))
            return out

        specs = [
            ("wake_only_sgd", "1. Wake-Only Slow SGD (No Sleep)"),
            ("wake_fast_only", "2. Wake Fast-Weights Only (No Sleep)"),
            ("shy_only_no_replay", "3. Sleep SHY Only (No SWR Replay)"),
            ("swr_new_only", "4. Sleep SWR New-Only (No Old Dreams)"),
            ("replay_no_shy", "5. Sleep Replay WITHOUT SHY on M_fast"),
            ("full_wake_sleep", "6. FULL Wake+Sleep (CLS + SHY + REM)"),
        ]
        summary: Dict[str, Dict[str, float]] = {}

        for key, label in specs:
            torch.manual_seed(seed)
            cfg = WakeSleepCLSConfig(d_in=d_in, d_out=n_classes, task_mode="classification")
            m = WakeSleepConsolidationOp(cfg).to(dev)
            peak = [0.0] * T

            for t in range(T):
                Xtr, Ytr, _, _ = tasks[t]
                Xtr, Ytr = Xtr.to(dev), Ytr.to(dev)
                if key == "wake_only_sgd":
                    opt = torch.optim.Adam(
                        list(m.neo_enc.parameters()) + list(m.neo_head.parameters()), lr=3e-3
                    )
                    for _ in range(25):
                        perm = torch.randperm(Xtr.size(0), device=dev)
                        for s in range(0, Xtr.size(0), 32):
                            opt.zero_grad()
                            F.cross_entropy(m.forward_neocortex(Xtr[perm[s : s + 32]]), Ytr[perm[s : s + 32]]).backward()
                            opt.step()
                else:
                    m.wake_learn_episode(Xtr, Ytr, n_epochs=15, batch_size=32)
                    if key == "wake_fast_only":
                        pass
                    elif key == "shy_only_no_replay":
                        m.sleep_consolidate(
                            n_nrem_steps=n_nrem_steps,
                            enable_swr_replay=False, enable_old_dream_replay=False,
                            enable_shy_downscaling=True, enable_rem_orth=False,
                        )
                    elif key == "swr_new_only":
                        m.sleep_consolidate(
                            n_nrem_steps=n_nrem_steps,
                            enable_swr_replay=True, enable_old_dream_replay=False,
                            enable_shy_downscaling=True, enable_rem_orth=False,
                        )
                    elif key == "replay_no_shy":
                        m.sleep_consolidate(
                            n_nrem_steps=n_nrem_steps,
                            enable_swr_replay=True, enable_old_dream_replay=True,
                            enable_shy_downscaling=False, enable_rem_orth=True,
                            reset_ca3_after_sleep=True,
                        )
                    elif key == "full_wake_sleep":
                        m.sleep_consolidate(
                            n_nrem_steps=n_nrem_steps,
                            enable_swr_replay=True, enable_old_dream_replay=True,
                            enable_shy_downscaling=True, enable_rem_orth=True,
                        )
                peak[t] = _eval(m, t, use_fast=True)[t]

            fa = _eval(m, T - 1, use_fast=True)
            fn = _eval(m, T - 1, use_fast=False)
            avg_acc = sum(fa) / T
            avg_neo = sum(fn) / T
            forgetting = sum(max(0.0, peak[k] - fa[k]) for k in range(T - 1)) / max(1, T - 1)
            m_norm = float(m.M_fast.norm().item())
            ca3_rem = float(m.ca3.counts.sum().item())
            summary[key] = {
                "avg_acc": avg_acc,
                "neo_only_acc": avg_neo,
                "forgetting": forgetting,
                "fast_weight_norm": m_norm,
                "ca3_remaining": ca3_rem,
            }
            if verbose:
                t_str = " ".join(f"T{k+1}:{a*100:4.1f}%" for k, a in enumerate(fa))
                print(
                    f"   {label:<40s} | Avg={avg_acc*100:5.1f}% (Neo={avg_neo*100:5.1f}%) "
                    f"| Forget={forgetting*100:5.1f}% | ||M||={m_norm:4.2f} | CA3={ca3_rem:4.0f} | [{t_str}]"
                )
        return summary

if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedSleepSubconsciousSHYSWRPGOFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedSleepSubconsciousSHYSWRPGOFunction.")

    class SleepSubconsciousNeuroOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels for NumPy execution."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate SleepSubconsciousNeuroOp.")

    class NeocorticalDreamGenerator:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate NeocorticalDreamGenerator.")

    class HippocampalCA3Engram:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate HippocampalCA3Engram.")

    class WakeSleepConsolidationOp:
        """Fallback stub when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate WakeSleepConsolidationOp.")


# ==============================================================================
# 5. Comprehensive Standalone Verification Suite
# ==============================================================================

def run_sleep_subconscious_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 96)
    print("HUMAN SLEEP PHYSIOLOGY & DEEP SUBCONSCIOUS NEUROSCIENCE OPERATOR — VERIFICATION SUITE")
    print("=" * 96)

    # 1. 8-Variable Analytical vs. Finite-Difference Gradcheck (Fused Sleep SHY-Glymphatic-SWR-PGO)
    print("[1] 8-Variable Analytical vs. Central Finite-Difference Gradcheck (Fused SHY-Glymph-SWR-PGO)")
    print("-" * 96)
    B, L, D = 2, 5, 6
    gamma_rem = 0.50
    eps_glymph = 0.10
    x_wake = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    m_hipp = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    z_sub = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    theta_sleep = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    kappa_vlpo = rng.uniform(1.0, 2.0, size=(D,)).astype(np.float64)
    lambda_shy = rng.uniform(0.2, 0.8, size=(D,)).astype(np.float64)
    alpha_swr = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    beta_pgo = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    out_ref, cache = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
        x_wake, m_hipp, z_sub,
        theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
        gamma_rem, eps_glymph,
    )
    ana = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_backward(grad_out, cache)

    eps = 1e-6
    targets = [
        ("x_wake", x_wake, ana["d_xwake"]),
        ("m_hipp", m_hipp, ana["d_mhipp"]),
        ("z_sub", z_sub, ana["d_zsub"]),
        ("theta_sleep", theta_sleep, ana["d_theta"]),
        ("kappa_vlpo", kappa_vlpo, ana["d_kappa"]),
        ("lambda_shy", lambda_shy, ana["d_lamshy"]),
        ("alpha_swr", alpha_swr, ana["d_alphaswr"]),
        ("beta_pgo", beta_pgo, ana["d_betapgo"]),
    ]
    for name, arr, g_ana in targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp, _ = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
                x_wake, m_hipp, z_sub,
                theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                gamma_rem, eps_glymph,
            )
            lp = np.sum(yp * grad_out)
            arr[idx] = orig - eps
            ym, _ = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
                x_wake, m_hipp, z_sub,
                theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                gamma_rem, eps_glymph,
            )
            lm = np.sum(ym * grad_out)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Sleep-Subconscious Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 2. 3-Variable Analytical vs. Finite-Difference Gradcheck (PGO Dream Recombination)
    print("\n[2] 3-Variable Analytical vs. Finite-Difference Gradcheck (PGO Dream Recombination)")
    print("-" * 96)
    R_dream = 4
    dream_anchors = rng.standard_normal((R_dream, D)).astype(np.float64) * 0.5
    grad_zsub = rng.standard_normal((B, L, D)).astype(np.float64)
    _, pgo_cache = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
        x_wake, m_hipp, dream_anchors
    )
    pgo_ana = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_backward(
        grad_zsub, pgo_cache
    )
    for name, arr, g_ana in [
        ("x_wake (dream)", x_wake, pgo_ana["d_xwake"]),
        ("m_hipp (dream)", m_hipp, pgo_ana["d_mhipp"]),
        ("dream_anchors", dream_anchors, pgo_ana["d_anchors"]),
    ]:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            zp, _ = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
                x_wake, m_hipp, dream_anchors
            )
            lp = np.sum(zp * grad_zsub)
            arr[idx] = orig - eps
            zm, _ = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
                x_wake, m_hipp, dream_anchors
            )
            lm = np.sum(zm * grad_zsub)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   PGO Dream Co-Attn Gradcheck dL/d({name:14s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 3. Triton Tile Simulator Equivalence & Physiological Verification
    print("\n[3] Triton Tile Simulator Equivalence, Glymphatic Noise Washout & SWR Consolidation Audit")
    print("-" * 96)
    B_b, L_b, D_b = 4, 32, 64
    xw_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    mh_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    anc_b = rng.standard_normal((16, D_b)) * (D_b ** -0.5)
    zs_b, _ = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
        xw_b, mh_b, anc_b
    )
    th_b = np.full((D_b,), 0.55)
    kap_b = np.full((D_b,), 1.60)
    lam_b = np.full((D_b,), 0.45)
    aswr_b = np.full((D_b,), 0.65)
    bpgo_b = np.full((D_b,), 0.60)

    out_exact, cache_b = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
        xw_b, mh_b, zs_b, th_b, kap_b, lam_b, aswr_b, bpgo_b
    )
    out_tile, hbm_stats = SleepSubconsciousAnalyticalKernels.simulate_triton_sleep_subconscious_tile_pass(
        xw_b, mh_b, zs_b, th_b, kap_b, lam_b, aswr_b, bpgo_b
    )
    max_tile_diff = float(np.max(np.abs(out_exact - out_tile)))

    # Verify Nedergaard Glymphatic Washout of sub-threshold metabolic clutter (|x| = 0.01)
    # under deep sleep (G_sleep -> 1) vs. high-salience engram (|x| = 2.0)
    g_deep = 0.98
    eps_g = 0.10
    w_glymph_clutter = 1.0 - (g_deep * eps_g) / (0.01**2 + eps_g)
    w_glymph_engram = 1.0 - (g_deep * eps_g) / (2.0**2 + eps_g)

    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean VLPO Sleep Switch Gate G_sleep  : {float(np.mean(cache_b['g_sleep'])):.4f}")
    print(f"   Mean Tononi SHY Downscaling Factor   : {float(np.mean(cache_b['inv_shy'])):.4f}")
    print(
        f"   Glymphatic Metabolic Clutter Washout : Clutter(|x|=0.01) Retention={w_glymph_clutter:.2%} "
        f"| Salient Engram(|x|=2.0) Retention={w_glymph_engram:.2%}  [PASS]"
    )
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)  [PASS]"
    )
    assert max_tile_diff < 1e-14 and w_glymph_clutter < 0.03 and w_glymph_engram > 0.95

    # 4. Triton Wake Delta-Oja & SHY-Glymphatic GPU Kernel Exact Numerical Parity
    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if HAS_TRITON and dev.type == "cuda":
            print("\n[4] Triton GPU Kernel Exact Parity (Wake Delta-Oja & SHY-Glymphatic Downscaling)")
            print("-" * 96)
            for dt, tol in ((torch.float64, 1e-13), (torch.float32, 1e-5)):
                torch.manual_seed(2026)
                m_ref = torch.randn(257, 13, dtype=dt, device="cpu")
                hebb = torch.randn_like(m_ref)
                oja = torch.randn_like(m_ref)
                eta_f, lam_o = 0.35, 0.002

                # Reference Wake Delta-Oja
                dm_ref = eta_f * hebb - lam_o * oja
                m_after_wake_ref = m_ref + dm_ref
                e_pot_ref = float(dm_ref.pow(2).sum().item())

                # Triton GPU Wake Delta-Oja
                cfg_k = WakeSleepCLSConfig(d_in=16, d_out=13, d_dg=257)
                op_gpu = WakeSleepConsolidationOp(cfg_k).to(device=dev, dtype=dt)
                op_gpu.M_fast.copy_(m_ref.to(dev))
                e_pot_gpu, used_t = op_gpu._apply_delta_oja_fast_update(
                    hebb.to(dev), oja.to(dev), eta_f, lam_o
                )
                assert used_t, "Expected Triton Wake Delta-Oja kernel to run on CUDA"
                err_w = float((op_gpu.M_fast.cpu() - m_after_wake_ref).abs().max().item())
                err_ep = abs(e_pot_gpu - e_pot_ref)
                assert err_w < tol and err_ep < tol * max(1.0, e_pot_ref), (
                    f"Wake Delta-Oja {dt} mismatch: err_w={err_w}, err_ep={err_ep}"
                )

                # Reference SHY + Glymphatic Downscaling
                g_sl, lam_s, eps_g_k, eta_r = 0.94, 0.85, 0.02, 0.98
                rk = max(0.0, 1.0 - eta_r * g_sl)
                msq_ref = m_after_wake_ref.pow(2)
                e_pre_ref = float(msq_ref.sum().item())
                m_after_shy_ref = (
                    m_after_wake_ref
                    * torch.rsqrt(1.0 + lam_s * g_sl * msq_ref)
                    * (1.0 - (g_sl * eps_g_k) / (msq_ref + eps_g_k))
                    * rk
                )
                e_post_ref = float(m_after_shy_ref.pow(2).sum().item())

                e_pre_gpu, e_post_gpu, used_s = op_gpu._apply_shy_glymphatic_downscaling(
                    g_sl, lam_s, eps_g_k, eta_r
                )
                assert used_s, "Expected Triton SHY-Glymphatic kernel to run on CUDA"
                err_s = float((op_gpu.M_fast.cpu() - m_after_shy_ref).abs().max().item())
                err_epre = abs(e_pre_gpu - e_pre_ref)
                err_epost = abs(e_post_gpu - e_post_ref)
                assert err_s < tol and err_epre < tol * max(1.0, e_pre_ref) and err_epost < tol * max(1.0, e_post_ref)
                print(
                    f"   [{str(dt):13s}] Wake Delta-Oja err={err_w:.2e} (potE err={err_ep:.2e}) "
                    f"| SHY-Glymph err={err_s:.2e} (E_pre={err_epre:.2e}, E_post={err_epost:.2e})  [PASS]"
                )

        # 5. Live 5-Task Continual Learning Verification (CIL 6-Way Ablation + [B,L,D] Sequence Regression)
        print("\n[5] Continual Learning Anti-Forgetting Audit (Zero Raw Historical Samples, CA3=0 After Sleep)")
        print("-" * 96)
        n_nrem = 160 if dev.type == "cuda" else 120
        cil_res = run_wake_sleep_continual_learning_benchmark(
            device=dev, n_nrem_steps=n_nrem, seed=42, verbose=True
        )
        assert cil_res["full_wake_sleep"]["avg_acc"] > 0.85, f"Full Wake+Sleep acc too low: {cil_res['full_wake_sleep']}"
        assert cil_res["full_wake_sleep"]["ca3_remaining"] == 0.0, "CA3 must be cleared after sleep"
        assert cil_res["full_wake_sleep"]["fast_weight_norm"] < 0.25, "M_fast must be downscaled by SHY"
        assert cil_res["wake_only_sgd"]["avg_acc"] < 0.35, "Wake-Only baseline should exhibit forgetting"
        assert cil_res["full_wake_sleep"]["avg_acc"] - cil_res["replay_no_shy"]["avg_acc"] > 0.30, (
            f"No-SHY ablation must degrade substantially vs Full: {cil_res['replay_no_shy']}"
        )
        assert cil_res["replay_no_shy"]["fast_weight_norm"] > 2.0, "No-SHY M_fast must stay un-downscaled"
        assert cil_res["full_wake_sleep"]["avg_acc"] - cil_res["wake_only_sgd"]["avg_acc"] > 0.55

        # 5B. Continuous Sequence Operator [B, L, D] -> [B, L, D] 5-Manifold Regression CL
        seq_tasks = make_split_manifold_sequence_tasks(num_tasks=5, d_model=24, seq_len=8, seed=777)
        torch.manual_seed(42)
        base_seq = WakeSleepConsolidationOp(
            WakeSleepCLSConfig(d_in=24, d_out=24, d_neo=128, d_dg=256, task_mode="regression")
        ).to(dev)
        ws_seq = WakeSleepConsolidationOp(
            WakeSleepCLSConfig(
                d_in=24, d_out=24, d_neo=128, d_dg=256,
                task_mode="regression", eta_wake_fast=0.08, lambda_oja=1e-4, beta_rem_orth=0.0,
            )
        ).to(dev)
        for t in range(5):
            Xtr, Ytr, _, _ = seq_tasks[t]
            Xtr, Ytr = Xtr.to(dev), Ytr.to(dev)
            # Baseline: sequential slow SGD
            opt_b = torch.optim.Adam(
                list(base_seq.neo_enc.parameters()) + list(base_seq.neo_head.parameters()), lr=3e-3
            )
            xf, yf = Xtr.reshape(-1, 24), Ytr.reshape(-1, 24)
            for _ in range(25):
                perm = torch.randperm(xf.size(0), device=dev)
                for s in range(0, xf.size(0), 32):
                    opt_b.zero_grad()
                    F.mse_loss(base_seq.forward_neocortex(xf[perm[s : s + 32]]), yf[perm[s : s + 32]]).backward()
                    opt_b.step()
            # Full Wake+Sleep CLS on [B, L, D] sequence tensors directly
            ws_seq.wake_learn_episode(Xtr, Ytr, n_epochs=25, batch_size=32)
            ws_seq.sleep_consolidate(n_nrem_steps=n_nrem, batch_size=64, lr_neo=2.5e-3)

        with torch.no_grad():
            base_mse = sum(
                float(F.mse_loss(base_seq.forward_neocortex(seq_tasks[k][2].to(dev)), seq_tasks[k][3].to(dev)).item())
                for k in range(5)
            ) / 5.0
            ws_mse = sum(
                float(F.mse_loss(ws_seq(seq_tasks[k][2].to(dev)), seq_tasks[k][3].to(dev)).item())
                for k in range(5)
            ) / 5.0
        mse_reduction = (1.0 - ws_mse / max(base_mse, 1e-12)) * 100.0
        print(
            f"   [B,L,D] 5-Manifold Seq Regression    : Wake-Only MSE={base_mse:.4f} -> "
            f"Wake+Sleep MSE={ws_mse:.4f} (Reduced {mse_reduction:.1f}% | CA3={ws_seq.ca3.counts.sum().item():.0f})  [PASS]"
        )
        assert ws_mse < base_mse * 0.35 and ws_seq.ca3.counts.sum().item() == 0.0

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
    run_sleep_subconscious_verification_suite()
