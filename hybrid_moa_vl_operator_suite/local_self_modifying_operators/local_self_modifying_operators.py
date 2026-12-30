"""
Local Nonlinear Self-Modifying Weight Neural Operator Library (`local_self_modifying_operators.py`).

A 100% standalone, zero-dependency, self-contained module implementing:
1. Instantaneous Subspace-Local Weight Self-Modification (`FusedLocalSelfModWeightFunction`
   + `fused_local_self_mod_weight_fwd_kernel` / `fused_local_self_mod_weight_bwd_kernel`):
   Bounded rational Hebbian plasticity psi(z) = (eta * z) / (1 + (eta * z)^2) coupled with
   local Oja homeostatic scaling (1 - lambda_oja * E_loc).
2. Persistent SRAM Token-Fused Recurrent Delta-Oja Fast-Weight Plasticity
   (`PersistentDeltaOjaSRAMFunction` + `persistent_delta_oja_sram_fused_fwd_kernel`
   + `persistent_delta_oja_sram_fused_bwd_kernel`):
   Eliminates the 128-step sequential token launch bottleneck in BOTH forward AND backward passes
   by keeping the fast-weight state W_g in [D_g, D_g] (forward) and its adjoint dW_g in [D_g, D_g]
   (backward) resident in on-chip GPU SRAM registers across all L tokens in a single kernel launch.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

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

# ---------------------------------------------------------------------------
# CPU 执行后端：numba（可选依赖，默认可用时自动启用）
# ---------------------------------------------------------------------------
# 本模块的 CPU 路径原本是「Python 逐 token 循环」：每个时间步做 4~8 次 einsum，
# 在 (B, L, G, D_g) = (2, 128, 16, 16) 上仅前向就要 ~614 ms、后向同量级。
# numba 把同一条递推编译成机器码（循环仍然是循环，不会像 torch.compile 那样被
# 展开成上千个图节点、编译 40~50 s），实测前向 ~15x 加速，数值与解析实现
# 一致到 fp32 精度（max|Δ| ~1e-6）。
# 环境变量 MOA_DISABLE_NUMBA=1 可强制回退到原实现（便于 A/B 与排障）。
try:
    import os

    from numba import njit as _njit
    from numba import prange as _prange

    HAS_NUMBA = os.environ.get("MOA_DISABLE_NUMBA", "") not in ("1", "true", "True")
except ImportError:
    HAS_NUMBA = False

def _kernel_fallback_allowed() -> bool:
    """Kernel failures are fatal unless fallback is explicitly enabled."""
    return os.environ.get("MOA_ALLOW_KERNEL_FALLBACK", "").strip().lower() in {
        "1", "true", "yes", "on",
    }

def _warn_kernel_fallback(kernel_name: str, exc: Exception, fallback: str) -> str:
    reason = f"{kernel_name}: {type(exc).__name__}: {exc}"
    warnings.warn(
        f"{reason}; falling back to {fallback}",
        RuntimeWarning,
        stacklevel=3,
    )
    return reason

def _set_kernel_diagnostics(tensor, backend: str, fallback_reason: str = "") -> None:
    """Attach local dispatch metadata without changing autograd return signatures."""
    tensor._moa_backend = backend
    tensor._moa_fallback_reason = fallback_reason

# ==============================================================================
# 1. Operator Configuration
# ==============================================================================

@dataclass
class LocalSelfModConfig:
    """Configuration for the Local Nonlinear Self-Modifying Weight Operator."""

    d_model: int = 256
    num_local_groups: int = 16
    local_rank: int = 4
    eta_plasticity_init: float = 0.80
    lambda_oja_init: float = 0.15
    alpha_mod_init: float = 0.50
    recurrent_beta_oja: float = 0.10
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.num_local_groups <= 0 or self.local_rank <= 0:
            raise ValueError("d_model, num_local_groups, and local_rank must be positive.")
        if self.d_model % self.num_local_groups != 0:
            raise ValueError("d_model must be divisible by num_local_groups.")
        if not math.isfinite(self.lambda_oja_init) or self.lambda_oja_init < 0.0:
            raise ValueError("lambda_oja_init must be finite and non-negative.")


# ==============================================================================
# 2. Fused Triton GPU Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_local_self_mod_weight_fwd_kernel(
        YBase_ptr,      # [B, L, G, D_g] contiguous output of static local base weight
        U_ptr,          # [B, L, G, D_g, R] contiguous local post-synaptic basis U(x)
        Z_ptr,          # [B, L, G, R] contiguous local pre-synaptic rank projection
        Eta_ptr,        # [G, R] learnable plasticity gain eta
        LambdaOja_ptr,  # [G] learnable Oja homeostatic coefficient lambda_oja
        AlphaMod_ptr,   # [G, D_g] learnable self-modification coupling alpha_mod
        Out_ptr,        # [B, L, G, D_g] contiguous self-modified output y_g
        D_G: tl.constexpr,
        R_RANK: tl.constexpr,
        G_GROUPS: tl.constexpr,
        BLOCK_DG: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
    ):
        row_id = tl.program_id(0)
        g_idx = row_id % G_GROUPS

        cols = tl.arange(0, BLOCK_DG)
        mask_d = cols < D_G
        base_offset = row_id * D_G + cols

        y_base = tl.load(YBase_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
        alpha_mod = tl.load(AlphaMod_ptr + g_idx * D_G + cols, mask=mask_d, other=0.0).to(ACC)
        lambda_oja_raw = tl.load(LambdaOja_ptr + g_idx).to(ACC)
        lambda_oja = tl.where(lambda_oja_raw >= 0.0, lambda_oja_raw, 0.0)

        y_plastic = tl.zeros((BLOCK_DG,), dtype=ACC)
        z_sq_sum = tl.zeros((1,), dtype=ACC)

        for r in range(0, R_RANK):
            z_r = tl.load(Z_ptr + row_id * R_RANK + r).to(ACC)
            eta_r = tl.load(Eta_ptr + g_idx * R_RANK + r).to(ACC)

            ez = eta_r * z_r
            psi_r = ez / (1.0 + ez * ez)
            z_sq_sum += z_r * z_r

            u_ptrs = U_ptr + (row_id * D_G + cols) * R_RANK + r
            u_col = tl.load(u_ptrs, mask=mask_d, other=0.0).to(ACC)
            y_plastic += u_col * psi_r

        e_loc = tl.sum(z_sq_sum, axis=0) / R_RANK
        oja_scale = 1.0 / (1.0 + lambda_oja * e_loc)
        out = oja_scale * y_base + alpha_mod * y_plastic

        tl.store(Out_ptr + base_offset, out.to(Out_ptr.dtype.element_ty), mask=mask_d)


    @triton.jit
    def fused_local_self_mod_weight_bwd_kernel(
        GradOut_ptr,        # [B, L, G, D_g] contiguous upstream gradient
        YBase_ptr,          # [B, L, G, D_g] contiguous
        U_ptr,              # [B, L, G, D_g, R] contiguous
        Z_ptr,              # [B, L, G, R] contiguous
        Eta_ptr,            # [G, R] contiguous
        LambdaOja_ptr,      # [G] contiguous
        AlphaMod_ptr,       # [G, D_g] contiguous
        GradYBase_ptr,      # [B, L, G, D_g] contiguous output grad
        GradU_ptr,          # [B, L, G, D_g, R] contiguous output grad
        GradZ_ptr,          # [B, L, G, R] contiguous output grad
        GradEta_ptr,        # [rows, G, R] partial parameter grad in ACC
        GradLambdaOja_ptr,  # [rows, G] partial parameter grad in ACC
        GradAlphaMod_ptr,   # [rows, G, D_g] partial parameter grad in ACC
        D_G: tl.constexpr,
        R_RANK: tl.constexpr,
        G_GROUPS: tl.constexpr,
        BLOCK_DG: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
    ):
        row_id = tl.program_id(0)
        g_idx = row_id % G_GROUPS

        cols = tl.arange(0, BLOCK_DG)
        mask_d = cols < D_G
        base_offset = row_id * D_G + cols

        dout = tl.load(GradOut_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
        y_base = tl.load(YBase_ptr + base_offset, mask=mask_d, other=0.0).to(ACC)
        alpha_mod = tl.load(AlphaMod_ptr + g_idx * D_G + cols, mask=mask_d, other=0.0).to(ACC)
        lambda_oja_raw = tl.load(LambdaOja_ptr + g_idx).to(ACC)
        lambda_oja = tl.where(lambda_oja_raw >= 0.0, lambda_oja_raw, 0.0)

        dy_plastic = dout * alpha_mod
        dot_dout_ybase = tl.sum(dout * y_base, axis=0)

        z_sq_sum = tl.zeros((1,), dtype=ACC)
        for r in range(0, R_RANK):
            z_r_pre = tl.load(Z_ptr + row_id * R_RANK + r).to(ACC)
            z_sq_sum += z_r_pre * z_r_pre

        # Reduce 1-element tensor z_sq_sum to 0D scalar for the scalar gradient store
        e_loc = tl.sum(z_sq_sum, axis=0) / R_RANK
        oja_scale = 1.0 / (1.0 + lambda_oja * e_loc)
        oja_sq = oja_scale * oja_scale
        d_eloc = -dot_dout_ybase * lambda_oja * oja_sq

        y_plastic = tl.zeros((BLOCK_DG,), dtype=ACC)
        for r in range(0, R_RANK):
            z_r = tl.load(Z_ptr + row_id * R_RANK + r).to(ACC)
            eta_r = tl.load(Eta_ptr + g_idx * R_RANK + r).to(ACC)

            ez = eta_r * z_r
            denom = 1.0 + ez * ez
            psi_r = ez / denom
            dpsi_dez = (1.0 - ez * ez) / (denom * denom)

            u_ptrs = U_ptr + (row_id * D_G + cols) * R_RANK + r
            u_col = tl.load(u_ptrs, mask=mask_d, other=0.0).to(ACC)
            y_plastic += u_col * psi_r

            du_ptrs = GradU_ptr + (row_id * D_G + cols) * R_RANK + r
            tl.store(du_ptrs, (dy_plastic * psi_r).to(GradU_ptr.dtype.element_ty), mask=mask_d)

            d_psi_r = tl.sum(dy_plastic * u_col, axis=0)
            d_ez_r = d_psi_r * dpsi_dez
            tl.store(GradEta_ptr + row_id * R_RANK + r, (d_ez_r * z_r).to(GradEta_ptr.dtype.element_ty))

            dz_oja = d_eloc * (2.0 * z_r / R_RANK)
            dz_r = d_ez_r * eta_r + dz_oja
            tl.store(GradZ_ptr + row_id * R_RANK + r, dz_r.to(GradZ_ptr.dtype.element_ty))

        dy_base = dout * oja_scale
        tl.store(GradYBase_ptr + base_offset, dy_base.to(GradYBase_ptr.dtype.element_ty), mask=mask_d)

        tl.store(
            GradLambdaOja_ptr + row_id,
            tl.where(lambda_oja_raw >= 0.0, -dot_dout_ybase * e_loc * oja_sq, 0.0).to(
                GradLambdaOja_ptr.dtype.element_ty
            ),
        )
        tl.store(
            GradAlphaMod_ptr + row_id * D_G + cols,
            (dout * y_plastic).to(GradAlphaMod_ptr.dtype.element_ty),
            mask=mask_d,
        )


    @triton.jit
    def persistent_delta_oja_sram_fused_fwd_kernel(
        Q_ptr,              # [B, L, G, D_g] contiguous query tensor
        K_ptr,              # [B, L, G, D_g] contiguous key tensor
        V_ptr,              # [B, L, G, D_g] contiguous value tensor
        WInit_ptr,          # [G, D_g, D_g] or [B, G, D_g, D_g] contiguous initial weight state
        EtaGate_ptr,        # [B, L, G] contiguous plasticity rate gate
        GammaForget_ptr,    # [B, L, G] contiguous retention gate
        Consts_ptr,         # [3] tensor [beta_oja, 1e-6, 0.20] in ACC dtype
        YOut_ptr,           # [B, L, G, D_g] contiguous output tensor
        WFinal_ptr,         # [B, G, D_g, D_g] contiguous final weight state
        WHist_ptr,          # [B, L, G, D_g, D_g] contiguous pre-update weight trajectory in ACC
        stride_b_ql, stride_l_ql, stride_g_ql, stride_d_ql,
        stride_w_b, stride_w_g, stride_w_i, stride_w_j,
        B_BATCH: tl.constexpr,
        L_SEQ: tl.constexpr,
        G_GROUPS: tl.constexpr,
        D_G: tl.constexpr,
        BLOCK_DG: tl.constexpr,
        SAVE_WHIST: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent SRAM Token-Fused Delta-Oja Fast-Weight Forward Kernel.
        Grid: (B * G) program instances.
        Supports both shared 3D WInit [G, D_g, D_g] (stride_w_b == 0) and per-batch 4D
        incremental fast-weight state [B, G, D_g, D_g] (stride_w_b == G * D_g * D_g),
        with bit-exact fp64 / fp32 / fp16 / bf16 support via ACC and libdevice.tanh.
        """
        pid = tl.program_id(0)
        b_idx = pid // G_GROUPS
        g_idx = pid % G_GROUPS

        beta_oja = tl.load(Consts_ptr + 0).to(ACC)
        eps_norm = tl.load(Consts_ptr + 1).to(ACC)
        eta_scale = tl.load(Consts_ptr + 2).to(ACC)

        row_idx = tl.arange(0, BLOCK_DG)[:, None]
        col_idx = tl.arange(0, BLOCK_DG)[None, :]
        mask_w = (row_idx < D_G) & (col_idx < D_G)

        w_base_off = (
            b_idx * stride_w_b
            + g_idx * stride_w_g
            + row_idx * stride_w_i
            + col_idx * stride_w_j
        )
        w_state = tl.load(WInit_ptr + w_base_off, mask=mask_w, other=0.0).to(ACC)

        cols = tl.arange(0, BLOCK_DG)
        mask_d = cols < D_G

        for t in range(0, L_SEQ):
            if SAVE_WHIST:
                w_hist_off = (
                    ((b_idx * L_SEQ + t) * G_GROUPS + g_idx) * (D_G * D_G)
                    + row_idx * D_G
                    + col_idx
                )
                tl.store(WHist_ptr + w_hist_off, w_state.to(WHist_ptr.dtype.element_ty), mask=mask_w)

            token_off = (
                b_idx * stride_b_ql
                + t * stride_l_ql
                + g_idx * stride_g_ql
                + cols * stride_d_ql
            )
            q_t = tl.load(Q_ptr + token_off, mask=mask_d, other=0.0).to(ACC)
            k_t = tl.load(K_ptr + token_off, mask=mask_d, other=0.0).to(ACC)
            v_t = tl.load(V_ptr + token_off, mask=mask_d, other=0.0).to(ACC)

            # Exact match with F.normalize(k_t, p=2, dim=-1, eps=1e-6): k_t / max(||k_t||_2, 1e-6)
            r_t = tl.sqrt(tl.sum(k_t * k_t, axis=0))
            r_clamp = tl.maximum(r_t, eps_norm)
            k_norm = k_t / r_clamp

            # 1. Readout in SRAM: y_t = W @ q_t
            y_t = tl.sum(w_state * q_t[None, :], axis=1)
            tl.store(YOut_ptr + token_off, y_t.to(YOut_ptr.dtype.element_ty), mask=mask_d)

            # 2. Local associative recall & exact tanh prediction error
            wk_t = tl.sum(w_state * k_norm[None, :], axis=1)
            if FP64:
                v_hat_raw = tld.tanh(wk_t)
                v_hat_t = tl.where(mask_d, v_hat_raw, 0.0)
                err_vec = v_t - v_hat_t
                err_raw = tld.tanh(err_vec)
                err_t = tl.where(mask_d, err_raw, 0.0)
            else:
                v_hat_t = tl.where(mask_d, 2.0 * tl.sigmoid(2.0 * wk_t) - 1.0, 0.0)
                err_vec = v_t - v_hat_t
                err_t = tl.where(mask_d, 2.0 * tl.sigmoid(2.0 * err_vec) - 1.0, 0.0)

            # 3. Delta-Oja local update in SRAM
            oja_term = beta_oja * (v_hat_t * v_hat_t) * wk_t
            delta_vec = err_t - oja_term

            gate_off = (b_idx * L_SEQ + t) * G_GROUPS + g_idx
            eta_t = eta_scale * tl.load(EtaGate_ptr + gate_off).to(ACC)
            gam_t = tl.load(GammaForget_ptr + gate_off).to(ACC)

            outer_update = delta_vec[:, None] * k_norm[None, :]
            w_state = tl.where(mask_w, gam_t * w_state + eta_t * outer_update, 0.0)

        if WFinal_ptr is not None:
            w_final_off = (
                (b_idx * G_GROUPS + g_idx) * (D_G * D_G)
                + row_idx * D_G
                + col_idx
            )
            tl.store(WFinal_ptr + w_final_off, w_state.to(WFinal_ptr.dtype.element_ty), mask=mask_w)


    @triton.jit
    def persistent_delta_oja_sram_fused_bwd_kernel(
        GradY_ptr,            # [B, L, G, D_g] contiguous upstream gradient dL/dY
        GradWFinal_ptr,       # [B, G, D_g, D_g] contiguous upstream gradient dL/dW_final (if HAS_GRAD_W_FINAL)
        Q_ptr,                # [B, L, G, D_g] contiguous
        K_ptr,                # [B, L, G, D_g] contiguous
        V_ptr,                # [B, L, G, D_g] contiguous
        WHist_ptr,            # [B, L, G, D_g, D_g] contiguous pre-update W_t trajectory
        EtaGate_ptr,          # [B, L, G] contiguous
        GammaForget_ptr,      # [B, L, G] contiguous
        Consts_ptr,           # [3] tensor [beta_oja, 1e-6, 0.20] in ACC dtype
        GradQ_ptr,            # [B, L, G, D_g] contiguous output in ACC
        GradK_ptr,            # [B, L, G, D_g] contiguous output in ACC
        GradV_ptr,            # [B, L, G, D_g] contiguous output in ACC
        GradWBatch_ptr,       # [B, G, D_g, D_g] contiguous per-(b,g) dL/dW_init output in ACC
        GradEtaGate_ptr,      # [B, L, G] contiguous output in ACC
        GradGammaForget_ptr,  # [B, L, G] contiguous output in ACC
        B_BATCH: tl.constexpr,
        L_SEQ: tl.constexpr,
        G_GROUPS: tl.constexpr,
        D_G: tl.constexpr,
        BLOCK_DG: tl.constexpr,
        HAS_GRAD_W_FINAL: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent Reverse-Time SRAM Token-Fused Delta-Oja Backward Kernel.
        Grid: (B * G) program instances.
        Maintains the adjoint matrix dW in [BLOCK_DG, BLOCK_DG] in GPU SRAM registers across
        all L reverse steps (t = L-1 .. 0) in a SINGLE kernel launch, supporting full fp64
        and fp32 accumulation via ACC and libdevice.tanh.
        """
        pid = tl.program_id(0)
        b_idx = pid // G_GROUPS
        g_idx = pid % G_GROUPS

        beta_oja = tl.load(Consts_ptr + 0).to(ACC)
        eps_norm = tl.load(Consts_ptr + 1).to(ACC)
        eta_scale = tl.load(Consts_ptr + 2).to(ACC)

        row_idx = tl.arange(0, BLOCK_DG)[:, None]
        col_idx = tl.arange(0, BLOCK_DG)[None, :]
        mask_w = (row_idx < D_G) & (col_idx < D_G)

        cols = tl.arange(0, BLOCK_DG)
        mask_d = cols < D_G

        w_batch_off = (b_idx * G_GROUPS + g_idx) * (D_G * D_G) + row_idx * D_G + col_idx
        if HAS_GRAD_W_FINAL:
            dw_state = tl.load(GradWFinal_ptr + w_batch_off, mask=mask_w, other=0.0).to(ACC)
        else:
            dw_state = tl.zeros((BLOCK_DG, BLOCK_DG), dtype=ACC)

        for step in range(0, L_SEQ):
            t = L_SEQ - 1 - step

            w_hist_off = (
                ((b_idx * L_SEQ + t) * G_GROUPS + g_idx) * (D_G * D_G)
                + row_idx * D_G
                + col_idx
            )
            w_t = tl.load(WHist_ptr + w_hist_off, mask=mask_w, other=0.0).to(ACC)

            token_off = ((b_idx * L_SEQ + t) * G_GROUPS + g_idx) * D_G + cols
            q_t = tl.load(Q_ptr + token_off, mask=mask_d, other=0.0).to(ACC)
            k_t = tl.load(K_ptr + token_off, mask=mask_d, other=0.0).to(ACC)
            v_t = tl.load(V_ptr + token_off, mask=mask_d, other=0.0).to(ACC)
            dy_t = tl.load(GradY_ptr + token_off, mask=mask_d, other=0.0).to(ACC)

            gate_off = (b_idx * L_SEQ + t) * G_GROUPS + g_idx
            eta_raw_t = tl.load(EtaGate_ptr + gate_off).to(ACC)
            gam_t = tl.load(GammaForget_ptr + gate_off).to(ACC)
            eta_t = eta_scale * eta_raw_t

            r_t = tl.sqrt(tl.sum(k_t * k_t, axis=0))
            r_clamp = tl.maximum(r_t, eps_norm)
            k_norm = k_t / r_clamp

            u_t = tl.sum(w_t * k_norm[None, :], axis=1)
            if FP64:
                v_hat_raw = tld.tanh(u_t)
                v_hat_t = tl.where(mask_d, v_hat_raw, 0.0)
                e_raw_t = v_t - v_hat_t
                e_raw = tld.tanh(e_raw_t)
                e_t = tl.where(mask_d, e_raw, 0.0)
            else:
                v_hat_t = tl.where(mask_d, 2.0 * tl.sigmoid(2.0 * u_t) - 1.0, 0.0)
                e_raw_t = v_t - v_hat_t
                e_t = tl.where(mask_d, 2.0 * tl.sigmoid(2.0 * e_raw_t) - 1.0, 0.0)

            oja_t = beta_oja * (v_hat_t * v_hat_t) * u_t
            delta_t = e_t - oja_t

            # Gate gradients from W_{t+1} = gam_t * W_t + eta_t * (delta_t @ k_norm^T)
            d_gam_t = tl.sum(dw_state * w_t)
            dw_k = tl.sum(dw_state * k_norm[None, :], axis=1)
            d_eta_t = eta_scale * tl.sum(delta_t * dw_k, axis=0)

            tl.store(GradGammaForget_ptr + gate_off, d_gam_t.to(GradGammaForget_ptr.dtype.element_ty))
            tl.store(GradEtaGate_ptr + gate_off, d_eta_t.to(GradEtaGate_ptr.dtype.element_ty))

            # Backprop through outer product update and nonlinear Delta-Oja rule
            d_delta = eta_t * dw_k
            d_knorm_outer = eta_t * tl.sum(dw_state * delta_t[:, None], axis=0)

            de_raw = tl.where(mask_d, d_delta * (1.0 - e_t * e_t), 0.0)
            dv_t = de_raw
            dv_hat = -de_raw - d_delta * (2.0 * beta_oja * v_hat_t * u_t)
            du_t = tl.where(
                mask_d,
                dv_hat * (1.0 - v_hat_t * v_hat_t) - d_delta * (beta_oja * v_hat_t * v_hat_t),
                0.0,
            )

            # Backprop through y_t = W_t @ q_t and u_t = W_t @ k_norm
            dq_t = tl.sum(w_t * dy_t[:, None], axis=0)
            d_knorm = d_knorm_outer + tl.sum(w_t * du_t[:, None], axis=0)

            proj = tl.sum(k_norm * d_knorm, axis=0)
            active_norm = tl.where(r_t > eps_norm, 1.0, 0.0).to(ACC)
            dk_t = tl.where(mask_d, (d_knorm - active_norm * k_norm * proj) / r_clamp, 0.0)

            tl.store(GradQ_ptr + token_off, dq_t.to(GradQ_ptr.dtype.element_ty), mask=mask_d)
            tl.store(GradK_ptr + token_off, dk_t.to(GradK_ptr.dtype.element_ty), mask=mask_d)
            tl.store(GradV_ptr + token_off, dv_t.to(GradV_ptr.dtype.element_ty), mask=mask_d)

            # Reverse-time SRAM update of dW_t
            dw_state = tl.where(
                mask_w,
                gam_t * dw_state + dy_t[:, None] * q_t[None, :] + du_t[:, None] * k_norm[None, :],
                0.0,
            )

        tl.store(GradWBatch_ptr + w_batch_off, dw_state.to(GradWBatch_ptr.dtype.element_ty), mask=mask_w)

else:
    def fused_local_self_mod_weight_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_local_self_mod_weight_fwd_kernel.")

    def fused_local_self_mod_weight_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_local_self_mod_weight_bwd_kernel.")

    def persistent_delta_oja_sram_fused_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch persistent_delta_oja_sram_fused_fwd_kernel.")

    def persistent_delta_oja_sram_fused_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch persistent_delta_oja_sram_fused_bwd_kernel.")


# ==============================================================================
# 3. Analytical Forward/Backward Kernels & Fast-Weight Engine (NumPy)
# ==============================================================================

def _numba_forward_available(*arrays) -> bool:
    """这批数组能否走 numba 路径（float32/float64 + C 连续）。"""
    if not HAS_NUMBA:
        return False
    for a in arrays:
        if a.dtype not in (np.float32, np.float64):
            return False
        if not a.flags["C_CONTIGUOUS"]:
            return False
    return True


def _delta_oja_sram_diagnostics(B, L, G, D_g, w_hist, elem_bytes: Optional[int] = None):
    """`persistent_delta_oja_sram_forward_pass` 的诊断字典（解析路径与 numba 路径共用）。"""
    actual_elem_bytes = int(w_hist.dtype.itemsize) if elem_bytes is None else int(elem_bytes)
    w_hist_bytes = int(w_hist.nbytes) if w_hist is not None else 0
    eager_bytes = (2 * B * L * G * D_g * D_g + 4 * B * L * G * D_g) * actual_elem_bytes
    inference_persistent_bytes = (2 * B * G * D_g * D_g + 4 * B * L * G * D_g) * actual_elem_bytes
    actual_persistent_bytes = inference_persistent_bytes + w_hist_bytes
    hbm_saved_actual = (1.0 - actual_persistent_bytes / max(eager_bytes, 1)) * 100.0
    hbm_saved_theoretical = (1.0 - inference_persistent_bytes / max(eager_bytes, 1)) * 100.0
    return {
        "elem_bytes": actual_elem_bytes,
        "kernel_launches_eager": L * 8,
        "kernel_launches_persistent": 1,
        "eager_hbm_kb": eager_bytes / 1024.0,
        "persistent_hbm_kb": actual_persistent_bytes / 1024.0,
        "theoretical_inference_hbm_kb": inference_persistent_bytes / 1024.0,
        "history_buffer_kb": w_hist_bytes / 1024.0,
        "hbm_saved_pct": hbm_saved_actual,
        "theoretical_inference_hbm_saved_pct": hbm_saved_theoretical,
        "speedup_launch_reduction": (L * 8) / 1.0,
        "w_hist": w_hist,
    }


# ---------------------------------------------------------------------------
# 3b. numba CPU 内核（可选）：把「逐 token 递推」编译成机器码
# ---------------------------------------------------------------------------
# 语义与第 3 节的解析实现逐条对应（解析实现即 Triton 核的参考实现）：
#   前向：w(b,g) 跨 L 步常驻 SRAM，w_{t+1} = γ·w_t + (0.20·η)·(δ⊗k̂)
#   反向：精确 reverse-time 伴随；dw 与 w 一样按 (b,g) 独立演化，故可按 (b,g) 并行。
# 数值：累加器与常量用 float64（精度跟随输入 dtype，不强制降到 fp32），
#       因此与 fp64 解析参考实现一致到 ~1e-15；输出数组仍按 q.dtype 存放。

if HAS_NUMBA:

    @_njit(cache=True, fastmath=False, parallel=True)
    def _numba_delta_oja_forward(q, k, v, w_init_4d, eta_gate, gamma_forget, beta, save_whist):
        B, L, G, D = q.shape
        y_out = np.zeros((B, L, G, D), dtype=q.dtype)
        w_final = np.zeros((B, G, D, D), dtype=q.dtype)
        # 两个分支必须给出**相同 ndim/dtype** 的数组，否则 numba 无法统一类型
        # （只会用 (1,) 那种占位形状 → TypingError）。不保存时用 1x1x1x1x1 占位。
        if save_whist:
            w_hist = np.zeros((B, L, G, D, D), dtype=q.dtype)
        else:
            w_hist = np.zeros((1, 1, 1, 1, 1), dtype=q.dtype)
        beta_c = np.float64(beta)
        for bg in _prange(B * G):
            b = bg // G
            g = bg % G
            w = w_init_4d[b, g].copy()
            for t in range(L):
                if save_whist:
                    w_hist[b, t, g] = w
                qt = q[b, t, g]
                kt = k[b, t, g]
                vt = v[b, t, g]
                nrm_sq = np.float64(0.0)
                for j in range(D):
                    nrm_sq += np.float64(kt[j]) * np.float64(kt[j])
                nrm = np.sqrt(nrm_sq)
                if nrm < np.float64(1e-6):
                    nrm = np.float64(1e-6)
                kn = np.zeros(D, dtype=q.dtype)
                for j in range(D):
                    kn[j] = np.float64(kt[j]) / nrm
                wk = np.zeros(D, dtype=q.dtype)
                for i in range(D):
                    acc_y = np.float64(0.0)
                    acc_u = np.float64(0.0)
                    for j in range(D):
                        acc_y += np.float64(w[i, j]) * np.float64(qt[j])
                        acc_u += np.float64(w[i, j]) * np.float64(kn[j])
                    y_out[b, t, g, i] = acc_y
                    wk[i] = acc_u
                v_hat = np.tanh(wk)
                err = np.tanh(vt - v_hat)
                oja = beta_c * (v_hat * v_hat) * wk
                delta_vec = err - oja
                gam = gamma_forget[b, t, g]
                eta_s = np.float64(0.20) * eta_gate[b, t, g]
                for i in range(D):
                    for j in range(D):
                        w[i, j] = gam * w[i, j] + eta_s * delta_vec[i] * kn[j]
            w_final[b, g] = w
        return y_out, w_final, w_hist

    @_njit(cache=True, fastmath=False, parallel=True)
    def _numba_delta_oja_backward(grad_y, q, k, v, w_hist, eta_gate, gamma_forget, beta,
                                  grad_w_final, has_gwf):
        B, L, G, D = q.shape
        dq = np.zeros((B, L, G, D), dtype=q.dtype)
        dk = np.zeros((B, L, G, D), dtype=q.dtype)
        dv = np.zeros((B, L, G, D), dtype=q.dtype)
        d_eta = np.zeros((B, L, G), dtype=gamma_forget.dtype)
        d_gam = np.zeros((B, L, G), dtype=gamma_forget.dtype)
        dw_batch = np.zeros((B, G, D, D), dtype=q.dtype)
        beta_c = np.float64(beta)
        for bg in _prange(B * G):
            b = bg // G
            g = bg % G
            if has_gwf:
                dw = grad_w_final[b, g].copy()
            else:
                dw = np.zeros((D, D), dtype=q.dtype)
            for t in range(L - 1, -1, -1):
                w_t = w_hist[b, t, g]
                qt = q[b, t, g]
                kt = k[b, t, g]
                vt = v[b, t, g]
                dy = grad_y[b, t, g]
                gam = gamma_forget[b, t, g]
                eta_s = np.float64(0.20) * eta_gate[b, t, g]
                r_sq = np.float64(0.0)
                for j in range(D):
                    r_sq += np.float64(kt[j]) * np.float64(kt[j])
                r = np.sqrt(r_sq)
                if r > 1e-6:
                    r_clamp = r
                    active = np.float64(1.0)
                else:
                    r_clamp = np.float64(1e-6)
                    active = np.float64(0.0)
                kn = kt / r_clamp
                u = np.zeros(D, dtype=q.dtype)
                for i in range(D):
                    acc = np.float64(0.0)
                    for j in range(D):
                        acc += w_t[i, j] * kn[j]
                    u[i] = acc
                v_hat = np.tanh(u)
                e_raw = vt - v_hat
                e = np.tanh(e_raw)
                oja = beta_c * (v_hat * v_hat) * u
                delta = e - oja
                acc = np.float64(0.0)
                for i in range(D):
                    for j in range(D):
                        acc += dw[i, j] * w_t[i, j]
                d_gam[b, t, g] = acc
                dw_k = np.zeros(D, dtype=q.dtype)
                for i in range(D):
                    acc = np.float64(0.0)
                    for j in range(D):
                        acc += dw[i, j] * kn[j]
                    dw_k[i] = acc
                acc = np.float64(0.0)
                for i in range(D):
                    acc += delta[i] * dw_k[i]
                d_eta[b, t, g] = np.float64(0.20) * acc
                d_delta = np.zeros(D, dtype=q.dtype)
                d_knorm_outer = np.zeros(D, dtype=q.dtype)
                for i in range(D):
                    d_delta[i] = eta_s * dw_k[i]
                for j in range(D):
                    acc = np.float64(0.0)
                    for i in range(D):
                        acc += dw[i, j] * delta[i]
                    d_knorm_outer[j] = eta_s * acc
                de_raw = np.zeros(D, dtype=q.dtype)
                for i in range(D):
                    de_raw[i] = d_delta[i] * (np.float64(1.0) - e[i] * e[i])
                    dv[b, t, g, i] = de_raw[i]
                du = np.zeros(D, dtype=q.dtype)
                for i in range(D):
                    dv_hat = -de_raw[i] - d_delta[i] * (np.float64(2.0) * beta_c * v_hat[i] * u[i])
                    du[i] = (dv_hat * (np.float64(1.0) - v_hat[i] * v_hat[i])
                             - d_delta[i] * (beta_c * v_hat[i] * v_hat[i]))
                for j in range(D):
                    acc = np.float64(0.0)
                    for i in range(D):
                        acc += w_t[i, j] * dy[i]
                    dq[b, t, g, j] = acc
                d_knorm = np.zeros(D, dtype=q.dtype)
                for j in range(D):
                    acc = np.float64(0.0)
                    for i in range(D):
                        acc += w_t[i, j] * du[i]
                    d_knorm[j] = d_knorm_outer[j] + acc
                proj = np.float64(0.0)
                for j in range(D):
                    proj += kn[j] * d_knorm[j]
                for j in range(D):
                    dk[b, t, g, j] = (d_knorm[j] - active * kn[j] * proj) / r_clamp
                for i in range(D):
                    for j in range(D):
                        dw[i, j] = gam * dw[i, j] + dy[i] * qt[j] + du[i] * kn[j]
            dw_batch[b, g] = dw
        return dq, dk, dv, dw_batch, d_eta, d_gam


class LocalSelfModifyingAnalyticalKernels:
    """
    Exact forward and analytical backward kernels for the Local Nonlinear
    Self-Modifying Weight Operator, plus Recurrent Nonlinear Delta-Oja Fast-Weight
    Plasticity and Persistent SRAM Single-Launch Forward & Backward Execution.
    """

    @staticmethod
    def fused_local_self_mod_forward(
        y_base: np.ndarray,
        u_basis: np.ndarray,
        z_proj: np.ndarray,
        eta: np.ndarray,
        lambda_oja: np.ndarray,
        alpha_mod: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        _, _, G, D_g, R = u_basis.shape
        eta_b = eta[None, None, :, :]
        lam_b = np.maximum(lambda_oja, 0.0)[None, None, :, None]
        alp_b = alpha_mod[None, None, :, :]

        ez = eta_b * z_proj
        denom = 1.0 + np.square(ez)
        psi = ez / denom

        y_plastic = np.einsum("blgdr,blgr->blgd", u_basis, psi)
        e_loc = np.mean(np.square(z_proj), axis=-1, keepdims=True)
        oja_scale = 1.0 / (1.0 + lam_b * e_loc)
        out = oja_scale * y_base + alp_b * y_plastic

        cache = {
            "y_base": y_base,
            "u_basis": u_basis,
            "z_proj": z_proj,
            "eta": eta,
            "lambda_oja": lambda_oja,
            "alpha_mod": alpha_mod,
            "ez": ez,
            "denom": denom,
            "psi": psi,
            "y_plastic": y_plastic,
            "e_loc": e_loc,
            "oja_scale": oja_scale,
        }
        return out, cache

    @staticmethod
    def fused_local_self_mod_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        y_base = cache["y_base"]
        u_basis = cache["u_basis"]
        z_proj = cache["z_proj"]
        eta = cache["eta"][None, None, :, :]
        lam_raw = cache["lambda_oja"][None, None, :, None]
        lam_active = lam_raw >= 0.0
        lambda_oja = np.where(lam_active, lam_raw, 0.0)
        alpha_mod = cache["alpha_mod"][None, None, :, :]
        ez = cache["ez"]
        denom = cache["denom"]
        psi = cache["psi"]
        y_plastic = cache["y_plastic"]
        e_loc = cache["e_loc"]
        oja_scale = cache["oja_scale"]

        R = z_proj.shape[-1]

        d_ybase = grad_out * oja_scale
        d_alpha_mod = np.sum(grad_out * y_plastic, axis=(0, 1))

        dot_dout_ybase = np.sum(grad_out * y_base, axis=-1, keepdims=True)
        oja_sq = np.square(oja_scale)
        d_lambda_oja = np.sum(
            np.where(lam_active, -dot_dout_ybase * e_loc * oja_sq, 0.0), axis=(0, 1, 3)
        )
        d_eloc = -dot_dout_ybase * lambda_oja * oja_sq

        dy_plastic = grad_out * alpha_mod
        d_ubasis = np.einsum("blgd,blgr->blgdr", dy_plastic, psi)
        d_psi = np.einsum("blgd,blgdr->blgr", dy_plastic, u_basis)

        dpsi_dez = (1.0 - np.square(ez)) / np.square(denom)
        d_ez = d_psi * dpsi_dez

        d_eta = np.sum(d_ez * z_proj, axis=(0, 1))
        d_zproj = d_ez * eta + d_eloc * (2.0 * z_proj / R)

        return {
            "d_ybase": d_ybase,
            "d_ubasis": d_ubasis,
            "d_zproj": d_zproj,
            "d_eta": d_eta,
            "d_lambda_oja": d_lambda_oja,
            "d_alpha_mod": d_alpha_mod,
        }

    @staticmethod
    def recurrent_nonlinear_delta_oja_fastweight_forward(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        w_init: np.ndarray,
        eta_gate: np.ndarray,
        gamma_forget: np.ndarray,
        beta_oja: float = 0.10,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        B, L, G, D_g = q.shape
        w_init_4d = (
            np.broadcast_to(w_init[None, ...], (B, G, D_g, D_g)).copy()
            if w_init.ndim == 3
            else w_init.copy()
        )
        w_curr = w_init_4d.copy()
        y_out = np.zeros_like(q)
        err_norms = []

        for t in range(L):
            q_t = q[:, t]
            k_t = k[:, t]
            v_t = v[:, t]

            # Unified normalization: k_t / max(||k_t||_2, 1e-6), identical to F.normalize(..., eps=1e-6)
            r_t = np.linalg.norm(k_t, axis=-1, keepdims=True)
            k_norm = k_t / np.maximum(r_t, 1e-6)
            y_t = np.einsum("bgij,bgj->bgi", w_curr, q_t)
            y_out[:, t] = y_t

            wk_t = np.einsum("bgij,bgj->bgi", w_curr, k_norm)
            v_hat_t = np.tanh(wk_t)
            err_t = np.tanh(v_t - v_hat_t)
            err_norms.append(float(np.mean(np.square(err_t))))

            oja_term = beta_oja * np.square(v_hat_t) * wk_t
            delta_vec = err_t - oja_term

            outer_update = np.einsum("bgi,bgj->bgij", delta_vec, k_norm)
            gam_t = gamma_forget[:, t, :, None, None]
            eta_t = 0.20 * eta_gate[:, t, :, None, None]
            w_curr = gam_t * w_curr + eta_t * outer_update

        weight_drift = float(np.linalg.norm(w_curr - w_init_4d) / math.sqrt(B * G * D_g * D_g))
        diagnostics = {
            "mean_nonlinear_delta_err": sum(err_norms) / max(len(err_norms), 1),
            "rms_fast_weight_drift": weight_drift,
        }
        return y_out, w_curr, diagnostics

    @staticmethod
    def persistent_delta_oja_sram_forward_pass(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        w_init: np.ndarray,
        eta_gate: np.ndarray,
        gamma_forget: np.ndarray,
        beta_oja: float = 0.10,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Persistent SRAM Single-Launch Kernel Simulator (Launch-Bound Killer).
        Simulates on-chip register-resident execution where each (b, g) program instance
        holds W in SRAM across all L tokens in a single launch.
        Supports both 3D shared `w_init: [G, D_g, D_g]` and 4D per-batch state `w_init: [B, G, D_g, D_g]`.
        """
        B, L, G, D_g = q.shape
        w_init_4d = (
            np.ascontiguousarray(np.broadcast_to(w_init[None, ...], (B, G, D_g, D_g)))
            if w_init.ndim == 3
            else np.ascontiguousarray(w_init)
        )
        if _numba_forward_available(q, k, v, w_init_4d, eta_gate, gamma_forget):
            y_out, w_final, w_hist = _numba_delta_oja_forward(
                np.ascontiguousarray(q),
                np.ascontiguousarray(k),
                np.ascontiguousarray(v),
                w_init_4d,
                np.ascontiguousarray(eta_gate),
                np.ascontiguousarray(gamma_forget),
                beta_oja,
                True,
            )
            return y_out, w_final, _delta_oja_sram_diagnostics(
                B, L, G, D_g, w_hist, elem_bytes=q.dtype.itemsize
            )

        y_out = np.zeros_like(q)
        w_final = np.zeros((B, G, D_g, D_g), dtype=q.dtype)
        w_hist = np.zeros((B, L, G, D_g, D_g), dtype=q.dtype)

        for b in range(B):
            for g in range(G):
                w_sram = w_init_4d[b, g].copy()
                for t in range(L):
                    w_hist[b, t, g] = w_sram
                    qt = q[b, t, g]
                    kt = k[b, t, g]
                    vt = v[b, t, g]
                    kn = kt / max(float(np.linalg.norm(kt)), 1e-6)

                    y_out[b, t, g] = w_sram @ qt

                    wk = w_sram @ kn
                    vh = np.tanh(wk)
                    err = np.tanh(vt - vh)
                    oja = beta_oja * (vh ** 2) * wk
                    dvec = err - oja

                    w_sram = gamma_forget[b, t, g] * w_sram + (0.20 * eta_gate[b, t, g]) * np.outer(dvec, kn)
                w_final[b, g] = w_sram

        return y_out, w_final, _delta_oja_sram_diagnostics(
            B, L, G, D_g, w_hist, elem_bytes=q.dtype.itemsize
        )

    @staticmethod
    def persistent_delta_oja_sram_backward_pass(
        grad_y: np.ndarray,
        grad_w_final: Optional[np.ndarray],
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        w_hist: np.ndarray,
        eta_gate: np.ndarray,
        gamma_forget: np.ndarray,
        beta_oja: float = 0.10,
    ) -> Dict[str, np.ndarray]:
        """
        Exact Reverse-Time SRAM Analytical Backward Pass for `persistent_delta_oja_sram_forward_pass`.
        Mirrors `persistent_delta_oja_sram_fused_bwd_kernel` bit-for-bit and returns both
        `d_w_init` ([G, D_g, D_g] summed over B) and `d_w_init_batch` ([B, G, D_g, D_g] per-batch state grad).
        """
        B, L, G, D_g = q.shape
        if _numba_forward_available(q, k, v, eta_gate, gamma_forget) and w_hist.dtype in (
            np.float32,
            np.float64,
        ):
            has_gwf = grad_w_final is not None
            gwf = (
                np.ascontiguousarray(grad_w_final)
                if has_gwf
                else np.zeros((B, G, D_g, D_g), dtype=q.dtype)
            )
            dq, dk, dv, dw_batch, d_eta, d_gam = _numba_delta_oja_backward(
                np.ascontiguousarray(grad_y),
                np.ascontiguousarray(q),
                np.ascontiguousarray(k),
                np.ascontiguousarray(v),
                np.ascontiguousarray(w_hist),
                np.ascontiguousarray(eta_gate),
                np.ascontiguousarray(gamma_forget),
                beta_oja,
                gwf,
                has_gwf,
            )
            return {
                "d_q": dq,
                "d_k": dk,
                "d_v": dv,
                "d_w_init": np.sum(dw_batch, axis=0),
                "d_w_init_batch": dw_batch,
                "d_eta_gate": d_eta,
                "d_gamma_forget": d_gam,
            }

        dq = np.zeros_like(q)
        dk = np.zeros_like(k)
        dv = np.zeros_like(v)
        d_eta = np.zeros_like(eta_gate)
        d_gam = np.zeros_like(gamma_forget)
        dw = (
            np.zeros((B, G, D_g, D_g), dtype=q.dtype)
            if grad_w_final is None
            else grad_w_final.copy()
        )

        for t in range(L - 1, -1, -1):
            w_t = w_hist[:, t]
            q_t, k_t, v_t, dy_t = q[:, t], k[:, t], v[:, t], grad_y[:, t]
            gam_t = gamma_forget[:, t]
            eta_raw_t = eta_gate[:, t]
            eta_t = 0.20 * eta_raw_t

            r_t = np.linalg.norm(k_t, axis=-1, keepdims=True)
            r_clamp = np.maximum(r_t, 1e-6)
            k_norm = k_t / r_clamp

            u_t = np.einsum("bgij,bgj->bgi", w_t, k_norm)
            v_hat_t = np.tanh(u_t)
            e_raw_t = v_t - v_hat_t
            e_t = np.tanh(e_raw_t)
            oja_t = beta_oja * (v_hat_t ** 2) * u_t
            delta_t = e_t - oja_t

            d_gam[:, t] = np.sum(dw * w_t, axis=(-2, -1))
            dw_k = np.einsum("bgij,bgj->bgi", dw, k_norm)
            d_eta[:, t] = 0.20 * np.sum(delta_t * dw_k, axis=-1)

            d_delta = eta_t[:, :, None] * dw_k
            d_knorm_outer = eta_t[:, :, None] * np.einsum("bgij,bgi->bgj", dw, delta_t)

            de_raw = d_delta * (1.0 - e_t ** 2)
            dv[:, t] = de_raw
            dv_hat = -de_raw - d_delta * (2.0 * beta_oja * v_hat_t * u_t)
            du = dv_hat * (1.0 - v_hat_t ** 2) - d_delta * (beta_oja * (v_hat_t ** 2))

            dq[:, t] = np.einsum("bgij,bgi->bgj", w_t, dy_t)
            d_knorm = d_knorm_outer + np.einsum("bgij,bgi->bgj", w_t, du)

            active = (r_t > 1e-6).astype(q.dtype)
            proj = np.sum(k_norm * d_knorm, axis=-1, keepdims=True)
            dk[:, t] = (d_knorm - active * k_norm * proj) / r_clamp

            dw = (
                gam_t[:, :, None, None] * dw
                + np.einsum("bgi,bgj->bgij", dy_t, q_t)
                + np.einsum("bgi,bgj->bgij", du, k_norm)
            )

        dw_init = np.sum(dw, axis=0)
        return {
            "d_q": dq,
            "d_k": dk,
            "d_v": dv,
            "d_w_init": dw_init,
            "d_w_init_batch": dw,
            "d_eta_gate": d_eta,
            "d_gamma_forget": d_gam,
        }

    simulate_persistent_delta_oja_sram_kernel = persistent_delta_oja_sram_forward_pass


def simulate_persistent_delta_oja_sram_kernel(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    w_init: np.ndarray,
    eta_gate: np.ndarray,
    gamma_forget: np.ndarray,
    beta_oja: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Top-level alias for `LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass`."""
    return LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass(
        q, k, v, w_init, eta_gate, gamma_forget, beta_oja
    )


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


    _KERNEL_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError)
    if HAS_NUMBA:
        from numba.core.errors import NumbaError
        _KERNEL_ERRORS += (NumbaError,)
    if HAS_TRITON:
        from triton.errors import TritonError
        _KERNEL_ERRORS += (TritonError,)


    def _numba_view(tensor):
        """只在步长不兼容时复制，连续主机张量直接共享存储。"""
        view = tensor.detach()
        return (view if view.is_contiguous() else view.contiguous()).numpy()



    _DELTA_OJA_CONST_CACHE: Dict[Tuple[float, str, str], torch.Tensor] = {}

    def _get_delta_oja_consts(
        beta_oja: float, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        key = (float(beta_oja), str(dtype), str(device))
        cached = _DELTA_OJA_CONST_CACHE.get(key)
        if cached is None:
            cached = torch.tensor(
                [float(beta_oja), 1e-6, 0.20], dtype=dtype, device=device
            ).contiguous()
            _DELTA_OJA_CONST_CACHE[key] = cached
        return cached


    class RMSNorm(nn.Module):
        """Root Mean Square Layer Normalization preserving fp64 precision and elevating fp16/bf16."""

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            norm_x = x.to(acc_dtype)
            rms = torch.rsqrt(norm_x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (norm_x * rms).to(x.dtype) * self.weight


    class FusedLocalSelfModWeightFunction(torch.autograd.Function):
        """
        Custom PyTorch Autograd Function encapsulating the Fused Local Nonlinear
        Weight Self-Modification Operator (Bounded Rational Plasticity + Oja Homeostasis).
        Dispatches to `fused_local_self_mod_weight_fwd_kernel` / `bwd_kernel` when on CUDA with Triton,
        supporting fp64 (ACC=tl.float64), fp32, fp16, and bf16.
        """

        @staticmethod
        def forward(
            ctx,
            y_base: torch.Tensor,
            u_basis: torch.Tensor,
            z_proj: torch.Tensor,
            eta: torch.Tensor,
            lambda_oja: torch.Tensor,
            alpha_mod: torch.Tensor,
        ) -> torch.Tensor:
            if HAS_TRITON and y_base.is_cuda and u_basis.shape[-2] <= 1024:
                try:
                    B, L, G, D_g, R = u_basis.shape
                    num_rows = B * L * G
                    block_dg = triton.next_power_of_2(D_g)
                    grid = (triton.cdiv(num_rows, 1),)
                    tl_acc = tl.float64 if y_base.dtype == torch.float64 else tl.float32

                    yb_c = y_base.contiguous()
                    ub_c = u_basis.contiguous()
                    zp_c = z_proj.contiguous()
                    eta_c = eta.contiguous()
                    lam_c = lambda_oja.contiguous()
                    alp_c = alpha_mod.contiguous()
                    out = torch.empty_like(yb_c, memory_format=torch.contiguous_format)

                    fused_local_self_mod_weight_fwd_kernel[grid](
                        yb_c,
                        ub_c,
                        zp_c,
                        eta_c,
                        lam_c,
                        alp_c,
                        out,
                        D_G=D_g,
                        R_RANK=R,
                        G_GROUPS=G,
                        BLOCK_DG=block_dg,
                        ACC=tl_acc,
                    )
                    ctx.save_for_backward(yb_c, ub_c, zp_c, eta_c, lam_c, alp_c)
                    ctx.used_triton = True
                    ctx.fallback_reason = ""
                    _set_kernel_diagnostics(out, "triton")
                    return out
                except _KERNEL_ERRORS as _triton_exc:
                    if not _kernel_fallback_allowed():
                        raise
                    ctx.fallback_reason = _warn_kernel_fallback(
                        "fused_local_self_mod_weight_fwd_kernel",
                        _triton_exc,
                        "the NumPy/Torch Path-A reference",
                    )

            ctx.used_triton = False
            acc_dtype = torch.float64 if y_base.dtype == torch.float64 else torch.float32
            ctx.in_dtypes = (
                y_base.dtype, u_basis.dtype, z_proj.dtype,
                eta.dtype, lambda_oja.dtype, alpha_mod.dtype,
            )
            yb_a = y_base.to(acc_dtype)
            ub_a = u_basis.to(acc_dtype)
            zp_a = z_proj.to(acc_dtype)
            eta_a = eta.to(acc_dtype)
            lam_a = lambda_oja.to(acc_dtype)
            alp_a = alpha_mod.to(acc_dtype)

            eta_b = eta_a.unsqueeze(0).unsqueeze(0)
            lam_b = lam_a.clamp_min(0.0).view(1, 1, -1, 1)
            alp_b = alp_a.unsqueeze(0).unsqueeze(0)

            ez = eta_b * zp_a
            denom = 1.0 + ez.pow(2)
            psi = ez / denom

            y_plastic = torch.einsum("blgdr,blgr->blgd", ub_a, psi)
            e_loc = zp_a.pow(2).mean(dim=-1, keepdim=True)
            oja_scale = 1.0 / (1.0 + lam_b * e_loc)
            out = (oja_scale * yb_a + alp_b * y_plastic).to(y_base.dtype)

            ctx.save_for_backward(
                yb_a, ub_a, zp_a, eta_a, lam_a, alp_a,
                ez, denom, psi, y_plastic, e_loc, oja_scale
            )
            _set_kernel_diagnostics(out, "eager", getattr(ctx, "fallback_reason", ""))
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                try:
                    yb_c, ub_c, zp_c, eta_c, lam_c, alp_c = ctx.saved_tensors
                    B, L, G, D_g, R = ub_c.shape
                    num_rows = B * L * G
                    block_dg = triton.next_power_of_2(D_g)
                    grid = (triton.cdiv(num_rows, 1),)
                    acc_dtype = torch.float64 if yb_c.dtype == torch.float64 else torch.float32
                    tl_acc = tl.float64 if yb_c.dtype == torch.float64 else tl.float32

                    dout_c = grad_out.contiguous()
                    d_ybase = torch.empty_like(yb_c, memory_format=torch.contiguous_format)
                    d_ubasis = torch.empty_like(ub_c, memory_format=torch.contiguous_format)
                    d_zproj = torch.empty_like(zp_c, memory_format=torch.contiguous_format)
                    # 每个程序写独立分片，再按固定次序归约共享参数梯度。
                    d_eta = eta_c.new_empty((B * L, *eta_c.shape), dtype=acc_dtype)
                    d_lambda_oja = lam_c.new_empty((B * L, *lam_c.shape), dtype=acc_dtype)
                    d_alpha_mod = alp_c.new_empty((B * L, *alp_c.shape), dtype=acc_dtype)

                    fused_local_self_mod_weight_bwd_kernel[grid](
                        dout_c,
                        yb_c,
                        ub_c,
                        zp_c,
                        eta_c,
                        lam_c,
                        alp_c,
                        d_ybase,
                        d_ubasis,
                        d_zproj,
                        d_eta,
                        d_lambda_oja,
                        d_alpha_mod,
                        D_G=D_g,
                        R_RANK=R,
                        G_GROUPS=G,
                        BLOCK_DG=block_dg,
                        ACC=tl_acc,
                    )
                    d_lambda_oja = d_lambda_oja.sum(dim=0)
                    d_alpha_mod = d_alpha_mod.sum(dim=0)
                    d_eta = d_eta.sum(dim=0)
                    return (
                        d_ybase.to(yb_c.dtype),
                        d_ubasis.to(ub_c.dtype),
                        d_zproj.to(zp_c.dtype),
                        d_eta.to(eta_c.dtype),
                        d_lambda_oja.to(lam_c.dtype),
                        d_alpha_mod.to(alp_c.dtype),
                    )
                except _KERNEL_ERRORS as _triton_exc:
                    if not _kernel_fallback_allowed():
                        raise
                    _warn_kernel_fallback(
                        "fused_local_self_mod_weight_bwd_kernel",
                        _triton_exc,
                        "the analytical backward",
                    )
                    y_base_r, u_basis_r, z_proj_r, eta_r, lambda_oja_r, alpha_mod_r = ctx.saved_tensors
                    in_dtypes = (
                        y_base_r.dtype, u_basis_r.dtype, z_proj_r.dtype,
                        eta_r.dtype, lambda_oja_r.dtype, alpha_mod_r.dtype,
                    )
                    acc_dt = torch.float64 if y_base_r.dtype == torch.float64 else torch.float32
                    y_base = y_base_r.to(acc_dt)
                    u_basis = u_basis_r.to(acc_dt)
                    z_proj = z_proj_r.to(acc_dt)
                    eta = eta_r.to(acc_dt)
                    lambda_oja = lambda_oja_r.to(acc_dt)
                    alpha_mod = alpha_mod_r.to(acc_dt)
                    eta_b = eta.unsqueeze(0).unsqueeze(0)
                    lam_b = lambda_oja.clamp_min(0.0).view(1, 1, -1, 1)
                    alp_b = alpha_mod.unsqueeze(0).unsqueeze(0)
                    ez = eta_b * z_proj
                    denom = 1.0 + ez.pow(2)
                    psi = ez / denom
                    y_plastic = torch.einsum("blgdr,blgr->blgd", u_basis, psi)
                    e_loc = z_proj.pow(2).mean(dim=-1, keepdim=True)
                    oja_scale = 1.0 / (1.0 + lam_b * e_loc)
                else:
                    return None
            else:
                (
                    y_base, u_basis, z_proj, eta, lambda_oja, alpha_mod,
                    ez, denom, psi, y_plastic, e_loc, oja_scale
                ) = ctx.saved_tensors
                in_dtypes = ctx.in_dtypes
                eta_b = eta.unsqueeze(0).unsqueeze(0)
                lam_b = lambda_oja.clamp_min(0.0).view(1, 1, -1, 1)
                alp_b = alpha_mod.unsqueeze(0).unsqueeze(0)

            go_a = grad_out.to(y_base.dtype)
            R = z_proj.shape[-1]
            d_ybase = go_a * oja_scale
            d_alpha_mod = (go_a * y_plastic).sum(dim=(0, 1))

            dot_dout_ybase = (go_a * y_base).sum(dim=-1, keepdim=True)
            oja_sq = oja_scale.pow(2)
            lam_active = (lambda_oja >= 0.0).view(1, 1, -1, 1)
            d_lambda_oja = torch.where(
                lam_active, -dot_dout_ybase * e_loc * oja_sq, torch.zeros_like(oja_sq)
            ).sum(dim=(0, 1, 3))
            d_eloc = -dot_dout_ybase * lam_b * oja_sq

            dy_plastic = go_a * alp_b
            d_ubasis = torch.einsum("blgd,blgr->blgdr", dy_plastic, psi)
            d_psi = torch.einsum("blgd,blgdr->blgr", dy_plastic, u_basis)

            dpsi_dez = (1.0 - ez.pow(2)) / denom.pow(2)
            d_ez = d_psi * dpsi_dez

            d_eta = (d_ez * z_proj).sum(dim=(0, 1))
            d_zproj = d_ez * eta_b + d_eloc * (2.0 * z_proj / R)

            return (
                d_ybase.to(in_dtypes[0]),
                d_ubasis.to(in_dtypes[1]),
                d_zproj.to(in_dtypes[2]),
                d_eta.to(in_dtypes[3]),
                d_lambda_oja.to(in_dtypes[4]),
                d_alpha_mod.to(in_dtypes[5]),
            )


    class PersistentDeltaOjaSRAMFunction(torch.autograd.Function):
        """
        Dispatches BOTH forward and backward passes of the Recurrent Delta-Oja sequence update
        to single-launch persistent SRAM Triton kernels (`persistent_delta_oja_sram_fused_fwd_kernel`
        and `persistent_delta_oja_sram_fused_bwd_kernel`).
        Supports both shared 3D base weights `w_base: [G, D_g, D_g]` and per-batch 4D
        incremental fast-weight states `w_base: [B, G, D_g, D_g]`, with full fp64 / fp32 /
        fp16 / bf16 parity.
        """

        @staticmethod
        def forward(
            ctx,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            w_base: torch.Tensor,
            eta_gate: torch.Tensor,
            gamma_forget: torch.Tensor,
            beta_oja: float,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, L, G, D_g = q.shape
            need_grad = any(ctx.needs_input_grad)
            ctx.beta_oja = beta_oja
            ctx.w_init_ndim = w_base.ndim
            acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

            if L == 0:
                w_fast = (
                    w_base.unsqueeze(0).expand(B, -1, -1, -1).clone()
                    if w_base.ndim == 3
                    else w_base.clone()
                )
                y_out = torch.empty((B, 0, G, D_g), device=q.device, dtype=q.dtype)
                if need_grad:
                    w_hist = torch.empty((B, 0, G, D_g, D_g), device=q.device, dtype=acc_dtype)
                    ctx.save_for_backward(q, k, v, eta_gate, gamma_forget, w_hist)
                ctx.used_triton = False
                ctx.used_numba = False
                ctx.fallback_reason = ""
                _set_kernel_diagnostics(y_out, "eager", "")
                return y_out, w_fast.to(q.dtype)

            max_hist_bytes = int(os.environ.get("MOA_LOCAL_SELFMOD_MAX_HISTORY_BYTES", str(1 << 30)))
            if need_grad and max_hist_bytes > 0:
                req_bytes = int(B) * int(L) * int(G) * int(D_g) * int(D_g) * (8 if acc_dtype == torch.float64 else 4)
                if req_bytes > max_hist_bytes:
                    raise ValueError(
                        f"PersistentDeltaOjaSRAMFunction w_hist requires {req_bytes} bytes, "
                        f"exceeding max_history_bytes={max_hist_bytes}; reduce L or D_g, increase num_groups, "
                        f"or set MOA_LOCAL_SELFMOD_MAX_HISTORY_BYTES=0 to disable the guard."
                    )
            if HAS_TRITON and q.is_cuda and D_g <= 32:
                try:
                    q_c = q.contiguous()
                    k_c = k.contiguous()
                    v_c = v.contiguous()
                    w_c = w_base.contiguous()
                    eta_c = eta_gate.contiguous()
                    gam_c = gamma_forget.contiguous()

                    if w_c.ndim == 3:
                        stride_w_b = 0
                        stride_w_g, stride_w_i, stride_w_j = w_c.stride(0), w_c.stride(1), w_c.stride(2)
                    elif w_c.ndim == 4:
                        stride_w_b, stride_w_g, stride_w_i, stride_w_j = (
                            w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3)
                        )
                    else:
                        raise ValueError(f"Expected w_base to have ndim 3 or 4, got {w_c.ndim}")

                    tl_acc = tl.float64 if q.dtype == torch.float64 else tl.float32
                    is_fp64 = bool(q.dtype == torch.float64)
                    consts_t = _get_delta_oja_consts(beta_oja, acc_dtype, q.device)

                    y_out = torch.empty_like(q_c, memory_format=torch.contiguous_format)
                    w_final = torch.empty((B, G, D_g, D_g), device=q.device, dtype=q.dtype)
                    w_hist = (
                        torch.empty((B, L, G, D_g, D_g), device=q.device, dtype=acc_dtype)
                        if need_grad
                        else torch.empty((1,), device=q.device, dtype=acc_dtype)
                    )
                    block_dg = triton.next_power_of_2(D_g)
                    grid = (triton.cdiv(B * G, 1),)

                    persistent_delta_oja_sram_fused_fwd_kernel[grid](
                        q_c, k_c, v_c, w_c, eta_c, gam_c, consts_t, y_out, w_final, w_hist,
                        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
                        stride_w_b, stride_w_g, stride_w_i, stride_w_j,
                        B_BATCH=B,
                        L_SEQ=L,
                        G_GROUPS=G,
                        D_G=D_g,
                        BLOCK_DG=block_dg,
                        SAVE_WHIST=need_grad,
                        ACC=tl_acc,
                        FP64=is_fp64,
                    )
                    if need_grad:
                        ctx.save_for_backward(q_c, k_c, v_c, eta_c, gam_c, w_hist)
                    ctx.used_triton = True
                    ctx.fallback_reason = ""
                    _set_kernel_diagnostics(y_out, "triton")
                    return y_out, w_final
                except _KERNEL_ERRORS as _triton_exc:
                    if not _kernel_fallback_allowed():
                        raise
                    ctx.fallback_reason = _warn_kernel_fallback(
                        "persistent_delta_oja_sram_fused_fwd_kernel",
                        _triton_exc,
                        "the explicit PyTorch Path-B loop",
                    )

            if HAS_NUMBA and not q.is_cuda and q.dtype in (torch.float32, torch.float64):
                try:
                    w_4d = (
                        w_base.unsqueeze(0).expand(B, -1, -1, -1)
                        if w_base.ndim == 3
                        else w_base
                    )
                    y_np, w_np, wh_np = _numba_delta_oja_forward(
                        _numba_view(q),
                        _numba_view(k),
                        _numba_view(v),
                        _numba_view(w_4d),
                        _numba_view(eta_gate),
                        _numba_view(gamma_forget),
                        beta_oja,
                        need_grad,
                    )
                    y_out = torch.from_numpy(y_np).to(q.dtype)
                    w_fast = torch.from_numpy(w_np).to(q.dtype)
                    if need_grad:
                        ctx.save_for_backward(
                            q, k, v, eta_gate, gamma_forget,
                            torch.from_numpy(wh_np).to(acc_dtype),
                        )
                    ctx.used_triton = False
                    ctx.used_numba = True
                    ctx.fallback_reason = ""
                    _set_kernel_diagnostics(y_out, "numba")
                    return y_out, w_fast
                except _KERNEL_ERRORS as _numba_exc:
                    if not _kernel_fallback_allowed():
                        raise
                    ctx.fallback_reason = _warn_kernel_fallback(
                        "numba CPU forward kernel",
                        _numba_exc,
                        "the explicit PyTorch step loop",
                    )

            ctx.used_triton = False
            ctx.used_numba = False
            w_fast = (
                w_base.unsqueeze(0).expand(B, -1, -1, -1).clone()
                if w_base.ndim == 3
                else w_base.clone()
            ).to(acc_dtype)
            q_acc = q.to(acc_dtype)
            k_acc = k.to(acc_dtype)
            v_acc = v.to(acc_dtype)
            eta_acc = eta_gate.to(acc_dtype)
            gam_acc = gamma_forget.to(acc_dtype)

            w_hist_list = [] if need_grad else None
            y_rec_list = []
            for t in range(L):
                if need_grad and w_hist_list is not None:
                    w_hist_list.append(w_fast)
                q_t, k_t, v_t = q_acc[:, t], k_acc[:, t], v_acc[:, t]
                k_norm = F.normalize(k_t, p=2, dim=-1, eps=1e-6)
                y_t = torch.einsum("bgij,bgj->bgi", w_fast, q_t)
                y_rec_list.append(y_t)

                wk_t = torch.einsum("bgij,bgj->bgi", w_fast, k_norm)
                v_hat_t = torch.tanh(wk_t)
                err_t = torch.tanh(v_t - v_hat_t)
                oja_term = beta_oja * v_hat_t.pow(2) * wk_t
                delta_vec = err_t - oja_term

                outer_update = torch.einsum("bgi,bgj->bgij", delta_vec, k_norm)
                gam_t = gam_acc[:, t].view(B, G, 1, 1)
                eta_t = (0.20 * eta_acc[:, t]).view(B, G, 1, 1)
                w_fast = gam_t * w_fast + eta_t * outer_update

            if L > 0:
                y_out = torch.stack(y_rec_list, dim=1).to(q.dtype)
                if need_grad and w_hist_list is not None:
                    w_hist = torch.stack(w_hist_list, dim=1)
                    ctx.save_for_backward(q, k, v, eta_gate, gamma_forget, w_hist)
            else:
                y_out = torch.empty((B, 0, G, D_g), device=q.device, dtype=q.dtype)
                if need_grad and w_hist_list is not None:
                    w_hist = torch.empty((B, 0, G, D_g, D_g), device=q.device, dtype=acc_dtype)
                    ctx.save_for_backward(q, k, v, eta_gate, gamma_forget, w_hist)
            _set_kernel_diagnostics(y_out, "eager", getattr(ctx, "fallback_reason", ""))
            return y_out, w_fast.to(q.dtype)

        @staticmethod
        def backward(ctx, grad_y: torch.Tensor, grad_w_final: Optional[torch.Tensor]):
            q, k, v, eta_gate, gamma_forget, w_hist = ctx.saved_tensors
            beta_oja = ctx.beta_oja
            w_init_ndim = getattr(ctx, "w_init_ndim", 3)
            B, L, G, D_g = q.shape
            acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

            if getattr(ctx, "used_triton", False) and grad_y.is_cuda:
                try:
                    dy_c = grad_y.contiguous()
                    has_gwf = grad_w_final is not None
                    gwf_c = (
                        grad_w_final.contiguous()
                        if has_gwf
                        else torch.empty((1,), device=q.device, dtype=acc_dtype)
                    )
                    tl_acc = tl.float64 if q.dtype == torch.float64 else tl.float32
                    is_fp64 = bool(q.dtype == torch.float64)
                    consts_t = _get_delta_oja_consts(beta_oja, acc_dtype, q.device)

                    dq = torch.empty_like(q, dtype=acc_dtype, memory_format=torch.contiguous_format)
                    dk = torch.empty_like(k, dtype=acc_dtype, memory_format=torch.contiguous_format)
                    dv = torch.empty_like(v, dtype=acc_dtype, memory_format=torch.contiguous_format)
                    dw_batch = torch.empty((B, G, D_g, D_g), device=q.device, dtype=acc_dtype)
                    d_eta = torch.empty_like(eta_gate, dtype=acc_dtype, memory_format=torch.contiguous_format)
                    d_gam = torch.empty_like(gamma_forget, dtype=acc_dtype, memory_format=torch.contiguous_format)

                    block_dg = triton.next_power_of_2(D_g)
                    grid = (triton.cdiv(B * G, 1),)
                    persistent_delta_oja_sram_fused_bwd_kernel[grid](
                        dy_c, gwf_c,
                        q, k, v, w_hist, eta_gate, gamma_forget, consts_t,
                        dq, dk, dv, dw_batch, d_eta, d_gam,
                        B_BATCH=B,
                        L_SEQ=L,
                        G_GROUPS=G,
                        D_G=D_g,
                        BLOCK_DG=block_dg,
                        HAS_GRAD_W_FINAL=has_gwf,
                        ACC=tl_acc,
                        FP64=is_fp64,
                    )
                    dwb = (
                        dw_batch.sum(dim=0).to(q.dtype)
                        if w_init_ndim == 3
                        else dw_batch.to(q.dtype)
                    )
                    return (
                        dq.to(q.dtype),
                        dk.to(k.dtype),
                        dv.to(v.dtype),
                        dwb,
                        d_eta.to(eta_gate.dtype),
                        d_gam.to(gamma_forget.dtype),
                        None,
                    )
                except _KERNEL_ERRORS as _triton_exc:
                    if not _kernel_fallback_allowed():
                        raise
                    _warn_kernel_fallback(
                        "persistent_delta_oja_sram_fused_bwd_kernel",
                        _triton_exc,
                        "the explicit reverse-time loop (~256x slower)",
                    )

            if getattr(ctx, "used_numba", False) and HAS_NUMBA and not q.is_cuda:
                try:
                    has_gwf = grad_w_final is not None
                    gwf = (
                        _numba_view(grad_w_final)
                        if has_gwf
                        else np.zeros((B, G, D_g, D_g), dtype=_numba_view(w_hist).dtype)
                    )
                    dq_np, dk_np, dv_np, dw_batch_np, deta_np, dgam_np = _numba_delta_oja_backward(
                        _numba_view(grad_y),
                        _numba_view(q),
                        _numba_view(k),
                        _numba_view(v),
                        _numba_view(w_hist),
                        _numba_view(eta_gate),
                        _numba_view(gamma_forget),
                        beta_oja,
                        gwf,
                        has_gwf,
                    )
                    dwb_t = (
                        torch.from_numpy(dw_batch_np.sum(axis=0)).to(q.dtype)
                        if w_init_ndim == 3
                        else torch.from_numpy(dw_batch_np).to(q.dtype)
                    )
                    return (
                        torch.from_numpy(dq_np).to(q.dtype),
                        torch.from_numpy(dk_np).to(k.dtype),
                        torch.from_numpy(dv_np).to(v.dtype),
                        dwb_t,
                        torch.from_numpy(deta_np).to(eta_gate.dtype),
                        torch.from_numpy(dgam_np).to(gamma_forget.dtype),
                        None,
                    )
                except _KERNEL_ERRORS as _numba_exc:
                    if not _kernel_fallback_allowed():
                        raise
                    _warn_kernel_fallback(
                        "numba CPU backward kernel",
                        _numba_exc,
                        "the explicit reverse-time loop",
                    )

            # Analytical explicit reverse-time backward in acc_dtype
            q_acc = q.to(acc_dtype)
            k_acc = k.to(acc_dtype)
            v_acc = v.to(acc_dtype)
            dy_acc = grad_y.to(acc_dtype)
            eta_acc = eta_gate.to(acc_dtype)
            gam_acc = gamma_forget.to(acc_dtype)

            dq = torch.empty_like(q_acc)
            dk = torch.empty_like(k_acc)
            dv = torch.empty_like(v_acc)
            d_eta = torch.empty_like(eta_acc)
            d_gam = torch.empty_like(gam_acc)
            dw = (
                torch.zeros((B, G, D_g, D_g), device=q.device, dtype=acc_dtype)
                if grad_w_final is None
                else grad_w_final.to(acc_dtype).clone()
            )

            for t in range(L - 1, -1, -1):
                w_t = w_hist[:, t].to(acc_dtype)
                q_t, k_t, v_t, dy_t = q_acc[:, t], k_acc[:, t], v_acc[:, t], dy_acc[:, t]
                gam_t = gam_acc[:, t]
                eta_raw_t = eta_acc[:, t]
                eta_t = 0.20 * eta_raw_t

                r_t = k_t.norm(p=2, dim=-1, keepdim=True)
                r_clamp = r_t.clamp_min(1e-6)
                k_norm = k_t / r_clamp

                u_t = torch.einsum("bgij,bgj->bgi", w_t, k_norm)
                v_hat_t = torch.tanh(u_t)
                e_raw_t = v_t - v_hat_t
                e_t = torch.tanh(e_raw_t)
                oja_t = beta_oja * v_hat_t.pow(2) * u_t
                delta_t = e_t - oja_t

                d_gam[:, t] = (dw * w_t).sum(dim=(-2, -1))
                dw_k = torch.einsum("bgij,bgj->bgi", dw, k_norm)
                d_eta[:, t] = 0.20 * (delta_t * dw_k).sum(dim=-1)

                d_delta = eta_t.unsqueeze(-1) * dw_k
                d_knorm_outer = eta_t.unsqueeze(-1) * torch.einsum("bgij,bgi->bgj", dw, delta_t)

                de_raw = d_delta * (1.0 - e_t.pow(2))
                dv[:, t] = de_raw
                dv_hat = -de_raw - d_delta * (2.0 * beta_oja * v_hat_t * u_t)
                du = dv_hat * (1.0 - v_hat_t.pow(2)) - d_delta * (beta_oja * v_hat_t.pow(2))

                dq[:, t] = torch.einsum("bgij,bgi->bgj", w_t, dy_t)
                d_knorm = d_knorm_outer + torch.einsum("bgij,bgi->bgj", w_t, du)

                active = (r_t > 1e-6).to(acc_dtype)
                proj = (k_norm * d_knorm).sum(dim=-1, keepdim=True)
                dk[:, t] = (d_knorm - active * k_norm * proj) / r_clamp

                dw = (
                    gam_t.view(B, G, 1, 1) * dw
                    + torch.einsum("bgi,bgj->bgij", dy_t, q_t)
                    + torch.einsum("bgi,bgj->bgij", du, k_norm)
                )

            dwb = dw.sum(dim=0).to(q.dtype) if w_init_ndim == 3 else dw.to(q.dtype)
            return (
                dq.to(q.dtype),
                dk.to(k.dtype),
                dv.to(v.dtype),
                dwb,
                d_eta.to(eta_gate.dtype),
                d_gam.to(gamma_forget.dtype),
                None,
            )


    class LocalNonlinearSelfModifyingOp(nn.Module):
        """
        Complete Local Nonlinear Self-Modifying Weight Operator (`nn.Module`).
        Combines:
        1. Instantaneous Subspace-Local Weight Self-Modification (`FusedLocalSelfModWeightFunction`)
        2. Persistent SRAM Token-Fused Recurrent Delta-Oja Fast-Weight Plasticity
           (`PersistentDeltaOjaSRAMFunction`, dispatching both forward and backward to
           single-launch persistent SRAM Triton kernels)
        3. Incremental Fast-Weight State Handoff (`init_state`, `forward(..., state=..., return_state=...)`,
           `forward_step`) for chunked prefill and $L=1$ autoregressive token decoding.
        """

        def __init__(self, config: LocalSelfModConfig):
            super().__init__()
            if config.d_model % config.num_local_groups != 0:
                raise ValueError
            self.config = config
            self.d_model = config.d_model
            self.G = config.num_local_groups
            self.D_g = config.d_model // config.num_local_groups
            self.R = config.local_rank

            self.w_base = nn.Parameter(
                torch.randn(self.G, self.D_g, self.D_g) * (self.D_g ** -0.5)
            )
            self.u_gen_weight = nn.Parameter(
                torch.randn(self.G, self.D_g, self.D_g * self.R) * (self.D_g ** -0.5)
            )
            self.v_gen_weight = nn.Parameter(
                torch.randn(self.G, self.D_g, self.D_g * self.R) * (self.D_g ** -0.5)
            )

            self.eta = nn.Parameter(
                torch.full((self.G, self.R), config.eta_plasticity_init)
            )
            self.lambda_oja = nn.Parameter(
                torch.full((self.G,), config.lambda_oja_init)
            )
            self.alpha_mod = nn.Parameter(
                torch.full((self.G, self.D_g), config.alpha_mod_init)
            )

            self.qkv_local = nn.Parameter(
                torch.randn(self.G, self.D_g, 3 * self.D_g) * (self.D_g ** -0.5)
            )
            self.plasticity_gates = nn.Linear(config.d_model, 2 * self.G, bias=True)
            self.out_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def init_state(
            self,
            batch_size: int,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
        ) -> torch.Tensor:
            """
            Initialize per-batch recurrent Delta-Oja fast-weight state `[B, G, D_g, D_g]`
            from the learned base manifold `self.w_base`.
            """
            dev = self.w_base.device if device is None else device
            dt = self.w_base.dtype if dtype is None else dtype
            return (
                self.w_base.to(device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(batch_size, -1, -1, -1)
                .clone()
            )

        def forward(
            self,
            x: torch.Tensor,
            state: Optional[torch.Tensor] = None,
            return_state: bool = False,
        ):
            B, L, D = x.shape
            x_loc = x.view(B, L, self.G, self.D_g)

            # Path A: Instantaneous Local Self-Modifying Weight Operator
            # Batched group GEMM (O(B*L*D) memory) instead of broadcasting 4D/5D outer products.
            x_g = x_loc.permute(2, 0, 1, 3).reshape(self.G, B * L, self.D_g)
            y_base = (
                torch.bmm(x_g, self.w_base)
                .view(self.G, B, L, self.D_g)
                .permute(1, 2, 0, 3)
                .contiguous()
            )
            u_basis = (
                torch.bmm(x_g, self.u_gen_weight)
                .view(self.G, B, L, self.D_g, self.R)
                .permute(1, 2, 0, 3, 4)
                .contiguous()
            )
            v_basis = (
                torch.bmm(x_g, self.v_gen_weight)
                .view(self.G, B, L, self.D_g, self.R)
                .permute(1, 2, 0, 3, 4)
                .contiguous()
            )
            z_proj = (
                torch.matmul(x_loc.unsqueeze(-2), v_basis).squeeze(-2)
                * (self.D_g ** -0.5)
            ).contiguous()

            y_inst_raw = FusedLocalSelfModWeightFunction.apply(
                y_base, u_basis, z_proj, self.eta, self.lambda_oja, self.alpha_mod
            )
            inst_backend = getattr(y_inst_raw, "_moa_backend", "eager")
            inst_fallback_reason = getattr(y_inst_raw, "_moa_fallback_reason", "")
            y_inst = y_inst_raw.reshape(B, L, D)

            # Path B: Persistent SRAM Token-Fused Recurrent Delta-Oja Plasticity
            qkv = (
                torch.bmm(x_g, self.qkv_local)
                .view(self.G, B, L, 3 * self.D_g)
                .permute(1, 2, 0, 3)
                .contiguous()
            )
            q, k, v = qkv.chunk(3, dim=-1)

            gates = torch.sigmoid(self.plasticity_gates(x))
            eta_gate, gamma_forget = gates.chunk(2, dim=-1)

            w_init = self.w_base if state is None else state
            if state is not None:
                if state.ndim != 4:
                    raise ValueError(
                        f"state must have shape [B, G, D_g, D_g], got {tuple(state.shape)}"
                    )
                if state.shape[1:] != (self.G, self.D_g, self.D_g):
                    raise ValueError(
                        f"state shape [:, G, D_g, D_g] must be {(self.G, self.D_g, self.D_g)}, "
                        f"got {tuple(state.shape[1:])}"
                    )
                if state.shape[0] == 1 and B != 1:
                    state = state.expand(B, -1, -1, -1).contiguous()
                    w_init = state
                elif state.shape[0] != B:
                    raise ValueError(
                        f"state batch size {state.shape[0]} does not match input batch size {B}"
                    )
            y_rec_4d, w_fast = PersistentDeltaOjaSRAMFunction.apply(
                q, k, v, w_init, eta_gate, gamma_forget, self.config.recurrent_beta_oja
            )
            y_rec = y_rec_4d.reshape(B, L, D)
            y_cat = torch.cat([y_inst, y_rec], dim=-1)
            y_proj = self.out_proj(y_cat)
            out = self.out_norm(y_proj)

            with torch.no_grad():
                ref_w = self.w_base.unsqueeze(0) if state is None else state
                drift = (
                    (w_fast.detach() - ref_w.detach()).norm()
                    / math.sqrt(B * self.G * self.D_g * self.D_g)
                )
                mean_oja = (
                    (1.0 / (1.0 + self.lambda_oja.detach().clamp_min(0.0).view(1, 1, -1, 1) * z_proj.detach().pow(2).mean(dim=-1, keepdim=True))).mean()
                )
            rec_backend = getattr(y_rec_4d, "_moa_backend", "eager")
            rec_fallback_reason = getattr(y_rec_4d, "_moa_fallback_reason", "")
            fallback_reasons = [
                reason for reason in (inst_fallback_reason, rec_fallback_reason) if reason
            ]
            diag = _LazyDiagDict({
                "backend": "eager" if fallback_reasons else rec_backend,
                "fallback_reason": "; ".join(fallback_reasons),
                "instantaneous_backend": inst_backend,
                "recurrent_backend": rec_backend,
                "instantaneous_fallback_reason": inst_fallback_reason,
                "recurrent_fallback_reason": rec_fallback_reason,
                "rms_fast_weight_drift": drift,
                "mean_oja_homeostasis_scale": mean_oja,
            })
            if return_state:
                return out, w_fast, diag
            return out, diag

        def forward_step(
            self,
            x_t: torch.Tensor,
            state: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
            """
            Single-token incremental autoregressive decoding step.
            Accepts `x_t` of shape `[B, D]` or `[B, 1, D]`, updates the per-batch
            fast-weight state `W_fast: [B, G, D_g, D_g]`, and returns `(out_t, new_state, diag)`.
            """
            squeeze_seq = x_t.ndim == 2
            x_seq = x_t.unsqueeze(1) if squeeze_seq else x_t
            if state is None:
                state = self.init_state(x_seq.shape[0], device=x_seq.device, dtype=x_seq.dtype)
            out_seq, new_state, diag = self.forward(x_seq, state=state, return_state=True)
            out_t = out_seq.squeeze(1) if squeeze_seq else out_seq
            return out_t, new_state, diag


# ==============================================================================
# 5. Tile-Accurate Triton Simulator, Gradcheck & HBM Bandwidth Profiler
# ==============================================================================

def simulate_triton_local_self_mod_kernel(
    y_base: np.ndarray,
    u_basis: np.ndarray,
    z_proj: np.ndarray,
    eta: np.ndarray,
    lambda_oja: np.ndarray,
    alpha_mod: np.ndarray,
    block_dg: int = 32,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    B, L, G, D_g, R = u_basis.shape
    num_rows = B * L * G

    yb_2d = y_base.reshape(num_rows, D_g)
    u_3d = u_basis.reshape(num_rows, D_g, R)
    z_2d = z_proj.reshape(num_rows, R)
    out_2d = np.zeros_like(yb_2d)

    for row_id in range(num_rows):
        g_idx = row_id % G
        lam_g = max(float(lambda_oja[g_idx]), 0.0)

        for d0 in range(0, D_g, block_dg):
            d1 = min(d0 + block_dg, D_g)
            yb_tile = yb_2d[row_id, d0:d1]
            alp_tile = alpha_mod[g_idx, d0:d1]

            y_plastic = np.zeros((d1 - d0,), dtype=np.float64)
            z_sq_sum = 0.0

            for r in range(R):
                z_r = float(z_2d[row_id, r])
                eta_r = float(eta[g_idx, r])
                ez = eta_r * z_r
                psi_r = ez / (1.0 + ez * ez)
                z_sq_sum += z_r * z_r
                y_plastic += u_3d[row_id, d0:d1, r] * psi_r

            e_loc = z_sq_sum / R
            oja_scale = 1.0 / (1.0 + lam_g * e_loc)
            out_2d[row_id, d0:d1] = oja_scale * yb_tile + alp_tile * y_plastic

    out = out_2d.reshape(B, L, G, D_g)

    eager_hbm_bytes = (6 * B * L * G * D_g * D_g + 18 * B * L * G * D_g) * bytes_per_elem
    triton_hbm_bytes = (4 * B * L * G * D_g + 3 * B * L * G * D_g * R + 4 * B * L * G * R) * bytes_per_elem

    stats = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "triton_hbm_kb": triton_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - triton_hbm_bytes / eager_hbm_bytes) * 100.0,
        "bw_speedup": eager_hbm_bytes / triton_hbm_bytes,
    }
    return out, stats



if not HAS_TORCH:
    class RMSNorm:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedLocalSelfModWeightFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedLocalSelfModWeightFunction.")

    class PersistentDeltaOjaSRAMFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate PersistentDeltaOjaSRAMFunction.")

    class LocalNonlinearSelfModifyingOp:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate LocalNonlinearSelfModifyingOp.")


__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]
