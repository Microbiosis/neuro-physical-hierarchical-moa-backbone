"""
System-Level MoA (Mixture-of-Agents / Mixture-of-Architectures / Mixture-of-Attention)
Underlying Neural Operator Library (`moa_operators.py`) — Pure Vision-Language
Cross-Modal Spatial-Semantic Fusion Edition.

Core Architecture & Audit-Hardened Guarantees:
1. Genuine 2D Spatial Grid + 1D Sequence Depthwise Convolution (`V_vis`, `T_txt`):
   - `CrossModalVisionLanguageFusionSubOp` uses configurable `spatial_conv_kernel`
     from `MoAOperatorConfig` (default 5) and applies a true 2D Depthwise Spatial
     Convolution (`nn.Conv2d(..., kernel_size=k, padding=k//2, groups=d_model)`) over the
     2D visual patch grid `(H_grid, W_grid)` alongside 1D token neighborhood mixing.
2. Low-Rank Cross-Modal Latent Anchor Co-Attention (`O(L * R_anchor * D)`):
   - Bridges visual patches and text tokens globally with ZERO distance attenuation
     via `R_anchor` shared cross-modal latent bottlenecks.
3. Fused Hadamard-Bilinear Cross-Modal Gated Synthesis (`FusedCrossModalBilinearGateFunction`):
   - Dispatches directly to **this module's own private** `@triton.jit`
     `_moa_vl_bilinear_fwd_kernel` and the 6-output `_moa_vl_bilinear_bwd_kernel`
     (outputs: GradVVis, GradTTxt, GradCAlign, GradAlphaVis, GradAlphaTxt, GradBetaBilin)
     when on CUDA with Triton; falls back to the NumPy analytical path otherwise.
   - Note: `moa_triton_kernels.py` separately publishes *simulation-verified* kernels
     (`fused_cross_modal_vl_bilinear_fwd/bwd_kernel`) plus `TritonTileSimulator` and
     `KernelOptimizationReport`. That module is verification tooling, not a runtime
     dependency of this one — the two never import each other, which keeps both at
     zero sibling imports.
4. Tie-Aware Symmetric Sparse Top-K Router & `top_k <= N` Safety:
   - Clamps `k_eff = min(max(int(top_k), 1), N)` so `top_k > N` never raises `ValueError`.
   - Resolves tied router logits symmetrically (`selection_mask = strict_mask + tie_mask * (rem_k / num_tie)`),
     guaranteeing uniform `f_i = [K/N, ..., K/N]` on all-zero or tied proposals (zero tie-break bias!).
5. Full `MoAOperatorConfig` Active Wiring:
   - Every field in `MoAOperatorConfig` (`proposer_mode`, `spatial_conv_kernel`, `conv_kernel_size`,
     `num_refinement_steps`, `share_refinement_weights`, `enable_adaptive_halting`,
     `halting_threshold`, `dropout`) is actively wired and verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple
import math
import os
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


# ==============================================================================
# 1. Unified Operator Configuration
# ==============================================================================

def _validate_d_model_n_heads(d_model: int, n_heads: int) -> None:
    if d_model <= 0 or n_heads <= 0:
        raise ValueError(
            f"d_model ({d_model}) and n_heads ({n_heads}) must be positive"
        )
    if d_model % n_heads != 0:
        raise ValueError(
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )


@dataclass
class MoAOperatorConfig:
    """Configuration for Vision-Language Optimized System-to-Operator MoA modules."""
    d_model: int = 256
    n_heads: int = 8
    num_proposers: int = 4
    top_k_proposers: int = 2
    d_ffn: int = 512
    num_cross_modal_anchors: int = 16     # R_anchor: global vision-text latent anchors
    alpha_vis_init: float = 0.80          # Visual stream gating sensitivity
    alpha_txt_init: float = 0.80          # Textual stream gating sensitivity
    beta_bilinear_init: float = 0.65      # Cross-modal Hadamard-bilinear interaction gain
    lam_cm_norm: float = 0.35             # Cross-modal bilinear energy stabilization factor
    spatial_conv_kernel: int = 5          # Configurable 2D spatial patch conv kernel size
    conv_kernel_size: int = 4             # Configurable 1D depthwise conv branch kernel size
    proposer_mode: Literal["homogeneous", "heterogeneous"] = "heterogeneous"
    aggregator_mode: Literal["cross_attention", "sparse_router", "low_rank_concat"] = "cross_attention"
    num_refinement_steps: int = 2
    share_refinement_weights: bool = False
    enable_adaptive_halting: bool = True
    halting_threshold: float = 0.90
    aux_loss_weight: float = 0.01
    z_loss_weight: float = 0.001
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    sliding_window_size: int = 8
    num_sink_tokens: int = 2
    dilation_stride: int = 2

    def __post_init__(self) -> None:
        _validate_d_model_n_heads(self.d_model, self.n_heads)
        if self.proposer_mode not in ("homogeneous", "heterogeneous"):
            raise ValueError(
                f"proposer_mode must be 'homogeneous' or 'heterogeneous', got {self.proposer_mode!r}"
            )
        if self.aggregator_mode not in ("cross_attention", "sparse_router", "low_rank_concat"):
            raise ValueError(
                "aggregator_mode must be 'cross_attention', 'sparse_router' or "
                f"'low_rank_concat', got {self.aggregator_mode!r}"
            )
        if self.spatial_conv_kernel <= 0:
            raise ValueError("spatial_conv_kernel must be positive")
        if self.conv_kernel_size <= 0:
            raise ValueError("conv_kernel_size must be positive")
        if self.sliding_window_size <= 0:
            raise ValueError("sliding_window_size must be positive")
        if self.num_sink_tokens < 0:
            raise ValueError("num_sink_tokens must be non-negative")
        if self.dilation_stride <= 0:
            raise ValueError("dilation_stride must be positive")


# ==============================================================================
# 1B. Standalone Fused Triton Kernels (@triton.jit)
# ==============================================================================

if HAS_TRITON:

    _MOA_OP_CONST_CACHE: Dict[Tuple[float, str, str], torch.Tensor] = {}

    def _get_moa_op_const(
        val: float, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        key = (float(val), str(dtype), str(device))
        cached = _MOA_OP_CONST_CACHE.get(key)
        if cached is None:
            cached = torch.tensor([float(val)], dtype=dtype, device=device).contiguous()
            _MOA_OP_CONST_CACHE[key] = cached
        return cached

    @triton.jit
    def _moa_vl_bilinear_fwd_kernel(
        VVis_ptr, TTxt_ptr, CAlign_ptr,
        AlphaVis_ptr, AlphaTxt_ptr, BetaBilin_ptr, Lam_ptr, Out_ptr,
        stride_row, D_MODEL: tl.constexpr, BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        row_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D_MODEL
        off = row_id * stride_row + cols

        lam_norm = tl.load(Lam_ptr).to(ACC)
        v_vis = tl.load(VVis_ptr + off, mask=mask, other=0.0).to(ACC)
        t_txt = tl.load(TTxt_ptr + off, mask=mask, other=0.0).to(ACC)
        c_align = tl.load(CAlign_ptr + off, mask=mask, other=0.0).to(ACC)

        a_vis = tl.load(AlphaVis_ptr + cols, mask=mask, other=0.0).to(ACC)
        a_txt = tl.load(AlphaTxt_ptr + cols, mask=mask, other=0.0).to(ACC)
        b_bilin = tl.load(BetaBilin_ptr + cols, mask=mask, other=0.0).to(ACC)

        logit = a_vis * v_vis + a_txt * t_txt
        if FP64:
            g_cm = 1.0 / (1.0 + tld.exp(-logit))
        else:
            g_cm = tl.sigmoid(logit)
        y_interp = g_cm * v_vis + (1.0 - g_cm) * t_txt
        inv_norm = 1.0 / tl.sqrt(1.0 + lam_norm * (v_vis * v_vis + t_txt * t_txt))
        out = y_interp + b_bilin * (v_vis * t_txt + c_align) * inv_norm
        tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _moa_vl_bilinear_bwd_kernel(
        GradOut_ptr, VVis_ptr, TTxt_ptr, CAlign_ptr,
        AlphaVis_ptr, AlphaTxt_ptr, BetaBilin_ptr, Lam_ptr,
        GradVVis_ptr, GradTTxt_ptr, GradCAlign_ptr,
        GradAlphaVis_ptr, GradAlphaTxt_ptr, GradBetaBilin_ptr,
        stride_row, D_MODEL: tl.constexpr, BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        row_id = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D_MODEL
        off = row_id * stride_row + cols

        lam_norm = tl.load(Lam_ptr).to(ACC)
        dout = tl.load(GradOut_ptr + off, mask=mask, other=0.0).to(ACC)
        v_vis = tl.load(VVis_ptr + off, mask=mask, other=0.0).to(ACC)
        t_txt = tl.load(TTxt_ptr + off, mask=mask, other=0.0).to(ACC)
        c_align = tl.load(CAlign_ptr + off, mask=mask, other=0.0).to(ACC)

        a_vis = tl.load(AlphaVis_ptr + cols, mask=mask, other=0.0).to(ACC)
        a_txt = tl.load(AlphaTxt_ptr + cols, mask=mask, other=0.0).to(ACC)
        b_bilin = tl.load(BetaBilin_ptr + cols, mask=mask, other=0.0).to(ACC)

        logit = a_vis * v_vis + a_txt * t_txt
        if FP64:
            g_cm = 1.0 / (1.0 + tld.exp(-logit))
        else:
            g_cm = tl.sigmoid(logit)
        one_m_g = 1.0 - g_cm

        norm_arg = 1.0 + lam_norm * (v_vis * v_vis + t_txt * t_txt)
        inv_norm = 1.0 / tl.sqrt(norm_arg)
        b_num = v_vis * t_txt + c_align
        b_unit = b_num * inv_norm

        d_bunit = dout * b_bilin
        d_bnum = d_bunit * inv_norm
        d_normarg = d_bunit * b_num * (-0.5 * inv_norm / norm_arg)
        d_glogit = dout * (v_vis - t_txt) * g_cm * one_m_g

        dv_vis = dout * g_cm + d_glogit * a_vis + d_bnum * t_txt + d_normarg * (2.0 * lam_norm * v_vis)
        dt_txt = dout * one_m_g + d_glogit * a_txt + d_bnum * v_vis + d_normarg * (2.0 * lam_norm * t_txt)

        tl.store(GradVVis_ptr + off, dv_vis.to(GradVVis_ptr.dtype.element_ty), mask=mask)
        tl.store(GradTTxt_ptr + off, dt_txt.to(GradTTxt_ptr.dtype.element_ty), mask=mask)
        tl.store(GradCAlign_ptr + off, d_bnum.to(GradCAlign_ptr.dtype.element_ty), mask=mask)
        tl.store(
            GradAlphaVis_ptr + off,
            (d_glogit * v_vis).to(GradAlphaVis_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            GradAlphaTxt_ptr + off,
            (d_glogit * t_txt).to(GradAlphaTxt_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            GradBetaBilin_ptr + off,
            (dout * b_unit).to(GradBetaBilin_ptr.dtype.element_ty),
            mask=mask,
        )

    def _moa_attn_block_cfg(
        dtype: "torch.dtype",
        block_dh: int,
        l_q: int,
        backward: bool = False,
    ) -> Tuple[int, int, int, int]:
        """Select (BM, BN, num_stages, num_warps) respecting SM shared-memory limits."""
        if dtype == torch.float64:
            if block_dh >= 128:
                return (16, 16, 1, 4)
            if (not backward) and l_q <= 16:
                return (16, 32, 2, 4)
            return (32, 32, 2, 4)
        if block_dh >= 256:
            if dtype in (torch.float16, torch.bfloat16):
                return (32, 32, 1, 4)
            return (32, 16, 1, 4)
        if block_dh >= 128:
            if dtype in (torch.float16, torch.bfloat16):
                if (not backward) and l_q <= 16:
                    return (16, 64, 2, 4)
                return (64, 32, 2, 4)
            if (not backward) and l_q <= 16:
                return (16, 32, 2, 4)
            return (32, 32, 2, 8) if backward else (32, 32, 2, 4)
        if dtype in (torch.float16, torch.bfloat16):
            if (not backward) and l_q <= 16:
                return (16, 64, 2, 4)
            return (64, 64, 2, 4) if backward else (64, 64, 3, 4)
        if (not backward) and l_q <= 16:
            return (16, 64, 2, 4)
        return (64, 32, 2, 8) if backward else (64, 64, 2, 8)

    @triton.jit(
        do_not_specialize=[
            "POS_OFFSET", "N_HEADS", "L_Q", "L_K", "WINDOW_SIZE", "NUM_SINKS"
        ]
    )
    def _moa_heterogeneous_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, Scale_ptr, Out_ptr, Lse_ptr,
        POS_OFFSET,
        N_HEADS,
        L_Q,
        L_K,
        WINDOW_SIZE,
        NUM_SINKS,
        BatchOffsets,
        D_HEAD: tl.constexpr,
        DILATION: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        IEEE: tl.constexpr = False,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Tiled FlashAttention-2 forward kernel with online softmax and true
        block-sparse interval skipping for all 4 MoA head patterns:
          0: Local Sliding Window      ([max(0, q_lo - W + 1), k_hi))
          1: Sink + Sliding Window     ([0, sink_hi) U [win_lo, k_hi), skipping middle gap)
          2: Dilated Sliding Window    ([max(0, q_lo - W*D + 1), k_hi))
          3: Full Causal               ([0, k_hi))
        """
        pid_m = tl.program_id(0)
        bh_idx = tl.program_id(1)
        if BatchOffsets is not None:
            POS_OFFSET = tl.load(BatchOffsets + bh_idx // N_HEADS)
        h_idx = bh_idx % N_HEADS
        pattern = h_idx % 4

        m_start = pid_m * BM
        offs_m = m_start + tl.arange(0, BM)
        offs_n_base = tl.arange(0, BN)
        offs_d = tl.arange(0, BLOCK_DH)
        row_ok = offs_m < L_Q
        d_ok = offs_d < D_HEAD
        q_pos = POS_OFFSET + offs_m

        scale = tl.load(Scale_ptr).to(ACC)
        q_off = (bh_idx * L_Q + offs_m[:, None]) * D_HEAD + offs_d[None, :]
        q = tl.load(Q_ptr + q_off, mask=row_ok[:, None] & d_ok[None, :], other=0.0)

        neg_inf = tl.full((), -1.0e30, dtype=ACC)
        m_i = tl.full([BM], -1.0e30, dtype=ACC)
        l_i = tl.zeros([BM], dtype=ACC)
        acc = tl.zeros([BM, BLOCK_DH], dtype=ACC)

        k_base = K_ptr + (bh_idx * L_K) * D_HEAD
        v_base = V_ptr + (bh_idx * L_K) * D_HEAD

        q_lo = POS_OFFSET + m_start
        q_hi = POS_OFFSET + tl.minimum(m_start + BM - 1, L_Q - 1)
        seg2_hi = tl.maximum(0, tl.minimum(L_K, q_hi + 1))

        win_lo = tl.maximum(0, q_lo - WINDOW_SIZE + 1)
        dil_lo = tl.maximum(0, q_lo - WINDOW_SIZE * DILATION + 1)
        sink_hi = tl.maximum(0, tl.minimum(seg2_hi, NUM_SINKS))
        sink_aligned = ((sink_hi + BN - 1) // BN) * BN
        use_split = (pattern == 1) & (sink_hi > 0) & (win_lo > sink_aligned)

        seg1_hi = tl.where(use_split, sink_hi, 0)
        p1_seg2_lo = tl.where(use_split, win_lo, tl.where(sink_hi > 0, 0, win_lo))
        seg2_lo = tl.where(
            pattern == 0,
            win_lo,
            tl.where(
                pattern == 1,
                p1_seg2_lo,
                tl.where(pattern == 2, dil_lo, 0),
            ),
        )

        # Segment 1: Disjoint Attention Sink prefix [0, seg1_hi) for Pattern 1
        for start_n in range(0, seg1_hi, BN):
            n_idx = start_n + offs_n_base
            n_ok = n_idx < seg1_hi
            kv_off = n_idx[:, None] * D_HEAD + offs_d[None, :]
            k = tl.load(k_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk.to(ACC) * scale
            active = row_ok[:, None] & n_ok[None, :] & (n_idx[None, :] <= q_pos[:, None])
            qk_m = tl.where(active, qk, neg_inf)
            m_ij = tl.max(qk_m, 1)
            m_new = tl.maximum(m_i, m_ij)
            if FP64:
                alpha = tld.exp(m_i - m_new)
                p = tl.where(active, tld.exp(tl.where(active, qk - m_new[:, None], neg_inf)), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(active, tl.exp(tl.where(active, qk - m_new[:, None], neg_inf)), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            if IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_new

        # Segment 2: Active window / dilated / causal interval [seg2_lo, seg2_hi)
        for start_n in range(seg2_lo, seg2_hi, BN):
            n_idx = start_n + offs_n_base
            n_ok = n_idx < seg2_hi
            kv_off = n_idx[:, None] * D_HEAD + offs_d[None, :]
            k = tl.load(k_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk.to(ACC) * scale
            diff = q_pos[:, None] - n_idx[None, :]
            if pattern == 0:
                pat_ok = diff < WINDOW_SIZE
            elif pattern == 1:
                pat_ok = (n_idx[None, :] < NUM_SINKS) | (diff < WINDOW_SIZE)
            elif pattern == 2:
                pat_ok = ((diff % DILATION) == 0) & (diff < WINDOW_SIZE * DILATION)
            else:
                pat_ok = diff >= 0
            active = row_ok[:, None] & n_ok[None, :] & (diff >= 0) & pat_ok
            qk_m = tl.where(active, qk, neg_inf)
            m_ij = tl.max(qk_m, 1)
            m_new = tl.maximum(m_i, m_ij)
            if FP64:
                alpha = tld.exp(m_i - m_new)
                p = tl.where(active, tld.exp(tl.where(active, qk - m_new[:, None], neg_inf)), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(active, tl.exp(tl.where(active, qk - m_new[:, None], neg_inf)), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            if IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_new

        has_l = l_i > 0.0
        safe_l = tl.where(has_l, l_i, 1.0)
        out = tl.where(has_l[:, None], acc / safe_l[:, None], 0.0)
        if FP64:
            log_l = tld.log(safe_l)
        else:
            log_l = tl.log(safe_l)
        lse = tl.where(has_l, m_i + log_l, neg_inf)

        tl.store(Out_ptr + q_off, out.to(Out_ptr.dtype.element_ty), mask=row_ok[:, None] & d_ok[None, :])
        tl.store(Lse_ptr + bh_idx * L_Q + offs_m, lse.to(Lse_ptr.dtype.element_ty), mask=row_ok)

    @triton.jit(
        do_not_specialize=[
            "POS_OFFSET", "N_HEADS", "L_Q", "L_K", "WINDOW_SIZE", "NUM_SINKS"
        ]
    )
    def _moa_heterogeneous_attn_bwd_dq_kernel(
        GradOut_ptr, Out_ptr, Q_ptr, K_ptr, V_ptr, Scale_ptr, Lse_ptr,
        Delta_ptr, GradQ_ptr,
        POS_OFFSET,
        N_HEADS,
        L_Q,
        L_K,
        WINDOW_SIZE,
        NUM_SINKS,
        BatchOffsets,
        D_HEAD: tl.constexpr,
        DILATION: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        IEEE: tl.constexpr = False,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Zero-atomic FlashAttention-2 Q-outer backward kernel for dQ (and Delta)
        with true block-sparse KV interval skipping across all 4 MoA patterns.
        """
        pid_m = tl.program_id(0)
        bh_idx = tl.program_id(1)
        if BatchOffsets is not None:
            POS_OFFSET = tl.load(BatchOffsets + bh_idx // N_HEADS)
        h_idx = bh_idx % N_HEADS
        pattern = h_idx % 4

        m_start = pid_m * BM
        offs_m = m_start + tl.arange(0, BM)
        offs_n_base = tl.arange(0, BN)
        offs_d = tl.arange(0, BLOCK_DH)
        row_ok = offs_m < L_Q
        d_ok = offs_d < D_HEAD
        q_pos = POS_OFFSET + offs_m

        scale = tl.load(Scale_ptr).to(ACC)
        q_off = (bh_idx * L_Q + offs_m[:, None]) * D_HEAD + offs_d[None, :]
        q = tl.load(Q_ptr + q_off, mask=row_ok[:, None] & d_ok[None, :], other=0.0)
        do = tl.load(GradOut_ptr + q_off, mask=row_ok[:, None] & d_ok[None, :], other=0.0)
        out_tile = tl.load(Out_ptr + q_off, mask=row_ok[:, None] & d_ok[None, :], other=0.0).to(ACC)
        lse = tl.load(Lse_ptr + bh_idx * L_Q + offs_m, mask=row_ok, other=0.0).to(ACC)

        delta = tl.sum(do.to(ACC) * out_tile, axis=1)
        tl.store(Delta_ptr + bh_idx * L_Q + offs_m, delta.to(Delta_ptr.dtype.element_ty), mask=row_ok)

        neg_inf = tl.full((), -1.0e30, dtype=ACC)
        dq = tl.zeros([BM, BLOCK_DH], dtype=ACC)

        k_base = K_ptr + (bh_idx * L_K) * D_HEAD
        v_base = V_ptr + (bh_idx * L_K) * D_HEAD

        q_lo = POS_OFFSET + m_start
        q_hi = POS_OFFSET + tl.minimum(m_start + BM - 1, L_Q - 1)
        seg2_hi = tl.maximum(0, tl.minimum(L_K, q_hi + 1))

        win_lo = tl.maximum(0, q_lo - WINDOW_SIZE + 1)
        dil_lo = tl.maximum(0, q_lo - WINDOW_SIZE * DILATION + 1)
        sink_hi = tl.maximum(0, tl.minimum(seg2_hi, NUM_SINKS))
        sink_aligned = ((sink_hi + BN - 1) // BN) * BN
        use_split = (pattern == 1) & (sink_hi > 0) & (win_lo > sink_aligned)

        seg1_hi = tl.where(use_split, sink_hi, 0)
        p1_seg2_lo = tl.where(use_split, win_lo, tl.where(sink_hi > 0, 0, win_lo))
        seg2_lo = tl.where(
            pattern == 0,
            win_lo,
            tl.where(
                pattern == 1,
                p1_seg2_lo,
                tl.where(pattern == 2, dil_lo, 0),
            ),
        )

        # Segment 1: Disjoint Attention Sink prefix [0, seg1_hi)
        for start_n in range(0, seg1_hi, BN):
            n_idx = start_n + offs_n_base
            n_ok = n_idx < seg1_hi
            kv_off = n_idx[:, None] * D_HEAD + offs_d[None, :]
            k = tl.load(k_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            v = tl.load(v_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
                dp = tl.dot(do, tl.trans(v))
            qk = qk.to(ACC) * scale
            active = row_ok[:, None] & n_ok[None, :] & (n_idx[None, :] <= q_pos[:, None])
            s_shift = tl.where(active, qk - lse[:, None], neg_inf)
            if FP64:
                p = tl.where(active, tld.exp(s_shift), 0.0)
            else:
                p = tl.where(active, tl.exp(s_shift), 0.0)
            ds = p * (dp.to(ACC) - delta[:, None])
            if IEEE:
                dq = tl.dot(ds.to(q.dtype), k, dq, input_precision="ieee")
            else:
                dq = tl.dot(ds.to(q.dtype), k, dq)

        # Segment 2: Active window / dilated / causal interval [seg2_lo, seg2_hi)
        for start_n in range(seg2_lo, seg2_hi, BN):
            n_idx = start_n + offs_n_base
            n_ok = n_idx < seg2_hi
            kv_off = n_idx[:, None] * D_HEAD + offs_d[None, :]
            k = tl.load(k_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            v = tl.load(v_base + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
                dp = tl.dot(do, tl.trans(v))
            qk = qk.to(ACC) * scale
            diff = q_pos[:, None] - n_idx[None, :]
            if pattern == 0:
                pat_ok = diff < WINDOW_SIZE
            elif pattern == 1:
                pat_ok = (n_idx[None, :] < NUM_SINKS) | (diff < WINDOW_SIZE)
            elif pattern == 2:
                pat_ok = ((diff % DILATION) == 0) & (diff < WINDOW_SIZE * DILATION)
            else:
                pat_ok = diff >= 0
            active = row_ok[:, None] & n_ok[None, :] & (diff >= 0) & pat_ok
            s_shift = tl.where(active, qk - lse[:, None], neg_inf)
            if FP64:
                p = tl.where(active, tld.exp(s_shift), 0.0)
            else:
                p = tl.where(active, tl.exp(s_shift), 0.0)
            ds = p * (dp.to(ACC) - delta[:, None])
            if IEEE:
                dq = tl.dot(ds.to(q.dtype), k, dq, input_precision="ieee")
            else:
                dq = tl.dot(ds.to(q.dtype), k, dq)

        dq = dq * scale
        tl.store(GradQ_ptr + q_off, dq.to(GradQ_ptr.dtype.element_ty), mask=row_ok[:, None] & d_ok[None, :])

    @triton.jit(
        do_not_specialize=[
            "POS_OFFSET", "N_HEADS", "L_Q", "L_K", "WINDOW_SIZE", "NUM_SINKS"
        ]
    )
    def _moa_heterogeneous_attn_bwd_dkv_kernel(
        GradOut_ptr, Q_ptr, K_ptr, V_ptr, Scale_ptr, Lse_ptr, Delta_ptr,
        GradK_ptr, GradV_ptr,
        POS_OFFSET,
        N_HEADS,
        L_Q,
        L_K,
        WINDOW_SIZE,
        NUM_SINKS,
        BatchOffsets,
        D_HEAD: tl.constexpr,
        DILATION: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        IEEE: tl.constexpr = False,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Zero-atomic FlashAttention-2 KV-outer backward kernel for dK and dV.
        Uses zero-transpose [BN, BM] orientation (k @ q^T, v @ do^T, p_t @ do,
        ds_t @ q) so all 4 tl.dot calls have non-transposed LHS, and skips all
        inactive Q tiles outside each KV tile's heterogeneous sparse receptive field.
        """
        pid_n = tl.program_id(0)
        bh_idx = tl.program_id(1)
        if BatchOffsets is not None:
            POS_OFFSET = tl.load(BatchOffsets + bh_idx // N_HEADS)
        h_idx = bh_idx % N_HEADS
        pattern = h_idx % 4

        n_start = pid_n * BN
        offs_n = n_start + tl.arange(0, BN)
        offs_m_base = tl.arange(0, BM)
        offs_d = tl.arange(0, BLOCK_DH)
        n_ok = offs_n < L_K
        d_ok = offs_d < D_HEAD

        scale = tl.load(Scale_ptr).to(ACC)
        kv_off = (bh_idx * L_K + offs_n[:, None]) * D_HEAD + offs_d[None, :]
        k = tl.load(K_ptr + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)
        v = tl.load(V_ptr + kv_off, mask=n_ok[:, None] & d_ok[None, :], other=0.0)

        neg_inf = tl.full((), -1.0e30, dtype=ACC)
        dk = tl.zeros([BN, BLOCK_DH], dtype=ACC)
        dv = tl.zeros([BN, BLOCK_DH], dtype=ACC)

        q_base = Q_ptr + (bh_idx * L_Q) * D_HEAD
        do_base = GradOut_ptr + (bh_idx * L_Q) * D_HEAD
        lse_base = Lse_ptr + bh_idx * L_Q
        del_base = Delta_ptr + bh_idx * L_Q

        k_lo = n_start
        k_hi = tl.minimum(n_start + BN - 1, L_K - 1)
        q_start = tl.maximum(0, k_lo - POS_OFFSET)

        win_q_end = tl.minimum(L_Q, tl.maximum(0, k_hi + WINDOW_SIZE - POS_OFFSET))
        dil_q_end = tl.minimum(L_Q, tl.maximum(0, k_hi + WINDOW_SIZE * DILATION - POS_OFFSET))
        p1_q_end = tl.where(k_lo < NUM_SINKS, L_Q, win_q_end)
        q_end = tl.where(
            pattern == 0,
            win_q_end,
            tl.where(
                pattern == 1,
                p1_q_end,
                tl.where(pattern == 2, dil_q_end, L_Q),
            ),
        )

        for start_m in range(q_start, q_end, BM):
            m_idx = start_m + offs_m_base
            row_ok = m_idx < q_end
            q_off = m_idx[:, None] * D_HEAD + offs_d[None, :]
            q = tl.load(q_base + q_off, mask=row_ok[:, None] & d_ok[None, :], other=0.0)
            do = tl.load(do_base + q_off, mask=row_ok[:, None] & d_ok[None, :], other=0.0)
            lse = tl.load(lse_base + m_idx, mask=row_ok, other=0.0).to(ACC)
            delta = tl.load(del_base + m_idx, mask=row_ok, other=0.0).to(ACC)

            if IEEE:
                kq = tl.dot(k, tl.trans(q), input_precision="ieee")
            else:
                kq = tl.dot(k, tl.trans(q))
            kq = kq.to(ACC) * scale

            q_pos = POS_OFFSET + m_idx
            diff = q_pos[None, :] - offs_n[:, None]
            if pattern == 0:
                pat_ok = diff < WINDOW_SIZE
            elif pattern == 1:
                pat_ok = (offs_n[:, None] < NUM_SINKS) | (diff < WINDOW_SIZE)
            elif pattern == 2:
                pat_ok = ((diff % DILATION) == 0) & (diff < WINDOW_SIZE * DILATION)
            else:
                pat_ok = diff >= 0
            active_t = n_ok[:, None] & row_ok[None, :] & (diff >= 0) & pat_ok
            s_shift = tl.where(active_t, kq - lse[None, :], neg_inf)
            if FP64:
                p_t = tl.where(active_t, tld.exp(s_shift), 0.0)
            else:
                p_t = tl.where(active_t, tl.exp(s_shift), 0.0)

            if IEEE:
                dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision="ieee")
                dp_t = tl.dot(v, tl.trans(do), input_precision="ieee")
            else:
                dv = tl.dot(p_t.to(do.dtype), do, dv)
                dp_t = tl.dot(v, tl.trans(do))
            ds_t = p_t * (dp_t.to(ACC) - delta[None, :])
            if IEEE:
                dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision="ieee")
            else:
                dk = tl.dot(ds_t.to(q.dtype), q, dk)

        dk = dk * scale
        tl.store(GradK_ptr + kv_off, dk.to(GradK_ptr.dtype.element_ty), mask=n_ok[:, None] & d_ok[None, :])
        tl.store(GradV_ptr + kv_off, dv.to(GradV_ptr.dtype.element_ty), mask=n_ok[:, None] & d_ok[None, :])


# ==============================================================================
# 2. Analytical Forward/Backward Kernels — Cross-Modal Vision-Language Fusion
# ==============================================================================

def _compute_moa_density_fast(
    seq_len: int,
    n_heads: int,
    window_size: int = 8,
    num_sinks: int = 2,
    dilation: int = 2,
) -> float:
    """
    Exact O(1) closed-form computation of `overall_moa_density` matching
    `NumpyMoAOperatorKernels.build_mixture_of_attention_mask(...)` without
    allocating an O(H * L^2) boolean mask array.
    """
    L = int(seq_len)
    H = int(n_heads)
    if L <= 0 or H <= 0:
        return 0.0
    W = max(int(window_size), 0)
    S = max(int(num_sinks), 0)
    D = max(int(dilation), 1)

    cnt3 = L * (L + 1) // 2
    wc = min(W, L)
    cnt0 = wc * (wc + 1) // 2 + (L - wc) * wc
    u = min(min(S, L) + wc, L)
    cnt1 = u * (u + 1) // 2 + (L - u) * u
    j_cnt = min(W, (L - 1) // D + 1)
    cnt2 = j_cnt * L - D * (j_cnt * (j_cnt - 1) // 2)

    n0 = (H + 3) // 4
    n1 = (H + 2) // 4
    n2 = (H + 1) // 4
    n3 = H // 4
    total_active = n0 * cnt0 + n1 * cnt1 + n2 * cnt2 + n3 * cnt3
    causal_total = max(cnt3 * H, 1)
    return float(total_active) / float(causal_total)


class NumpyMoAOperatorKernels:
    """
    Exact forward and analytical backward kernels for System-Level MoA operators,
    featuring Cross-Modal Vision-Language Hadamard-Bilinear Gated Fusion and
    Tie-Aware Symmetric Sparse Top-K Routing.
    """

    @staticmethod
    def cross_modal_vl_bilinear_fusion_forward(
        v_vis: np.ndarray,
        t_txt: np.ndarray,
        c_align: np.ndarray,
        alpha_vis: np.ndarray,
        alpha_txt: np.ndarray,
        beta_bilin: np.ndarray,
        lam_norm: float = 0.35,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        av_b = alpha_vis[None, None, :]
        at_b = alpha_txt[None, None, :]
        bb_b = beta_bilin[None, None, :]

        g_logit = np.clip(av_b * v_vis + at_b * t_txt, -500.0, 500.0)
        g_cm = 1.0 / (1.0 + np.exp(-g_logit))
        one_m_g = 1.0 - g_cm
        y_interp = g_cm * v_vis + one_m_g * t_txt

        vt_prod = v_vis * t_txt
        b_num = vt_prod + c_align
        e_cm = np.square(v_vis) + np.square(t_txt)
        norm_arg = 1.0 + lam_norm * e_cm
        inv_norm = 1.0 / np.sqrt(norm_arg)
        b_unit = b_num * inv_norm

        out = y_interp + bb_b * b_unit

        cache = {
            "v_vis": v_vis,
            "t_txt": t_txt,
            "c_align": c_align,
            "alpha_vis": alpha_vis,
            "alpha_txt": alpha_txt,
            "beta_bilin": beta_bilin,
            "g_cm": g_cm,
            "one_m_g": one_m_g,
            "b_num": b_num,
            "norm_arg": norm_arg,
            "inv_norm": inv_norm,
            "b_unit": b_unit,
            "lam_norm": np.array(lam_norm),
        }
        return out, cache

    @staticmethod
    def cross_modal_vl_bilinear_fusion_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        v_vis = cache["v_vis"]
        t_txt = cache["t_txt"]
        alpha_vis = cache["alpha_vis"][None, None, :]
        alpha_txt = cache["alpha_txt"][None, None, :]
        beta_bilin = cache["beta_bilin"][None, None, :]
        g_cm = cache["g_cm"]
        one_m_g = cache["one_m_g"]
        b_num = cache["b_num"]
        norm_arg = cache["norm_arg"]
        inv_norm = cache["inv_norm"]
        b_unit = cache["b_unit"]
        lam_norm = float(cache["lam_norm"])

        d_betabilin = np.sum(grad_out * b_unit, axis=(0, 1))
        d_bunit = grad_out * beta_bilin

        d_bnum = d_bunit * inv_norm
        d_calign = d_bnum
        d_normarg = d_bunit * b_num * (-0.5 * inv_norm / norm_arg)

        d_gcm = grad_out * (v_vis - t_txt)
        d_glogit = d_gcm * g_cm * one_m_g

        d_alphavis = np.sum(d_glogit * v_vis, axis=(0, 1))
        d_alphatxt = np.sum(d_glogit * t_txt, axis=(0, 1))

        d_vvis = (
            grad_out * g_cm
            + d_glogit * alpha_vis
            + d_bnum * t_txt
            + d_normarg * (2.0 * lam_norm * v_vis)
        )
        d_ttxt = (
            grad_out * one_m_g
            + d_glogit * alpha_txt
            + d_bnum * v_vis
            + d_normarg * (2.0 * lam_norm * t_txt)
        )

        return {
            "d_vvis": d_vvis,
            "d_ttxt": d_ttxt,
            "d_calign": d_calign,
            "d_alphavis": d_alphavis,
            "d_alphatxt": d_alphatxt,
            "d_betabilin": d_betabilin,
        }

    @staticmethod
    def cross_modal_anchor_co_attention_forward(
        v_vis: np.ndarray,
        t_txt: np.ndarray,
        anchors: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        B, L, D = v_vis.shape
        scale = 1.0 / math.sqrt(D)

        joint_kv = 0.5 * (v_vis + t_txt)
        scores_pool = np.einsum("rd,bld->brl", anchors, joint_kv) * scale
        sp_max = np.max(scores_pool, axis=-1, keepdims=True)
        exp_sp = np.exp(scores_pool - sp_max)
        attn_pool = exp_sp / np.sum(exp_sp, axis=-1, keepdims=True)
        z_anchors = np.einsum("brl,bld->brd", attn_pool, v_vis)

        scores_bc = np.einsum("bld,brd->blr", t_txt, z_anchors) * scale
        sbc_max = np.max(scores_bc, axis=-1, keepdims=True)
        exp_sbc = np.exp(scores_bc - sbc_max)
        attn_bc = exp_sbc / np.sum(exp_sbc, axis=-1, keepdims=True)
        c_align = np.einsum("blr,brd->bld", attn_bc, z_anchors)

        cache = {
            "v_vis": v_vis,
            "t_txt": t_txt,
            "anchors": anchors,
            "joint_kv": joint_kv,
            "attn_pool": attn_pool,
            "z_anchors": z_anchors,
            "attn_bc": attn_bc,
            "scale": np.array(scale),
        }
        return c_align, cache

    @staticmethod
    def cross_modal_anchor_co_attention_backward(
        grad_c_align: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        v_vis = cache["v_vis"]
        t_txt = cache["t_txt"]
        anchors = cache["anchors"]
        joint_kv = cache["joint_kv"]
        attn_pool = cache["attn_pool"]
        z_anchors = cache["z_anchors"]
        attn_bc = cache["attn_bc"]
        scale = float(cache["scale"])

        d_attn_bc = np.einsum("bld,brd->blr", grad_c_align, z_anchors)
        d_z_anchors = np.einsum("blr,bld->brd", attn_bc, grad_c_align)

        d_scores_bc = attn_bc * (
            d_attn_bc - np.sum(d_attn_bc * attn_bc, axis=-1, keepdims=True)
        ) * scale

        d_ttxt_bc = np.einsum("blr,brd->bld", d_scores_bc, z_anchors)
        d_z_anchors += np.einsum("blr,bld->brd", d_scores_bc, t_txt)

        d_attn_pool = np.einsum("brd,bld->brl", d_z_anchors, v_vis)
        d_vvis_pool = np.einsum("brl,brd->bld", attn_pool, d_z_anchors)

        d_scores_pool = attn_pool * (
            d_attn_pool - np.sum(d_attn_pool * attn_pool, axis=-1, keepdims=True)
        ) * scale

        d_anchors = np.einsum("brl,bld->rd", d_scores_pool, joint_kv)
        d_joint_kv = np.einsum("brl,rd->bld", d_scores_pool, anchors)

        d_vvis = d_vvis_pool + 0.5 * d_joint_kv
        d_ttxt = d_ttxt_bc + 0.5 * d_joint_kv
        return {
            "d_vvis": d_vvis,
            "d_ttxt": d_ttxt,
            "d_anchors": d_anchors,
        }

    @staticmethod
    def branch_rmsnorm_forward(
        x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6
    ) -> Tuple[np.ndarray, np.ndarray]:
        ms = np.mean(np.square(x), axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + eps)
        out = x * inv_rms * gamma
        return out, inv_rms

    @staticmethod
    def branch_rmsnorm_backward(
        grad_out: np.ndarray,
        x: np.ndarray,
        gamma: np.ndarray,
        inv_rms: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        x_hat = x * inv_rms
        grad_gamma = np.sum(grad_out * x_hat, axis=tuple(range(x.ndim - 1)))
        dx_hat = grad_out * gamma
        grad_x = inv_rms * (
            dx_hat - x_hat * np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
        )
        return grad_x, grad_gamma

    @staticmethod
    def sparse_topk_router_forward(
        x_query: np.ndarray,
        proposals: np.ndarray,
        w_rq: np.ndarray,
        w_rk: np.ndarray,
        top_k: int,
        aux_weight: float = 0.01,
        z_weight: float = 0.001,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Tie-Aware Symmetric Sparse Top-K Router with safe `k_eff = min(max(top_k, 1), N)` clamping:
        - When `top_k > N`, gracefully clamps `k_eff = N` (never raises ValueError).
        - When router logits are tied at the k_eff-th threshold (e.g., all-zero proposals),
          distributes the remaining `rem_k = k_eff - |S_strict|` selection slots and weights
          symmetrically across all tied experts (`f_i = [K/N, ..., K/N]`, zero tie-break bias!).
        """
        B, N, L, D = proposals.shape
        k_eff = min(max(int(top_k), 1), N)

        q_r = (x_query @ w_rq) / math.sqrt(D)
        k_r = np.einsum("bnld,de->bnle", proposals, w_rk)
        router_logits = np.einsum("bld,bnld->bln", q_r, k_r)

        max_l = np.max(router_logits, axis=-1, keepdims=True)
        lse = np.squeeze(max_l, axis=-1) + np.log(
            np.sum(np.exp(router_logits - max_l), axis=-1)
        )
        z_loss = float(np.mean(np.square(lse)))

        exp_r = np.exp(router_logits - max_l)
        router_probs = exp_r / np.sum(exp_r, axis=-1, keepdims=True)

        # Tie-aware symmetric Top-K selection
        v_thresh = np.partition(router_logits, N - k_eff, axis=-1)[..., N - k_eff : N - k_eff + 1]
        strict_mask = (router_logits > v_thresh + 1e-12).astype(np.float64)
        tie_mask = (np.abs(router_logits - v_thresh) <= 1e-12).astype(np.float64)
        num_strict = np.sum(strict_mask, axis=-1, keepdims=True)
        num_tie = np.maximum(np.sum(tie_mask, axis=-1, keepdims=True), 1.0)
        rem_k = np.maximum(float(k_eff) - num_strict, 0.0)

        selection_mask = strict_mask + tie_mask * (rem_k / num_tie)
        w_unnorm = selection_mask * exp_r
        sparse_weights = w_unnorm / np.maximum(np.sum(w_unnorm, axis=-1, keepdims=True), 1e-12)

        f_i = np.mean(selection_mask, axis=(0, 1))
        p_i = np.mean(router_probs, axis=(0, 1))
        load_balance_loss = float(N * np.sum(f_i * p_i))
        total_aux_loss = aux_weight * load_balance_loss + z_weight * z_loss

        synthesized = np.einsum("bln,bnld->bld", sparse_weights, proposals)
        return synthesized, total_aux_loss, f_i

    @staticmethod
    def build_mixture_of_attention_mask(
        seq_len: int,
        n_heads: int,
        window_size: int = 8,
        num_sinks: int = 2,
        dilation: int = 2,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        if seq_len <= 0 or n_heads <= 0:
            raise ValueError("seq_len and n_heads must be positive")
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if num_sinks < 0:
            raise ValueError("num_sinks must be non-negative")
        if dilation <= 0:
            raise ValueError(f"dilation must be positive, got {dilation}")
        idx = np.arange(seq_len)
        q_idx = idx[:, None]
        k_idx = idx[None, :]
        causal = q_idx >= k_idx

        masks = np.zeros((n_heads, seq_len, seq_len), dtype=bool)
        for h in range(n_heads):
            pattern = h % 4
            if pattern == 0:
                m = causal & ((q_idx - k_idx) < window_size)
            elif pattern == 1:
                m = causal & ((k_idx < num_sinks) | ((q_idx - k_idx) < window_size))
            elif pattern == 2:
                m = causal & (((q_idx - k_idx) % dilation == 0) & ((q_idx - k_idx) < window_size * dilation))
            else:
                m = causal
            masks[h] = m

        causal_total = max(int(np.sum(causal)) * n_heads, 1)
        overall_density = float(np.sum(masks)) / causal_total
        return masks, {"overall_moa_density": overall_density}

    @staticmethod
    def mixture_of_attention_forward(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        pos_offset: int = 0,
        window_size: int = 8,
        num_sinks: int = 2,
        dilation: int = 2,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Exact NumPy Analytical Forward Kernel for Heterogeneous Mixture-of-Attention.
        q: [B, H, L_q, D_h], k: [B, H, L_k, D_h], v: [B, H, L_k, D_h] (L_k = pos_offset + L_q).
        """
        B, H, L_q, D_h = q.shape
        L_k = k.shape[2]
        scale = 1.0 / math.sqrt(D_h)
        mask_full, stats = NumpyMoAOperatorKernels.build_mixture_of_attention_mask(
            L_k, H, window_size, num_sinks, dilation
        )
        mask_slice = mask_full[:, pos_offset : pos_offset + L_q, :L_k]  # [H, L_q, L_k]

        scores = np.einsum("bhqd,bhkd->bhqk", q, k) * scale
        scores_masked = np.where(mask_slice[None, :, :, :], scores, -1.0e30)
        m_q = np.max(scores_masked, axis=-1, keepdims=True)
        w_qk = np.where(mask_slice[None, :, :, :], np.exp(scores_masked - m_q), 0.0)
        l_q = np.sum(w_qk, axis=-1, keepdims=True)
        probs = w_qk / l_q
        out = np.einsum("bhqk,bhkd->bhqd", probs, v)
        cache = {
            "q": q,
            "k": k,
            "v": v,
            "probs": probs,
            "out": out,
            "scale": np.array(scale),
            "density": np.array(stats["overall_moa_density"]),
        }
        return out, cache

    @staticmethod
    def mixture_of_attention_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        q = cache["q"]
        k = cache["k"]
        v = cache["v"]
        probs = cache["probs"]
        out = cache["out"]
        scale = float(cache["scale"])

        dp = np.einsum("bhqd,bhkd->bhqk", grad_out, v)
        delta = np.sum(grad_out * out, axis=-1, keepdims=True)
        ds = probs * (dp - delta) * scale
        dq = np.einsum("bhqk,bhkd->bhqd", ds, k)
        dk = np.einsum("bhqk,bhqd->bhkd", ds, q)
        dv = np.einsum("bhqk,bhqd->bhkd", probs, grad_out)
        return {"d_q": dq, "d_k": dk, "d_v": dv}


# ==============================================================================
# 3. PyTorch Neural Operator Modules (`nn.Module` & `autograd.Function`)
# ==============================================================================

if HAS_TORCH:

    def _padding_mask(x: torch.Tensor, padding_mask: Optional[torch.Tensor]):
        """True 或 1 表示有效位置。先清除填充值，避免 NaN 经投影污染梯度。"""
        if padding_mask is None:
            return None
        if tuple(padding_mask.shape) != tuple(x.shape[:2]):
            raise ValueError(f"padding_mask 应为 [B, L]，收到 {tuple(padding_mask.shape)}")
        if padding_mask.dtype != torch.bool:
            if padding_mask.is_floating_point() or padding_mask.is_complex():
                raise ValueError(
                    f"padding_mask 必须为布尔或整数类型，收到 {padding_mask.dtype}"
                )
            if not ((padding_mask == 0) | (padding_mask == 1)).all().item():
                raise ValueError("padding_mask 只能包含 0 或 1")
        return padding_mask.to(device=x.device, dtype=torch.bool)


    def _compact_order(mask: torch.Tensor):
        # 每个样本保持原始时间次序，移除左填充和内部空洞对卷积、滑窗及膨胀步距的影响。
        return (~mask).int().argsort(dim=1, stable=True)


    def _reorder(x: torch.Tensor, order: torch.Tensor):
        return x.gather(-2, order.view(order.shape[0], *([1] * (x.ndim - 3)), -1, 1).expand_as(x))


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


    class FusedCrossModalBilinearGateFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            v_vis: torch.Tensor,
            t_txt: torch.Tensor,
            c_align: torch.Tensor,
            alpha_vis: torch.Tensor,
            alpha_txt: torch.Tensor,
            beta_bilin: torch.Tensor,
            lam_norm: float = 0.35,
        ) -> torch.Tensor:
            ctx.lam_norm = lam_norm
            if HAS_TRITON and v_vis.is_cuda and v_vis.shape[-1] <= 1024:
                B, L, D = v_vis.shape
                num_rows = B * L
                block_d = triton.next_power_of_2(D)
                grid = (triton.cdiv(num_rows, 1),)
                acc_dtype = torch.float64 if v_vis.dtype == torch.float64 else torch.float32
                tl_acc = tl.float64 if v_vis.dtype == torch.float64 else tl.float32
                is_fp64 = bool(v_vis.dtype == torch.float64)
                lam_t = _get_moa_op_const(lam_norm, acc_dtype, v_vis.device)
                out = torch.empty_like(v_vis, memory_format=torch.contiguous_format)
                _moa_vl_bilinear_fwd_kernel[grid](
                    v_vis.contiguous(),
                    t_txt.contiguous(),
                    c_align.contiguous(),
                    alpha_vis.contiguous(),
                    alpha_txt.contiguous(),
                    beta_bilin.contiguous(),
                    lam_t,
                    out,
                    D,
                    D_MODEL=D,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                ctx.save_for_backward(v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            acc_dtype = torch.float64 if v_vis.dtype == torch.float64 else torch.float32
            v_a = v_vis.to(acc_dtype)
            t_a = t_txt.to(acc_dtype)
            c_a = c_align.to(acc_dtype)
            av_a = alpha_vis.to(acc_dtype)
            at_a = alpha_txt.to(acc_dtype)
            bb_a = beta_bilin.to(acc_dtype)
            av_b = av_a.view(1, 1, -1)
            at_b = at_a.view(1, 1, -1)
            bb_b = bb_a.view(1, 1, -1)

            g_cm = torch.sigmoid(av_b * v_a + at_b * t_a)
            one_m_g = 1.0 - g_cm
            y_interp = g_cm * v_a + one_m_g * t_a

            b_num = v_a * t_a + c_a
            norm_arg = 1.0 + lam_norm * (v_a.pow(2) + t_a.pow(2))
            inv_norm = torch.rsqrt(norm_arg)
            b_unit = b_num * inv_norm
            out = (y_interp + bb_b * b_unit).to(v_vis.dtype)

            ctx.input_dtypes = (
                v_vis.dtype,
                t_txt.dtype,
                c_align.dtype,
                alpha_vis.dtype,
                alpha_txt.dtype,
                beta_bilin.dtype,
            )
            ctx.acc_dtype = acc_dtype
            ctx.save_for_backward(
                v_a, t_a, av_a, at_a, bb_a,
                g_cm, one_m_g, b_num, norm_arg, inv_norm, b_unit
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False):
                v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin = ctx.saved_tensors
                B, L, D = v_vis.shape
                num_rows = B * L
                block_d = triton.next_power_of_2(D)
                grid = (triton.cdiv(num_rows, 1),)
                acc_dtype = torch.float64 if v_vis.dtype == torch.float64 else torch.float32
                tl_acc = tl.float64 if v_vis.dtype == torch.float64 else tl.float32
                is_fp64 = bool(v_vis.dtype == torch.float64)
                lam_t = _get_moa_op_const(ctx.lam_norm, acc_dtype, v_vis.device)

                d_vvis = torch.empty_like(v_vis, memory_format=torch.contiguous_format)
                d_ttxt = torch.empty_like(t_txt, memory_format=torch.contiguous_format)
                d_calign = torch.empty_like(c_align, memory_format=torch.contiguous_format)
                d_alphavis = torch.empty(num_rows, D, dtype=acc_dtype, device=v_vis.device)
                d_alphatxt = torch.empty(num_rows, D, dtype=acc_dtype, device=v_vis.device)
                d_betabilin = torch.empty(num_rows, D, dtype=acc_dtype, device=v_vis.device)

                _moa_vl_bilinear_bwd_kernel[grid](
                    grad_out.contiguous(),
                    v_vis.contiguous(),
                    t_txt.contiguous(),
                    c_align.contiguous(),
                    alpha_vis.contiguous(),
                    alpha_txt.contiguous(),
                    beta_bilin.contiguous(),
                    lam_t,
                    d_vvis,
                    d_ttxt,
                    d_calign,
                    d_alphavis,
                    d_alphatxt,
                    d_betabilin,
                    D,
                    D_MODEL=D,
                    BLOCK_D=block_d,
                    ACC=tl_acc,
                    FP64=is_fp64,
                )
                return (
                    d_vvis.to(v_vis.dtype),
                    d_ttxt.to(t_txt.dtype),
                    d_calign.to(c_align.dtype),
                    d_alphavis.sum(0).to(alpha_vis.dtype),
                    d_alphatxt.sum(0).to(alpha_txt.dtype),
                    d_betabilin.sum(0).to(beta_bilin.dtype),
                    None,
                )

            (
                v_vis, t_txt, alpha_vis, alpha_txt, beta_bilin,
                g_cm, one_m_g, b_num, norm_arg, inv_norm, b_unit
            ) = ctx.saved_tensors
            lam_norm = ctx.lam_norm
            grad_out_a = grad_out.to(ctx.acc_dtype)
            av_b = alpha_vis.view(1, 1, -1)
            at_b = alpha_txt.view(1, 1, -1)
            bb_b = beta_bilin.view(1, 1, -1)

            d_betabilin = (grad_out_a * b_unit).sum(dim=(0, 1))
            d_bunit = grad_out_a * bb_b
            d_bnum = d_bunit * inv_norm
            d_calign = d_bnum
            d_normarg = d_bunit * b_num * (-0.5 * inv_norm / norm_arg)

            d_gcm = grad_out_a * (v_vis - t_txt)
            d_glogit = d_gcm * g_cm * one_m_g
            d_alphavis = (d_glogit * v_vis).sum(dim=(0, 1))
            d_alphatxt = (d_glogit * t_txt).sum(dim=(0, 1))

            d_vvis = (
                grad_out_a * g_cm
                + d_glogit * av_b
                + d_bnum * t_txt
                + d_normarg * (2.0 * lam_norm * v_vis)
            )
            d_ttxt = (
                grad_out_a * one_m_g
                + d_glogit * at_b
                + d_bnum * v_vis
                + d_normarg * (2.0 * lam_norm * t_txt)
            )
            dt_v, dt_t, dt_c, dt_av, dt_at, dt_bb = ctx.input_dtypes
            return (
                d_vvis.to(dt_v),
                d_ttxt.to(dt_t),
                d_calign.to(dt_c),
                d_alphavis.to(dt_av),
                d_alphatxt.to(dt_at),
                d_betabilin.to(dt_bb),
                None,
            )


    class CrossModalVisionLanguageFusionSubOp(nn.Module):
        """
        Purpose-Built Vision-Language (Image-Text) Cross-Modal Fusion Proposer Branch:
        - Uses configurable `spatial_conv_kernel` (default 5) for BOTH genuine 2D
          patch-grid depthwise convolution (`nn.Conv2d`) and 1D sequence neighborhood
          convolution (`nn.Conv1d`).
        - Performs Low-Rank Cross-Modal Latent Anchor Co-Attention (`O(L * R * D)`)
          with ZERO distance decay between image patches and text tokens.
        - Supports causal streaming mode (`causal=True` / `init_state` / `forward_step`)
          using a causal rolling depthwise conv buffer (`conv_buf: [B, D, K-1]`) and
          online log-sum-exp causal anchor pooling (`anchor_max`, `anchor_den`, `anchor_num`)
          so full-sequence `[0:L]`, chunked `[0:L1] -> state -> [L1:L]`, and single-token
          autoregressive decoding match bit-for-bit.
        """

        def __init__(
            self,
            d_model: int,
            num_anchors: int = 16,
            alpha_vis_init: float = 0.80,
            alpha_txt_init: float = 0.80,
            beta_bilinear_init: float = 0.65,
            lam_norm: float = 0.35,
            spatial_conv_kernel: int = 5,
            dropout: float = 0.0,
            causal: bool = False,
            has_in_proj: bool = True,
            **kwargs,
        ):
            super().__init__()
            self.d_model = d_model
            self.num_anchors = num_anchors
            self.lam_norm = lam_norm
            self.spatial_conv_kernel = int(spatial_conv_kernel)
            self.causal = bool(causal)
            pad = self.spatial_conv_kernel // 2

            self.in_proj: Optional[nn.Linear] = (
                nn.Linear(d_model, 2 * d_model, bias=False) if has_in_proj else None
            )
            # True 2D Spatial Grid Depthwise Convolution over 2D image patch grid (H_grid, W_grid)
            self.spatial_dw_conv2d = nn.Conv2d(
                d_model,
                d_model,
                kernel_size=self.spatial_conv_kernel,
                padding=pad,
                groups=d_model,
            )
            # 1D Sequence Depthwise Convolution for residual/1D token span
            self.spatial_dw_conv = nn.Conv1d(
                d_model,
                d_model,
                kernel_size=self.spatial_conv_kernel,
                padding=pad,
                groups=d_model,
            )
            self.dropout_layer = nn.Dropout(dropout)
            self.cross_modal_anchors = nn.Parameter(
                torch.randn(num_anchors, d_model) * (d_model ** -0.5)
            )
            self.alpha_vis = nn.Parameter(torch.full((d_model,), alpha_vis_init))
            self.alpha_txt = nn.Parameter(torch.full((d_model,), alpha_txt_init))
            self.beta_bilin = nn.Parameter(torch.full((d_model,), beta_bilinear_init))
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

        def init_state(
            self,
            batch_size: int,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
        ) -> Dict[str, torch.Tensor]:
            """
            Initialize constant-size O(B * R * D) causal streaming state for
            chunked prefill and single-token autoregressive decoding.
            """
            dev = self.cross_modal_anchors.device if device is None else device
            dt = self.cross_modal_anchors.dtype if dtype is None else dtype
            acc_dt = torch.float64 if dt == torch.float64 else torch.float32
            k_m1 = max(self.spatial_conv_kernel - 1, 0)
            return {
                "conv_buf": torch.zeros((batch_size, self.d_model, k_m1), device=dev, dtype=dt),
                "anchor_max": torch.full((batch_size, self.num_anchors), -1e30, device=dev, dtype=acc_dt),
                "anchor_den": torch.zeros((batch_size, self.num_anchors), device=dev, dtype=acc_dt),
                "anchor_num": torch.zeros((batch_size, self.num_anchors, self.d_model), device=dev, dtype=acc_dt),
            }

        def _forward_causal_projected(
            self,
            v_raw: torch.Tensor,
            t_raw: torch.Tensor,
            state: Optional[Dict[str, torch.Tensor]] = None,
            padding_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            B, L, D = v_raw.shape
            valid = _padding_mask(v_raw, padding_mask)
            if valid is not None:
                order = _compact_order(valid)
                v_raw = _reorder(v_raw.masked_fill(~valid[..., None], 0), order)
                t_raw = _reorder(t_raw.masked_fill(~valid[..., None], 0), order)
                valid = valid.gather(1, order)
            if state is None:
                state = self.init_state(B, device=v_raw.device, dtype=v_raw.dtype)
            conv_buf = state["conv_buf"]
            k_m1 = max(self.spatial_conv_kernel - 1, 0)
            v_ch = v_raw.transpose(1, 2)  # [B, D, L]
            if k_m1 > 0:
                v_pad = torch.cat([conv_buf, v_ch], dim=-1)
                if valid is None:
                    new_conv_buf = v_pad[:, :, -k_m1:].contiguous()
                else:
                    # 缓存只推进有效步数，全填充块保留原状态。
                    end = valid.sum(-1, keepdim=True) + torch.arange(k_m1, device=v_raw.device)
                    new_conv_buf = v_pad.gather(2, end[:, None, :].expand(-1, D, -1))
            else:
                v_pad = v_ch
                new_conv_buf = conv_buf
            v_1d = F.conv1d(
                v_pad,
                self.spatial_dw_conv.weight,
                self.spatial_dw_conv.bias,
                padding=0,
                groups=self.d_model,
            ).transpose(1, 2)
            v_vis = F.silu(v_1d)
            t_txt = F.silu(t_raw)

            scale = self.d_model ** -0.5
            acc_dt = torch.float64 if v_raw.dtype == torch.float64 else torch.float32
            v_vis_a = v_vis.to(acc_dt)
            t_txt_a = t_txt.to(acc_dt)
            anchors_a = self.cross_modal_anchors.to(acc_dt)
            joint_kv_a = 0.5 * (v_vis_a + t_txt_a)
            # Scores: [B, R, L] computed directly in acc_dt so fp16 dot products never overflow before promotion
            scores_pool = torch.einsum("rd,bld->brl", anchors_a, joint_kv_a) * scale

            m_curr = state["anchor_max"].to(acc_dt)
            d_curr = state["anchor_den"].to(acc_dt)
            n_curr = state["anchor_num"].to(acc_dt)

            z_seq_list: List[torch.Tensor] = []
            for t in range(L):
                s_t = scores_pool[:, :, t]  # [B, R]
                if valid is not None:
                    s_t = s_t.masked_fill(~valid[:, t, None], -torch.inf)
                v_t = v_vis_a[:, t, :].unsqueeze(1)  # [B, 1, D]
                m_new = torch.maximum(m_curr, s_t)
                alpha_prev = torch.exp(m_curr - m_new)
                beta_new = torch.exp(s_t - m_new)
                d_curr = d_curr * alpha_prev + beta_new
                n_curr = n_curr * alpha_prev.unsqueeze(-1) + beta_new.unsqueeze(-1) * v_t
                m_curr = m_new
                z_seq_list.append(n_curr / d_curr.unsqueeze(-1).clamp_min(1e-30))

            # z_seq: [B, L, R, D]
            z_seq = torch.stack(z_seq_list, dim=1)
            attn_bc = F.softmax(
                torch.einsum("bld,blrd->blr", t_txt_a, z_seq) * scale,
                dim=-1,
            )
            c_align = torch.einsum("blr,blrd->bld", attn_bc, z_seq).to(v_raw.dtype)

            fused = FusedCrossModalBilinearGateFunction.apply(
                v_vis, t_txt, c_align,
                self.alpha_vis, self.alpha_txt, self.beta_bilin, self.lam_norm
            )
            out_lin = self.out_proj(fused)
            out = self.dropout_layer(out_lin)
            if valid is not None:
                out = _reorder(out.masked_fill(~valid[..., None], 0), order.argsort(1))
            new_state = {
                "conv_buf": new_conv_buf,
                "anchor_max": m_curr,
                "anchor_den": d_curr,
                "anchor_num": n_curr,
            }
            return out, new_state

        def _variable_grid_conv(self, v_raw, v_1d, valid):
            """按每行有效长度推导二维网格，批内各行的高度和宽度可不同。"""
            n = valid.sum(1, keepdim=True)
            height = n.double().sqrt().long().clamp_min(1)
            width = (n // height).clamp_min(1)
            pos = torch.arange(v_raw.shape[1], device=v_raw.device)[None, :]
            row, col = pos // width, pos % width
            conv = self.spatial_dw_conv2d
            pad = self.spatial_conv_kernel // 2
            result = conv.bias.to(v_raw.dtype)
            # 按核偏移遍历，避免生成 [B,L,K,K,D] 展开矩阵。
            for i in range(self.spatial_conv_kernel):
                y = row + i - pad
                for j in range(self.spatial_conv_kernel):
                    x = col + j - pad
                    good = (y >= 0) & (y < height) & (x >= 0) & (x < width)
                    src = (y * width + x).masked_fill(~good, 0)
                    value = _reorder(v_raw, src).masked_fill(~good[..., None], 0)
                    result = result + value * conv.weight[:, 0, i, j].to(v_raw.dtype)
            active = (height >= 2) & (width >= 2) & (row < height)
            return torch.where(active[..., None], result, v_1d)

        def forward_from_projected(
            self,
            v_raw: torch.Tensor,
            t_raw: torch.Tensor,
            grid_hw: Optional[Tuple[int, int]] = None,
            state: Optional[Dict[str, torch.Tensor]] = None,
            return_state: bool = False,
            causal: Optional[bool] = None,
            padding_mask: Optional[torch.Tensor] = None,
        ):
            if v_raw.ndim != 3 or t_raw.ndim != 3:
                raise ValueError("v_raw and t_raw must be 3D tensors")
            if v_raw.shape != t_raw.shape:
                raise ValueError(
                    f"v_raw and t_raw must have identical batch/sequence/feature shapes, "
                    f"got {tuple(v_raw.shape)} and {tuple(t_raw.shape)}"
                )
            use_causal = self.causal if causal is None else bool(causal)
            if use_causal or state is not None:
                out, new_state = self._forward_causal_projected(
                    v_raw, t_raw, state=state, padding_mask=padding_mask
                )
                if return_state:
                    return out, new_state
                return out

            B, L, D = v_raw.shape
            valid = _padding_mask(v_raw, padding_mask)
            if valid is not None:
                order = _compact_order(valid)
                v_raw = _reorder(v_raw.masked_fill(~valid[..., None], 0), order)
                t_raw = _reorder(t_raw.masked_fill(~valid[..., None], 0), order)
                valid = valid.gather(1, order)
            v_1d = self.spatial_dw_conv(v_raw.transpose(1, 2))[..., :L].transpose(1, 2)

            # Infer 2D spatial patch grid (H_g, W_g) when grid_hw is not explicitly passed
            if grid_hw is not None:
                H_g, W_g = int(grid_hw[0]), int(grid_hw[1])
                if H_g <= 0 or W_g <= 0 or H_g * W_g > L:
                    raise ValueError(
                        f"grid_hw={(H_g, W_g)} must be positive and fit within sequence length {L}"
                    )
            else:
                H_g = max(int(math.isqrt(L)), 1)
                W_g = max(L // H_g, 1)
            L_2d = H_g * W_g

            if valid is not None and grid_hw is None:
                v_vis = F.silu(0.5 * (self._variable_grid_conv(v_raw, v_1d, valid) + v_1d))
            elif L_2d >= 4 and H_g >= 2 and W_g >= 2:
                v_patch_2d = v_raw[:, :L_2d, :].transpose(1, 2).contiguous().view(B, D, H_g, W_g)
                v_conv_2d = self.spatial_dw_conv2d(v_patch_2d)[..., :H_g, :W_g].contiguous().view(B, D, L_2d).transpose(1, 2)
                if L_2d < L:
                    v_2d_full = torch.cat([v_conv_2d, v_1d[:, L_2d:, :]], dim=1)
                else:
                    v_2d_full = v_conv_2d
                v_vis = F.silu(0.5 * (v_2d_full + v_1d))
            else:
                v_vis = F.silu(v_1d)

            t_txt = F.silu(t_raw)

            scale = self.d_model ** -0.5
            acc_dt = torch.float64 if v_raw.dtype == torch.float64 else torch.float32
            v_vis_a = v_vis.to(acc_dt)
            t_txt_a = t_txt.to(acc_dt)
            anchors_a = self.cross_modal_anchors.to(acc_dt)
            joint_kv_a = 0.5 * (v_vis_a + t_txt_a)
            scores = torch.einsum("rd,bld->brl", anchors_a, joint_kv_a) * scale
            if valid is not None:
                scores = scores.masked_fill(~valid[:, None], -torch.inf)
                scores = scores.masked_fill(~valid.any(1)[:, None, None], 0)
            attn_pool = F.softmax(scores, dim=-1)
            if valid is not None:
                attn_pool = attn_pool.masked_fill(~valid[:, None], 0)
            z_anchors = torch.einsum("brl,bld->brd", attn_pool, v_vis_a)
            attn_bc = F.softmax(
                torch.einsum("bld,brd->blr", t_txt_a, z_anchors) * scale,
                dim=-1,
            )
            c_align = torch.einsum("blr,brd->bld", attn_bc, z_anchors).to(v_raw.dtype)

            fused = FusedCrossModalBilinearGateFunction.apply(
                v_vis, t_txt, c_align,
                self.alpha_vis, self.alpha_txt, self.beta_bilin, self.lam_norm
            )
            out = self.dropout_layer(self.out_proj(fused))
            if valid is not None:
                out = _reorder(out.masked_fill(~valid[..., None], 0), order.argsort(1))
            return (out, None) if return_state else out

        def forward(
            self,
            x: torch.Tensor,
            grid_hw: Optional[Tuple[int, int]] = None,
            state: Optional[Dict[str, torch.Tensor]] = None,
            return_state: bool = False,
            causal: Optional[bool] = None,
            padding_mask: Optional[torch.Tensor] = None,
        ):
            if self.in_proj is None:
                raise RuntimeError(
                    "CrossModalVisionLanguageFusionSubOp was constructed with has_in_proj=False; "
                    "call forward_from_projected(v_raw, t_raw) instead."
                )
            padding_mask = _padding_mask(x, padding_mask)
            if padding_mask is not None:
                x = x.masked_fill(~padding_mask[..., None], 0)
            vt_proj = self.in_proj(x)
            v_raw, t_raw = vt_proj.chunk(2, dim=-1)
            return self.forward_from_projected(
                v_raw,
                t_raw,
                grid_hw=grid_hw,
                state=state,
                return_state=return_state,
                causal=causal,
                padding_mask=padding_mask,
            )

        def forward_step(
            self,
            x_t: torch.Tensor,
            state: Optional[Dict[str, torch.Tensor]] = None,
            padding_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            """
            Single-token causal incremental step for `CrossModalVisionLanguageFusionSubOp`.
            Accepts `x_t` of shape `[B, D]` or `[B, 1, D]` and returns `(out_t, new_state)`.
            """
            squeeze_seq = x_t.ndim == 2
            x_seq = x_t.unsqueeze(1) if squeeze_seq else x_t
            if state is None:
                state = self.init_state(x_seq.shape[0], device=x_seq.device, dtype=x_seq.dtype)
            out_seq, new_state = self.forward(
                x_seq, state=state, return_state=True, causal=True, padding_mask=padding_mask
            )
            out_t = out_seq.squeeze(1) if squeeze_seq else out_seq
            return out_t, new_state


    class HeterogeneousProposerOp(nn.Module):
        """
        Vision-Language Optimized Mixture-of-Architectures Proposer Operator.
        Actively wires `proposer_mode`, `spatial_conv_kernel`, `conv_kernel_size`,
        `num_refinement_steps`, `share_refinement_weights`, `enable_adaptive_halting`,
        `halting_threshold`, and `dropout`.
        """

        def __init__(self, config: MoAOperatorConfig):
            super().__init__()
            _validate_d_model_n_heads(config.d_model, config.n_heads)
            self.config = config
            self.num_proposers = config.num_proposers
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads
            self.d_ffn = config.d_ffn

            if config.proposer_mode == "homogeneous":
                self.branch_kinds: List[int] = [1 for _ in range(self.num_proposers)]
            else:
                self.branch_kinds = [i % 4 for i in range(self.num_proposers)]

            self.in_slice_dims: List[int] = []
            for kind in self.branch_kinds:
                if kind == 0:
                    self.in_slice_dims.append(3 * config.d_model)
                elif kind in (1, 2):
                    self.in_slice_dims.append(2 * config.d_model)
                else:
                    self.in_slice_dims.append(2 * config.d_ffn)

            self.fused_in_proj = nn.Linear(
                config.d_model, sum(self.in_slice_dims), bias=False
            )

            self.attn_q_norms = nn.ModuleDict()
            self.attn_k_norms = nn.ModuleDict()
            self.attn_out_projs = nn.ModuleDict()
            self.vl_fusion_branches = nn.ModuleDict()
            self.conv_dw = nn.ModuleDict()
            self.conv_out_projs = nn.ModuleDict()
            self.mlp_down_projs = nn.ModuleDict()

            for i, kind in enumerate(self.branch_kinds):
                key = str(i)
                if kind == 0:
                    self.attn_q_norms[key] = RMSNorm(self.d_head)
                    self.attn_k_norms[key] = RMSNorm(self.d_head)
                    self.attn_out_projs[key] = nn.Linear(config.d_model, config.d_model, bias=False)
                elif kind == 1:
                    self.vl_fusion_branches[key] = CrossModalVisionLanguageFusionSubOp(
                        config.d_model,
                        num_anchors=config.num_cross_modal_anchors,
                        alpha_vis_init=config.alpha_vis_init,
                        alpha_txt_init=config.alpha_txt_init,
                        beta_bilinear_init=config.beta_bilinear_init,
                        lam_norm=config.lam_cm_norm,
                        spatial_conv_kernel=config.spatial_conv_kernel,
                        dropout=config.dropout,
                        has_in_proj=False,
                    )
                elif kind == 2:
                    self.conv_dw[key] = nn.Conv1d(
                        config.d_model,
                        config.d_model,
                        kernel_size=config.conv_kernel_size,
                        padding=config.conv_kernel_size - 1,
                        groups=config.d_model,
                    )
                    self.conv_out_projs[key] = nn.Linear(config.d_model, config.d_model, bias=False)
                else:
                    self.mlp_down_projs[key] = nn.Linear(config.d_ffn, config.d_model, bias=False)

            # Iterative refinement & adaptive halting layers
            num_extra_steps = max(config.num_refinement_steps - 1, 0)
            if config.share_refinement_weights and num_extra_steps > 0:
                shared_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                self.refinement_projs = nn.ModuleList([shared_proj for _ in range(num_extra_steps)])
            else:
                self.refinement_projs = nn.ModuleList(
                    [nn.Linear(config.d_model, config.d_model, bias=False) for _ in range(num_extra_steps)]
                )
            self.halting_gate = nn.Linear(config.d_model, 1, bias=True)
            self.dropout_layer = nn.Dropout(config.dropout)

            self.vectorized_branch_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.branch_scale = nn.Parameter(
                torch.ones(1, self.num_proposers, 1, config.d_model)
            )

        def _single_pass(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
            B, L, D = x.shape
            fused_in = self.fused_in_proj(x)
            branch_slices = torch.split(fused_in, self.in_slice_dims, dim=-1)

            raw_outputs: List[torch.Tensor] = []
            for i, (kind, s_in) in enumerate(zip(self.branch_kinds, branch_slices)):
                key = str(i)
                if kind == 0:
                    qkv = s_in.view(B, L, 3, self.n_heads, self.d_head)
                    q, k, v = qkv.unbind(dim=2)
                    q = self.attn_q_norms[key](q).transpose(1, 2)
                    k = self.attn_k_norms[key](k).transpose(1, 2)
                    v = v.transpose(1, 2)
                    visible = None if valid is None else valid[:, None, None, :]
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=visible, is_causal=False)
                    out = out.transpose(1, 2).contiguous().view(B, L, D)
                    raw_outputs.append(self.attn_out_projs[key](out))
                elif kind == 1:
                    v_raw, t_raw = s_in.chunk(2, dim=-1)
                    raw_outputs.append(
                        self.vl_fusion_branches[key].forward_from_projected(v_raw, t_raw, padding_mask=valid)
                    )
                elif kind == 2:
                    u_c, gate_c = s_in.chunk(2, dim=-1)
                    u_conv = self.conv_dw[key](u_c.transpose(1, 2))[..., :L].transpose(1, 2)
                    raw_outputs.append(
                        self.conv_out_projs[key](F.silu(u_conv) * F.silu(gate_c))
                    )
                else:
                    gate_m, up_m = s_in.chunk(2, dim=-1)
                    raw_outputs.append(
                        self.mlp_down_projs[key](F.silu(gate_m) * up_m)
                    )

            stacked = torch.stack(raw_outputs, dim=1)
            if valid is not None:
                stacked = stacked.masked_fill(~valid[:, None, :, None], 0)
            return self.dropout_layer(self.vectorized_branch_norm(stacked) * self.branch_scale)

        def forward(
            self, x: torch.Tensor, *, halting_target: Optional[torch.Tensor] = None,
            padding_mask: Optional[torch.Tensor] = None,
        ):
            """训练时连续加权，推理时按阈值停止。默认只返回提议张量。

            训练时可传入 [B,L,1] 的目标线性得分，额外返回各轮平均平方损失。
            """
            if halting_target is not None:
                if not (self.training and self.config.enable_adaptive_halting and self.refinement_projs):
                    raise ValueError("停止门辅助损失要求启用自适应停止且训练时至少有一轮细化")
                if halting_target.shape != (*x.shape[:2], 1):
                    raise ValueError("halting_target 应为 [B,L,1] 的线性得分")
            valid = _padding_mask(x, padding_mask)
            if valid is not None:
                order = _compact_order(valid)
                x = _reorder(x.masked_fill(~valid[..., None], 0), order)
                if halting_target is not None:
                    halting_target = _reorder(halting_target.masked_fill(~valid[..., None], 0), order)
                valid = valid.gather(1, order)
            proposals = self._single_pass(x, valid)
            losses = []
            active = None
            for ref_proj in self.refinement_projs:
                mean_prop = proposals.mean(dim=1)
                if not self.config.enable_adaptive_halting:
                    refined_x = x + 0.25 * F.silu(ref_proj(mean_prop))
                    proposals = 0.5 * proposals + 0.5 * self._single_pass(refined_x, valid)
                    continue

                score = self.halting_gate(mean_prop)
                if self.training:
                    if halting_target is not None:
                        error = (score - halting_target).square()
                        if valid is not None:
                            losses.append(error.masked_fill(~valid[..., None], 0).sum() / valid.sum().clamp_min(1))
                        else:
                            losses.append(error.mean())
                    # 累积继续细化的概率，使主任务损失也能训练停止门。
                    keep = torch.sigmoid(-score)
                    active = keep if active is None else active * keep
                else:
                    keep = torch.sigmoid(score) < self.config.halting_threshold
                    active = keep if active is None else active & keep
                    if not active.is_cuda and not active.any():
                        break
                refined_x = x + active * F.silu(ref_proj(mean_prop))
                updated = 0.5 * proposals + 0.5 * self._single_pass(refined_x, valid)
                if self.training:
                    proposals = torch.lerp(proposals, updated, active.unsqueeze(1).to(proposals.dtype))
                else:
                    proposals = torch.where(active.unsqueeze(1), updated, proposals)
            if valid is not None:
                proposals = _reorder(proposals, order.argsort(1))
            if halting_target is not None:
                return proposals, torch.stack(losses).mean()
            return proposals


    class CrossProposalAggregatorOp(nn.Module):
        def __init__(self, config: MoAOperatorConfig):
            super().__init__()
            _validate_d_model_n_heads(config.d_model, config.n_heads)
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads
            self.num_proposers = config.num_proposers
            self.top_k = max(min(int(config.top_k_proposers), config.num_proposers), 1)
            self.mode = config.aggregator_mode
            self.dropout_layer = nn.Dropout(config.dropout)

            if self.mode == "cross_attention":
                self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                self.kv_proj = nn.Linear(config.d_model, 2 * config.d_model, bias=False)
                self.proposer_id_emb = nn.Parameter(
                    torch.randn(1, config.num_proposers, 1, config.d_model) * 0.02
                )
                self.learnable_temp = nn.Parameter(torch.ones(1, config.n_heads, 1, 1))
                self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            elif self.mode == "sparse_router":
                self.router_query = nn.Linear(config.d_model, config.d_model, bias=False)
                self.router_key = nn.Linear(config.d_model, config.d_model, bias=False)
                self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            else:
                concat_dim = config.num_proposers * config.d_model
                self.gate_proj = nn.Linear(concat_dim, config.d_model, bias=False)
                self.val_proj = nn.Linear(concat_dim, config.d_model, bias=False)
                self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        def forward(
            self, x: torch.Tensor, proposals: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
            B, N, L, D = proposals.shape
            k_eff = min(max(int(self.top_k), 1), N)
            aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
            metrics: Dict[str, torch.Tensor] = {}

            if self.mode == "cross_attention":
                p_tagged = proposals + self.proposer_id_emb[:, :N]
                q = self.q_proj(x).view(B * L, 1, self.n_heads, self.d_head).transpose(1, 2)
                p_blnd = p_tagged.permute(0, 2, 1, 3).contiguous()
                kv = self.kv_proj(p_blnd).view(B * L, N, 2, self.n_heads, self.d_head)
                k, v = [t.transpose(1, 2) for t in kv.unbind(dim=2)]
                scale = (self.d_head ** -0.5) * self.learnable_temp
                attn_weights = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
                agg = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, L, D)
                synthesized = self.dropout_layer(self.out_proj(agg))
                metrics["proposal_importance"] = (
                    attn_weights.view(B, L, self.n_heads, N).mean(dim=(0, 1, 2)).detach()
                )
            elif self.mode == "sparse_router":
                q_r = self.router_query(x) * (D ** -0.5)
                k_r = self.router_key(proposals)
                router_logits = torch.einsum("bld,bnld->bln", q_r, k_r)
                z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
                router_probs = F.softmax(router_logits, dim=-1)

                # Tie-aware symmetric Top-K selection
                top_k_vals, _ = torch.topk(router_logits, k=k_eff, dim=-1)
                v_thresh = top_k_vals[..., -1:]
                strict_mask = (router_logits > v_thresh + 1e-12).to(router_logits.dtype)
                tie_mask = ((router_logits - v_thresh).abs() <= 1e-12).to(router_logits.dtype)
                num_strict = strict_mask.sum(dim=-1, keepdim=True)
                num_tie = tie_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                rem_k = (float(k_eff) - num_strict).clamp(min=0.0)

                selection_mask = strict_mask + tie_mask * (rem_k / num_tie)
                max_l = router_logits.max(dim=-1, keepdim=True).values
                w_unnorm = selection_mask * torch.exp(router_logits - max_l)
                sparse_weights = w_unnorm / w_unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                f_i = selection_mask.mean(dim=(0, 1))
                P_i = router_probs.mean(dim=(0, 1))
                load_balance_loss = N * torch.sum(f_i * P_i)
                aux_loss = (
                    self.config.aux_loss_weight * load_balance_loss
                    + self.config.z_loss_weight * z_loss
                )
                agg = torch.einsum("bln,bnld->bld", sparse_weights, proposals)
                synthesized = self.dropout_layer(self.out_proj(agg))
                metrics["proposal_importance"] = f_i.detach()
            else:
                p_concat = proposals.permute(0, 2, 1, 3).contiguous().view(B, L, N * D)
                gated = F.silu(self.gate_proj(p_concat)) * self.val_proj(p_concat)
                synthesized = self.dropout_layer(self.out_proj(gated))
                metrics["proposal_importance"] = torch.full(
                    (N,), 1.0 / N, device=x.device, dtype=x.dtype
                )
            return synthesized, aux_loss, metrics


    def _build_moa_mask_torch(
        l_q: int,
        l_k: int,
        n_heads: int,
        pos_offset: int,
        window_size: int,
        num_sinks: int,
        dilation: int,
        device: torch.device,
        batch_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """返回 [H,L_q,L_k] 掩码。各样本缓存长度不同时增加批次维。"""
        q_pos = torch.arange(l_q, device=device)[:, None]
        q_pos = q_pos + (pos_offset if batch_offsets is None else batch_offsets[:, None, None])
        k_pos = torch.arange(l_k, device=device)[None, :]  # [1, L_k]
        diff = q_pos - k_pos
        causal = diff >= 0

        m0 = causal & (diff < window_size)
        m1 = causal & ((k_pos < num_sinks) | (diff < window_size))
        m2 = causal & (((diff % dilation) == 0) & (diff < window_size * dilation))
        m3 = causal
        patterns = torch.stack([m0, m1, m2, m3], dim=0)  # [4, L_q, L_k]
        h_idx = torch.arange(n_heads, device=device) % 4
        return patterns[h_idx] if batch_offsets is None else patterns[h_idx].transpose(0, 1)

    class _FusedMixtureOfAttentionFunction(torch.autograd.Function):
        """
        Dispatches Heterogeneous Mixture-of-Attention (4 per-head sparsity patterns:
        sliding window, sink + window, dilated window, full causal) to zero-atomic
        tiled block-sparse FlashAttention-2 Triton forward and backward kernels
        (`_moa_heterogeneous_attn_fwd_kernel`, `_moa_heterogeneous_attn_bwd_dq_kernel`,
        `_moa_heterogeneous_attn_bwd_dkv_kernel`), with full fp64 / fp32 / fp16 / bf16
        support and runtime-length incremental KV-cache `pos_offset`.
        """

        @staticmethod
        def forward(
            ctx,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            pos_offset: int,
            window_size: int,
            num_sinks: int,
            dilation: int,
            batch_offsets: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            B, H, L_q, D_h = q.shape
            L_k = k.shape[2]
            scale = 1.0 / math.sqrt(D_h)
            ctx.pos_offset = int(pos_offset)
            ctx.window_size = int(window_size)
            ctx.num_sinks = int(num_sinks)
            ctx.dilation = max(int(dilation), 1)
            ctx.scale = scale

            block_dh = max(16, 1 << (D_h - 1).bit_length()) if D_h > 0 else 16
            can_triton = (
                HAS_TRITON
                and q.is_cuda
                and L_q > 0
                and L_k > 0
                and not (q.dtype == torch.float64 and block_dh >= 256)
            )

            if can_triton:
                q_c = q.contiguous()
                k_c = k.contiguous()
                v_c = v.contiguous()
                is_fp64 = bool(q.dtype == torch.float64)
                use_ieee = bool(q.dtype in (torch.float32, torch.float64))
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32
                scale_t = _get_moa_op_const(scale, acc_dtype, q.device)
                bm, bn, stages, warps = _moa_attn_block_cfg(
                    q.dtype, block_dh, L_q, backward=False
                )

                out = torch.empty_like(q_c, memory_format=torch.contiguous_format)
                lse = torch.empty((B * H * L_q,), device=q.device, dtype=acc_dtype)

                _moa_heterogeneous_attn_fwd_kernel[(triton.cdiv(L_q, bm), B * H)](
                    q_c, k_c, v_c, scale_t, out, lse,
                    ctx.pos_offset,
                    H,
                    L_q,
                    L_k,
                    ctx.window_size,
                    ctx.num_sinks,
                    batch_offsets,
                    D_HEAD=D_h,
                    DILATION=ctx.dilation,
                    BLOCK_DH=block_dh,
                    BM=bm,
                    BN=bn,
                    IEEE=use_ieee,
                    ACC=tl_acc,
                    FP64=is_fp64,
                    num_stages=stages,
                    num_warps=warps,
                )
                ctx.save_for_backward(q_c, k_c, v_c, out, lse, batch_offsets)
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            q_a = q.to(acc_dtype)
            k_a = k.to(acc_dtype)
            v_a = v.to(acc_dtype)
            mask_slice = _build_moa_mask_torch(
                L_q, L_k, H, ctx.pos_offset, ctx.window_size, ctx.num_sinks, ctx.dilation,
                device=q.device, batch_offsets=batch_offsets,
            )
            scores = torch.matmul(q_a, k_a.transpose(-1, -2)) * scale
            scores_m = torch.where(
                mask_slice, scores, torch.full_like(scores, -1.0e30)
            )
            m_q = scores_m.max(dim=-1, keepdim=True).values
            w_qk = torch.where(
                mask_slice, torch.exp(scores_m - m_q), torch.zeros_like(scores_m)
            )
            l_q = w_qk.sum(dim=-1, keepdim=True)
            safe_l = torch.where(l_q > 0.0, l_q, torch.ones_like(l_q))
            probs = torch.where(l_q > 0.0, w_qk / safe_l, torch.zeros_like(w_qk))
            out_a = torch.matmul(probs, v_a)
            out = out_a.to(q.dtype)
            ctx.save_for_backward(q_a, k_a, v_a, probs, out_a)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_triton", False) and grad_out.is_cuda:
                q_c, k_c, v_c, out_c, lse, batch_offsets = ctx.saved_tensors
                B, H, L_q, D_h = q_c.shape
                L_k = k_c.shape[2]
                is_fp64 = bool(q_c.dtype == torch.float64)
                use_ieee = bool(q_c.dtype in (torch.float32, torch.float64))
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32
                scale_t = _get_moa_op_const(ctx.scale, acc_dtype, q_c.device)
                block_dh = max(16, triton.next_power_of_2(D_h))
                bm, bn, stages, warps = _moa_attn_block_cfg(
                    q_c.dtype, block_dh, L_q, backward=True
                )
                bm_kv, bn_kv = bn, bm

                dout_c = grad_out.to(q_c.dtype).contiguous()
                delta = torch.empty((B * H * L_q,), device=q_c.device, dtype=acc_dtype)
                dq = torch.empty_like(q_c, memory_format=torch.contiguous_format)
                dk = torch.empty_like(k_c, memory_format=torch.contiguous_format)
                dv = torch.empty_like(v_c, memory_format=torch.contiguous_format)

                _moa_heterogeneous_attn_bwd_dq_kernel[(triton.cdiv(L_q, bm), B * H)](
                    dout_c, out_c, q_c, k_c, v_c, scale_t, lse,
                    delta, dq,
                    ctx.pos_offset,
                    H,
                    L_q,
                    L_k,
                    ctx.window_size,
                    ctx.num_sinks,
                    batch_offsets,
                    D_HEAD=D_h,
                    DILATION=ctx.dilation,
                    BLOCK_DH=block_dh,
                    BM=bm,
                    BN=bn,
                    IEEE=use_ieee,
                    ACC=tl_acc,
                    FP64=is_fp64,
                    num_stages=stages,
                    num_warps=warps,
                )
                _moa_heterogeneous_attn_bwd_dkv_kernel[(triton.cdiv(L_k, bn_kv), B * H)](
                    dout_c, q_c, k_c, v_c, scale_t, lse, delta,
                    dk, dv,
                    ctx.pos_offset,
                    H,
                    L_q,
                    L_k,
                    ctx.window_size,
                    ctx.num_sinks,
                    batch_offsets,
                    D_HEAD=D_h,
                    DILATION=ctx.dilation,
                    BLOCK_DH=block_dh,
                    BM=bm_kv,
                    BN=bn_kv,
                    IEEE=use_ieee,
                    ACC=tl_acc,
                    FP64=is_fp64,
                    num_stages=stages,
                    num_warps=warps,
                )
                return (dq, dk, dv, None, None, None, None, None)[:len(ctx.needs_input_grad)]

            q_a, k_a, v_a, probs, out_a = ctx.saved_tensors
            dout_a = grad_out.to(q_a.dtype)
            dp = torch.matmul(dout_a, v_a.transpose(-1, -2))
            delta = (dout_a * out_a).sum(dim=-1, keepdim=True)
            ds = probs * (dp - delta) * ctx.scale
            dq = torch.matmul(ds, k_a).to(grad_out.dtype)
            dk = torch.matmul(ds.transpose(-1, -2), q_a).to(grad_out.dtype)
            dv = torch.matmul(probs.transpose(-1, -2), dout_a).to(grad_out.dtype)
            return (dq, dk, dv, None, None, None, None, None)[:len(ctx.needs_input_grad)]


    class MixtureOfAttentionOp(nn.Module):
        def __init__(self, config: MoAOperatorConfig):
            super().__init__()
            _validate_d_model_n_heads(config.d_model, config.n_heads)
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads
            self.window_size = config.sliding_window_size
            self.num_sinks = config.num_sink_tokens
            self.dilation = config.dilation_stride
            self.dropout = config.dropout

            self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.head_gate = nn.Linear(config.d_model, config.n_heads, bias=True)
            self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.out_dropout = nn.Dropout(config.dropout)

        def init_kv_cache(
            self,
            batch_size: int = 1,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            max_cache_len: Optional[int] = None,
        ) -> Dict[str, Any]:
            """Initialize incremental KV-cache dictionary for Mixture-of-Attention decoding.

            Because heterogeneous heads include Full Causal (pattern 3) and Sink (pattern 1)
            attention, the cache retains full prefix history by default instead of silently
            truncating to ``window_size``. Set ``max_cache_len`` to enforce an explicit hard
            memory budget.
            """
            cache_dev = torch.device(device) if device is not None else None
            cache_dt = dtype
            if cache_dev is not None or cache_dt is not None:
                eff_dev = self.qkv_proj.weight.device if cache_dev is None else cache_dev
                eff_dt = self.qkv_proj.weight.dtype if cache_dt is None else cache_dt
                k_init: Optional[torch.Tensor] = torch.empty(
                    (batch_size, self.n_heads, 0, self.d_head), device=eff_dev, dtype=eff_dt
                )
                v_init: Optional[torch.Tensor] = torch.empty(
                    (batch_size, self.n_heads, 0, self.d_head), device=eff_dev, dtype=eff_dt
                )
            else:
                k_init = None
                v_init = None
            cache: Dict[str, Any] = {
                "k": k_init,
                "v": v_init,
                "offset": 0,
                "batch_size": batch_size,
                "device": cache_dev,
                "dtype": cache_dt,
            }
            if max_cache_len is not None:
                if int(max_cache_len) <= 0:
                    raise ValueError(f"max_cache_len must be positive (got {max_cache_len}).")
                cache["max_cache_len"] = int(max_cache_len)
            return cache

        def forward(
            self,
            x: torch.Tensor,
            kv_cache: Optional[Dict[str, Any]] = None,
            return_state: bool = False,
            padding_mask: Optional[torch.Tensor] = None,
        ):
            """padding_mask 描述本次输入 [B,L]。历史有效位随缓存保留。"""
            B, L, D = x.shape
            valid = _padding_mask(x, padding_mask)
            if valid is not None:
                x = x.masked_fill(~valid[..., None], 0)
            qkv = self.qkv_proj(x).view(B, L, 3, self.n_heads, self.d_head)
            q, k_new, v_new = [t.transpose(1, 2).contiguous() for t in qkv.unbind(dim=2)]

            max_cache_len = None if kv_cache is None else kv_cache.get("max_cache_len")
            cache_dev = (
                None
                if kv_cache is None or kv_cache.get("device") is None
                else torch.device(kv_cache["device"])
            )
            cache_dt = None if kv_cache is None else kv_cache.get("dtype")

            if kv_cache is not None and kv_cache.get("k") is not None:
                k_prev = kv_cache["k"]
                v_prev = kv_cache.get("v")
                if k_prev.ndim != 4 or v_prev is None or v_prev.shape != k_prev.shape:
                    raise ValueError(
                        "MoA KV cache 'k' and 'v' must be matching 4D tensors."
                    )
                if (
                    k_prev.shape[0] != B
                    or k_prev.shape[1] != self.n_heads
                    or k_prev.shape[3] != self.d_head
                ):
                    raise ValueError(
                        f"MoA KV cache shape {tuple(k_prev.shape)} incompatible with "
                        f"(B={B}, H={self.n_heads}, D_h={self.d_head})."
                    )
                if cache_dev is None:
                    cache_dev = k_prev.device
                if cache_dt is None:
                    cache_dt = k_prev.dtype
                cached_len = int(k_prev.shape[2])
                if "offset" in kv_cache and kv_cache["offset"] is not None:
                    raw_offset = int(kv_cache["offset"])
                    if raw_offset != cached_len:
                        raise ValueError(
                            f"MoA KV cache offset ({raw_offset}) does not match "
                            f"cached length ({cached_len})."
                        )
                offset = cached_len
                L_total = cached_len + L
                if max_cache_len is not None and L_total > int(max_cache_len):
                    raise ValueError(
                        f"MoA KV cache overflow: length={L_total} exceeds max_cache_len={max_cache_len}"
                    )
                k_store = k_new.to(device=cache_dev, dtype=cache_dt)
                v_store = v_new.to(device=cache_dev, dtype=cache_dt)
                if cached_len > 0:
                    k = torch.cat([k_prev.to(device=cache_dev, dtype=cache_dt), k_store], dim=2)
                    v = torch.cat([v_prev.to(device=cache_dev, dtype=cache_dt), v_store], dim=2)
                else:
                    k, v = k_store, v_store
            else:
                offset = 0
                L_total = L
                if max_cache_len is not None and L_total > int(max_cache_len):
                    raise ValueError(
                        f"MoA KV cache overflow: length={L_total} exceeds max_cache_len={max_cache_len}"
                    )
                target_dev = k_new.device if cache_dev is None else cache_dev
                target_dt = k_new.dtype if cache_dt is None else cache_dt
                k = k_new.to(device=target_dev, dtype=target_dt)
                v = v_new.to(device=target_dev, dtype=target_dt)

            density = _compute_moa_density_fast(
                L_total, self.n_heads, self.window_size, self.num_sinks, self.dilation
            )
            k_attn = k.to(device=q.device, dtype=q.dtype)
            v_attn = v.to(device=q.device, dtype=q.dtype)
            # 有效键在前，因果约束使有效查询不可能读到尾部填充。
            # 缓存仍保持外部顺序，位置偏移按每行有效前缀长度计算。
            history = None if kv_cache is None else kv_cache.get("padding_mask")
            batch_offsets = None
            packed_mask = None
            if valid is not None or history is not None:
                if valid is None:
                    valid = torch.ones(B, L, device=q.device, dtype=torch.bool)
                if history is None:
                    history = torch.ones(B, offset, device=q.device, dtype=torch.bool)
                elif history.shape != (B, offset):
                    raise ValueError("KV cache padding_mask 长度或批次不匹配")
                else:
                    history = history.to(device=q.device, dtype=torch.bool)
                packed_mask = torch.cat((history, valid), dim=1)
                batch_offsets = history.sum(1, dtype=torch.int32)
                q_order = _compact_order(valid)
                kv_order = _compact_order(packed_mask)
                q = _reorder(q, q_order)
                k_attn = _reorder(k_attn, kv_order)
                v_attn = _reorder(v_attn, kv_order)
            out = _FusedMixtureOfAttentionFunction.apply(
                q, k_attn, v_attn, offset, self.window_size, self.num_sinks, self.dilation,
                batch_offsets,
            )
            if valid is not None:
                out = _reorder(out, q_order.argsort(1)).masked_fill(~valid[:, None, :, None], 0)

            gate_logits = self.head_gate(x)
            gate = torch.sigmoid(gate_logits).transpose(1, 2).unsqueeze(-1)
            out = (out * gate).transpose(1, 2).contiguous().view(B, L, D)
            out_proj = self.out_dropout(self.out_proj(out))

            if return_state or kv_cache is not None:
                new_cache: Dict[str, Any] = {
                    "k": k,
                    "v": v,
                    "offset": L_total,
                    "batch_size": B,
                    "device": cache_dev,
                    "dtype": cache_dt,
                }
                if packed_mask is not None:
                    new_cache["padding_mask"] = packed_mask.to(k.device)
                if max_cache_len is not None:
                    new_cache["max_cache_len"] = int(max_cache_len)
                if return_state:
                    return out_proj, new_cache, density
            return out_proj, density

        def forward_step(
            self,
            x_t: torch.Tensor,
            kv_cache: Optional[Dict[str, Any]] = None,
            padding_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, Any], float]:
            """
            Single-token incremental autoregressive decoding step with heterogeneous MoA KV-cache.
            Accepts `x_t` of shape `[B, D]` or `[B, 1, D]` and returns `(out_t, new_cache, density)`.
            """
            squeeze_seq = x_t.ndim == 2
            x_seq = x_t.unsqueeze(1) if squeeze_seq else x_t
            if kv_cache is None:
                kv_cache = self.init_kv_cache(x_seq.shape[0], device=x_seq.device, dtype=x_seq.dtype)
            out_seq, new_cache, density = self.forward(
                x_seq, kv_cache=kv_cache, return_state=True, padding_mask=padding_mask
            )
            out_t = out_seq.squeeze(1) if squeeze_seq else out_seq
            return out_t, new_cache, density


# ==============================================================================
# 4. Vision-Language Cross-Modal Operator Suite Verification & Tie-Break Audit
# ==============================================================================


if not HAS_TORCH:
    class RMSNorm:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedCrossModalBilinearGateFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedCrossModalBilinearGateFunction.")

    class CrossModalVisionLanguageFusionSubOp:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CrossModalVisionLanguageFusionSubOp.")

    class HeterogeneousProposerOp:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate HeterogeneousProposerOp.")

    class CrossProposalAggregatorOp:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CrossProposalAggregatorOp.")

    class MixtureOfAttentionOp:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate MixtureOfAttentionOp.")


__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]
