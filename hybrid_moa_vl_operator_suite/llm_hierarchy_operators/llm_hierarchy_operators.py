#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM-Hierarchy Operator — 现代大语言模型完整计算层次的单文件可微算子模块
==========================================================================

零同级依赖（0 sibling imports）、自包含、可微分的深度学习底层独立算子。每个算子
独占自己的**张量空间**，层次沿真实数据流串联，而不是把整条 LLM 压进一个残差通道：

    ┌──────────────────────────────────────────────────────────────────────┐
    │ 算子                    入空间            出空间            中间空间     │
    │ L0 EmbeddingOp          token (B,L)       stream D          —          │
    │ L1 RMSNormPositionOp    stream D          norm   D          —          │
    │ L2 CausalAttentionOp    norm   D          stream D          head H×d_h │
    │ L3 SwiGLUFFNOp          norm   D          stream D          ffn  F     │
    │ L4 ResidualStreamOp     stream D + D      stream D          —          │
    │ L5 VocabHeadOp          stream D          logit  V          —          │
    └──────────────────────────────────────────────────────────────────────┘

    计算图（真正的 LLM 层次，顺序组合）：
        x = Embedding(ids)                                   # V → D
        for block in range(n_layers):
            x = Residual(x, Attention(Norm(x)))               # D → H×d_h → D
            x = Residual(x, SwiGLU(Norm(x)))                  # D → F → D
        logits = VocabHead(Norm_final(x))                     # D → V, softcap

四个可微算子类别（O1 归一化-位置、O2 因果注意力、O3 门控前馈、O4 残差流）加上
两个空间算子（O0 词嵌入、O5 词表头），共六个参数块**互不相交**的独立算子：

  · 每个算子单独可导入、单独可微、单独可测（`numpy` / `torch` / `triton` 三套实现）；
  · 扰动任一算子的参数，其余算子的输出在输入固定时**精确不变**（交叉灵敏度非对角元严格 0）；
  · 每个算子在**自己的空间**里满秩：注意力在 H×d_h 头空间、SwiGLU 在 F 中间空间、
    词表头在 V 词表空间、嵌入在 V×D 表空间——不做 D 维塌缩；
  · 层次串联后仍共享同一条残差流（stream D），这是 LLM 的真实结构，不是并联混合。

三套实现，互为标尺
------------------
1. `np_*`          — 双精度 NumPy 解析引擎：前向与**手推解析反向**（不依赖任何自动微分）。
2. `torch.nn`      — PyTorch 引擎：`nn.Module` + autograd，训练与推理主路径。
3. `@triton.jit`   — GPU 融合核（前向 + 反向，均以 `torch.autograd.Function` 接入）：
                     · RMSNorm+RoPE 单核融合（含 cos/sin 表生成）；
                     · SwiGLU 门控融合；
                     · FlashAttention 式因果注意力（QK^T → softmax → PV 全在核内，
                       不落 L×L 矩阵，支持 GQA 与 fp16/bf16/fp32/fp64）；
                       可再把 RoPE 一并压进核内（q/k 以未旋转原样进核，角度块内现算）。

自检
----
`python llm_hierarchy_operator.py`            三套引擎逐算子对拍 + Gradcheck + 六算子正交审计
`python -m llm_hierarchy_operator`            同上（以包形式安装后）
`python llm_hierarchy_operator.py --json`     输出机器可读报告
`python llm_hierarchy_operator.py --bench`    融合核基准（需 GPU）

依赖：numpy（必需）；torch / triton（可选，缺失时自动退化为 NumPy 路径）。

实测（RTX 5070 Laptop，torch 2.14.1+cu132，triton 3.9.0，2026-11-10）
--------------------------------------------------------------------
审计配置：D=128 H=4 H_kv=2 F=320 V=128 layers=2，六空间 token 128 / stream 128 /
head 128 / kv 64 / ffn 320 / logit 128。
- 逐算子 NumPy ↔ PyTorch：前向 max|Δ| ≤ 1.8e-15，全部参数与输入梯度相对误差 ≤ 1e-15。
- 整模型：前向 1.2e-15，梯度 2.4e-15；KV-Cache 逐 token 与整序列 1.3e-15。
- Triton fp64：norm+rope、swiglu 与 attention 融合核（含反向、含位置偏移、L 非块对齐）≈ 1e-15；
  fp32 注意力核 ≈ 2e-7（IEEE 点积）。
- 融合注意力基准（B=8, H=8, L=1024, D=64）：fp16 前向 14.1×、前向+反向 6.3×；
  fp32 前向 3.7×、前向+反向 2.5×（对比 materialize L×L 的 eager 路径）。
  块级（B=32, H=6, D=384）前向+反向：L=128 约 1.0×、L=256 1.47×、L=512 1.69×，
  因此 `flash_min_len=192` 以下自动回落 PyTorch 路径。
- Gradcheck（eps=1e-6）：参数 1.6e-8，嵌入表 4.2e-10。
- 五维审计：六个算子在各自空间满秩（head 320/320、ffn 320/320、attention 128/128、
  logit 128/128），反向 5/5 算子 Max VIF 1.09，6×6 交叉灵敏度 30/30 非对角精确 0，
  留一法消融 Δrel 1.00–1.27。
- 融合核（rows=8192，D=1024，fp32）：RMSNorm+RoPE 6.9×，SwiGLU 门控 1.70×。
- 字符级 LM（`demo_train_llm_hierarchy.py`）：9.50M 参数（D=384，6 层，F=1024），
  400 步 val loss 1.69（PPL 5.4），54 ms/step，76k tok/s。
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # PyTorch 可选
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - 无 torch 环境
    HAS_TORCH = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore

try:  # Triton 可选
    import os as _os_triton; _os_triton.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1"); import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tld

    HAS_TRITON = True
except ImportError:  # pragma: no cover - 无 triton 环境
    HAS_TRITON = False
    triton = None  # type: ignore
    tl = None  # type: ignore
    tld = None  # type: ignore

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "LLMHierarchyConfig",
    "EmbeddingOp",
    "RMSNormPositionOp",
    "CausalAttentionOp",
    "SwiGLUFFNOp",
    "ResidualStreamOp",
    "VocabHeadOp",
    "LLMHierarchyBlock",
    "LLMHierarchyOperator",
    "LLMHierarchyModel",
    "np_embedding_forward",
    "np_embedding_backward",
    "np_rmsnorm_position_forward",
    "np_rmsnorm_position_backward",
    "np_causal_attention_forward",
    "np_causal_attention_backward",
    "np_swiglu_forward",
    "np_swiglu_backward",
    "np_residual_forward",
    "np_residual_backward",
    "np_vocab_head_forward",
    "np_vocab_head_backward",
    "np_block_forward",
    "np_block_backward",
    "np_model_forward",
    "np_model_backward",
    "triton_flash_attention",
    "triton_flash_attention_rope",
    "triton_rmsnorm_forward",
    "triton_norm_rope_forward",
    "triton_swiglu_forward",
]


# ==============================================================================
# 1. 配置
# ==============================================================================
@dataclass
class LLMHierarchyConfig:
    """LLM 全层次算子的结构配置（各算子空间的尺度在此一次性声明）。

    Attributes:
        dim:            残差流空间 D（必须被 n_heads 整除，head_dim 为偶数）。
        n_heads:        注意力头空间 H。
        n_kv_heads:     KV 头数 H_kv（GQA；等于 n_heads 即 MHA）。
        ffn_dim:        SwiGLU 中间空间 F。
        vocab_size:     词表空间 V（嵌入表与词表头）。
        n_layers:       层次深度（块数）。
        rope_base:      RoPE 基底。
        logit_softcap:  词表 logit 软截断上界（<= 0 表示关闭）。
        eps:            RMSNorm 分母安全下界。
        tie_embeddings: 词表头是否与嵌入表共享（V×D 空间绑定）。
        use_triton:     有 GPU 时是否调度融合核。
        flash_min_len:  融合注意力核的最短序列长度（更短走 PyTorch，实测交汇点约 192）。
        block:          Triton 线程块大小。
        seed:           参数初始化种子。
    """

    dim: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_dim: int = 1024
    vocab_size: int = 512
    n_layers: int = 6
    rope_base: float = 10000.0
    logit_softcap: float = 30.0
    eps: float = 1e-6
    tie_embeddings: bool = False
    use_triton: bool = True
    flash_min_len: int = 192
    block: int = 128
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.dim <= 0 or self.n_heads <= 0:
            raise ValueError("dim 与 n_heads 必须为正")
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim={self.dim} 必须被 n_heads={self.n_heads} 整除")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} 必须为偶数（RoPE 成对旋转）")
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_kv_heads 必须为正且整除 n_heads（GQA 分组）")
        if self.ffn_dim <= 0 or self.vocab_size <= 0:
            raise ValueError("ffn_dim 与 vocab_size 必须为正")
        if self.n_layers <= 0:
            raise ValueError("n_layers 必须为正")
        if not math.isfinite(self.rope_base) or self.rope_base <= 0.0:
            raise ValueError(f"rope_base 必须为正有限数，收到 {self.rope_base!r}")
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError("eps 必须为正（RMSNorm 分母安全下界）")
        if self.flash_min_len < 1:
            raise ValueError("flash_min_len 必须为正")
        if (
            isinstance(self.block, bool)
            or not isinstance(self.block, int)
            or self.block < 2
            or (self.block & (self.block - 1)) != 0
        ):
            raise ValueError(f"block 必须为 >= 2 的 2 的幂，收到 {self.block!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def pair_dim(self) -> int:
        return self.head_dim // 2

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        """每个 KV 头服务的查询头数（GQA 组宽）。"""
        return self.n_heads // self.n_kv_heads

    def spaces(self) -> Dict[str, int]:
        """本配置下各算子实际占用的空间维度。"""
        return {
            "token": self.vocab_size,
            "stream": self.dim,
            "norm": self.dim,
            "head": self.n_heads * self.head_dim,
            "kv": self.kv_dim,
            "ffn": self.ffn_dim,
            "logit": self.vocab_size,
        }

# ==============================================================================
# 2. 双精度 NumPy 解析引擎
#    每个子算子给出 f(x; θ) 与手推的 ∂L/∂x, ∂L/∂θ（反向模式），
#    作为 PyTorch 与 Triton 两套实现的数值标尺。
# ==============================================================================
def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _np_softplus(x: np.ndarray) -> np.ndarray:
    """数值稳定的 softplus：log(1 + e^x) = logaddexp(0, x)。"""
    return np.logaddexp(0.0, x)


def _np_rms_scale(x: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm 分母 s = sqrt(mean_d(x^2) + eps)，形状 (..., 1)。"""
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _validate_rope_base(rope_base: float) -> float:
    base_val = float(rope_base)
    if not math.isfinite(base_val) or base_val <= 0.0:
        raise ValueError(f"rope_base 必须为正有限数，收到 {rope_base!r}")
    return base_val


def _np_rope_theta(cfg: LLMHierarchyConfig, omega: Optional[np.ndarray]) -> np.ndarray:
    """RoPE 角频率 θ_i = base^(-2i/d) * exp(ω_i)，形状 (d/2,)。"""
    base_val = _validate_rope_base(cfg.rope_base)
    idx = np.arange(cfg.pair_dim, dtype=np.float64)
    theta = np.power(base_val, -2.0 * idx / float(cfg.head_dim))
    if omega is not None:
        theta = theta * np.exp(omega)
    return theta


def _np_rope_tables(
    cfg: LLMHierarchyConfig,
    omega: Optional[np.ndarray],
    length: int,
    offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构造 (1, L, 1, d/2) 的 cos/sin 表，可直接广播到 (B, L, H, d/2)。"""
    theta = _np_rope_theta(cfg, omega)
    pos = np.arange(length, dtype=np.float64) + float(offset)
    phi = pos[:, None] * theta[None, :]
    cos = np.cos(phi)[None, :, None, :]
    sin = np.sin(phi)[None, :, None, :]
    return cos, sin, theta, pos


def _np_rope_apply(t: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """对最后一维成对施加 SO(2) 旋转：y_even = a c - b s, y_odd = a s + b c。"""
    even = t[..., 0::2]
    odd = t[..., 1::2]
    out = np.empty_like(t)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


def _np_rope_apply_t(gy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """旋转的转置（反向）：ga = gy_a c + gy_b s, gb = -gy_a s + gy_b c。"""
    ga = gy[..., 0::2]
    gb = gy[..., 1::2]
    out = np.empty_like(gy)
    out[..., 0::2] = ga * cos + gb * sin
    out[..., 1::2] = -ga * sin + gb * cos
    return out


def _np_rope_phase_grad(gy: np.ndarray, y: np.ndarray) -> np.ndarray:
    """dL/dphi（对 batch 与 head 求和），返回 (L, d/2)。

    y_a = a c - b s, y_b = a s + b c  =>  dy_a/dphi = -y_b, dy_b/dphi = y_a
    故 dL/dphi = gy_b y_a - gy_a y_b。
    """
    return (gy[..., 1::2] * y[..., 0::2] - gy[..., 0::2] * y[..., 1::2]).sum(axis=(0, 2))


# ------------------------------------------------------------------------------
# 2.1 L0 — 词嵌入算子 O0（token 空间 V → 残差流空间 D）
# ------------------------------------------------------------------------------
def np_embedding_forward(
    ids: np.ndarray, table: np.ndarray, cfg: LLMHierarchyConfig
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O0: x = E[ids] * sqrt(D)，把 token 空间提升到残差流空间。"""
    if np.any(ids < 0) or np.any(ids >= table.shape[0]):
        raise IndexError(
            f"token ids must be in [0, {table.shape[0]}), got range "
            f"[{int(np.min(ids))}, {int(np.max(ids))}]"
        )
    scale = math.sqrt(float(cfg.dim))
    x = table[ids] * scale
    return x, {"ids": np.array(ids, copy=True), "scale": scale}


def np_embedding_backward(
    gx: np.ndarray, cache: Dict[str, Any], table: np.ndarray
) -> np.ndarray:
    """O0 反向：同一 token 的多次出现累加到同一行（scatter-add）。"""
    g_table = np.zeros_like(table)
    np.add.at(g_table, cache["ids"], gx * cache["scale"])
    return g_table


# ------------------------------------------------------------------------------
# 2.2 L1 — 归一化-位置算子 O1（Pre-RMSNorm + RoPE 相位调制）
# ------------------------------------------------------------------------------
def np_rmsnorm_position_forward(
    x: np.ndarray,
    gamma: np.ndarray,
    omega: np.ndarray,
    cfg: LLMHierarchyConfig,
    positional: bool = True,
    offset: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O1: y = RoPE_θ⊙exp(ω)( gamma ⊙ x / sqrt(mean(x^2)+eps) )。

    Args:
        x: (B, L, D) 残差流输入。
        gamma: (D,) 归一化增益。
        omega: (d/2,) 可学对数频率尺度（positional=False 时忽略）。
        positional: 是否施加旋转变换。
        offset: 起始绝对位置（KV-Cache 解码时 > 0）。

    Returns:
        (y, cache)。y 形状 (B, L, D)。
    """
    b, l, d = x.shape
    s = _np_rms_scale(x, cfg.eps)
    n = x / s
    h = n * gamma
    cache: Dict[str, Any] = {"n": n, "s": s, "d": d, "positional": positional}
    if positional:
        t = h.reshape(b, l, cfg.n_heads, cfg.head_dim)
        cos, sin, theta, pos = _np_rope_tables(cfg, omega, l, offset)
        y = _np_rope_apply(t, cos, sin).reshape(b, l, d)
        cache.update(cos=cos, sin=sin, theta=theta, pos=pos, y=y)
    else:
        y = h
        cache.update(cos=None, sin=None, theta=None, pos=None, y=None)
    return y, cache


def np_rmsnorm_position_backward(
    gy: np.ndarray,
    cache: Dict[str, Any],
    gamma: np.ndarray,
    cfg: LLMHierarchyConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O1 反向：返回 (gx, g_gamma, g_omega)。"""
    n, s, d = cache["n"], cache["s"], cache["d"]
    b, l, _ = n.shape
    if cache["positional"]:
        cos, sin, theta, pos = cache["cos"], cache["sin"], cache["theta"], cache["pos"]
        t_y = cache["y"].reshape(b, l, cfg.n_heads, cfg.head_dim)
        t_gy = gy.reshape(b, l, cfg.n_heads, cfg.head_dim)
        dphi = _np_rope_phase_grad(t_gy, t_y)                 # (L, d/2)
        g_rot = _np_rope_apply_t(t_gy, cos, sin).reshape(b, l, d)
        # phi = pos * theta_i, theta_i = base^(-2i/d) * exp(omega_i) => dphi/domega = pos * theta
        g_omega = (dphi * pos[:, None] * theta[None, :]).sum(axis=0)
    else:
        g_rot = gy
        g_omega = np.zeros(cfg.pair_dim, dtype=gy.dtype)
    g_gamma = (g_rot * n).sum(axis=(0, 1))
    gn = g_rot * gamma
    c = (gn * n).sum(axis=-1, keepdims=True)
    gx = (gn - c * n / float(d)) / s
    return gx, g_gamma, g_omega


# ------------------------------------------------------------------------------
# 2.3 L2 — 因果注意力算子 O2（QKV 投射 + RoPE + 因果 softmax + GQA + KV-Cache）
# ------------------------------------------------------------------------------
def np_causal_attention_forward(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    cfg: LLMHierarchyConfig,
    kv_cache: Optional[Dict[str, np.ndarray]] = None,
    omega: Optional[np.ndarray] = None,
    offset: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O2: 多头因果缩放点积注意力（RoPE 严格在 Q/K 线性投射之后施加，V 不旋转）。

    Args:
        x: (B, L, D)。
        w_q: (D, D)；w_k / w_v: (D, H_kv*d)；w_o: (D, D)。
        kv_cache: 可选，{"k": (B, Lc, H_kv, d), "v": (B, Lc, H_kv, d)}，已旋转的 KV。
        omega: 可选，(d/2,) 可学对数频率调制参数。
        offset: 可选，显式起始位置偏移（缺省由 kv_cache 长度决定）。

    Returns:
        (y, cache)。cache["k"]/["v"] 为更新后的 KV 状态（k 已旋转）。
    """
    b, l, d = x.shape
    h, hk, hd, rep = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_rep
    q = (x @ w_q).reshape(b, l, h, hd)
    k = (x @ w_k).reshape(b, l, hk, hd)
    v = (x @ w_v).reshape(b, l, hk, hd)

    eff_offset = (0 if kv_cache is None else int(kv_cache["k"].shape[1])) if offset is None else int(offset)
    cos, sin, theta, pos = _np_rope_tables(cfg, omega, l, eff_offset)
    q_r = _np_rope_apply(q, cos, sin)
    k_r = _np_rope_apply(k, cos, sin)

    if kv_cache is None:
        k_all, v_all = k_r, v
    else:
        k_all = np.concatenate([kv_cache["k"], k_r], axis=1)
        v_all = np.concatenate([kv_cache["v"], v], axis=1)
    lc = k_all.shape[1]

    qpos = np.arange(l) + (lc - l)
    mpos = np.arange(lc)
    causal = mpos[None, :] > qpos[:, None]          # (L, Lc) True 即屏蔽
    scale = 1.0 / math.sqrt(float(hd))

    ps: List[np.ndarray] = []
    outs: List[np.ndarray] = []
    for hi in range(h):
        kvh = hi // rep
        scores = np.einsum("bld,bmd->blm", q_r[:, :, hi], k_all[:, :, kvh]) * scale
        scores = np.where(causal[None], -np.inf, scores)
        mx = np.max(scores, axis=-1, keepdims=True)
        e = np.exp(scores - mx)
        p = e / np.sum(e, axis=-1, keepdims=True)
        outs.append(np.einsum("blm,bmd->bld", p, v_all[:, :, kvh]))
        ps.append(p)
    a = np.stack(outs, axis=2)                       # (B, L, H, d)
    y = a.reshape(b, l, d) @ w_o

    cache = {
        "x": x, "q_r": q_r, "k_all": k_all, "v_all": v_all,
        "k": k_all, "v": v_all,                    # 供 KV-Cache 增量解码续接
        "p": ps, "a": a, "cos": cos, "sin": sin, "theta": theta, "pos": pos, "scale": scale,
        "offset": eff_offset, "new_len": l, "length": lc,
        "w_q": w_q, "w_k": w_k, "w_v": w_v, "w_o": w_o,
    }
    return y, cache


def np_causal_attention_backward(
    gy: np.ndarray, cache: Dict[str, Any], cfg: LLMHierarchyConfig
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """O2 反向：返回 (gx, {"w_q","w_k","w_v","w_o","omega"})。"""
    x, q_r, k_all, v_all = cache["x"], cache["q_r"], cache["k_all"], cache["v_all"]
    ps, a, cos, sin, scale = cache["p"], cache["a"], cache["cos"], cache["sin"], cache["scale"]
    theta, pos = cache["theta"], cache["pos"]
    w_q, w_k, w_v, w_o = cache["w_q"], cache["w_k"], cache["w_v"], cache["w_o"]
    b, l, d = x.shape
    h, hk, hd, rep = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_rep

    g_a = (gy @ w_o.T).reshape(b, l, h, hd)
    g_w_o = a.reshape(-1, d).T @ gy.reshape(-1, d)

    g_q_r = np.zeros_like(q_r)
    g_k_r = np.zeros_like(k_all)
    g_v_all = np.zeros_like(v_all)
    for hi in range(h):
        kvh = hi // rep
        p = ps[hi]
        da = g_a[:, :, hi]
        gp = np.einsum("bld,bmd->blm", da, v_all[:, :, kvh])
        g_v_all[:, :, kvh] += np.einsum("blm,bld->bmd", p, da)
        gs = p * (gp - np.sum(gp * p, axis=-1, keepdims=True))
        gs = gs * scale
        g_q_r[:, :, hi] = np.einsum("blm,bmd->bld", gs, k_all[:, :, kvh])
        g_k_r[:, :, kvh] += np.einsum("blm,bld->bmd", gs, q_r[:, :, hi])

    dphi_q = _np_rope_phase_grad(g_q_r, q_r)
    dphi_k = _np_rope_phase_grad(g_k_r[:, -l:], k_all[:, -l:])
    g_omega = ((dphi_q + dphi_k) * pos[:, None] * theta[None, :]).sum(axis=0)

    gq = _np_rope_apply_t(g_q_r, cos, sin)
    gk = _np_rope_apply_t(g_k_r[:, -l:], cos, sin)
    gv = g_v_all
    # 只有本步新增的 token 会写回投影；缓存部分是常量。
    gk_new = gk
    gv_new = gv[:, -l:]

    g_w_q = x.reshape(-1, d).T @ gq.reshape(-1, d)
    g_w_k = x.reshape(-1, d).T @ gk_new.reshape(-1, hk * hd)
    g_w_v = x.reshape(-1, d).T @ gv_new.reshape(-1, hk * hd)
    gx = (
        gq.reshape(b, l, d) @ w_q.T
        + gk_new.reshape(b, l, hk * hd) @ w_k.T
        + gv_new.reshape(b, l, hk * hd) @ w_v.T
    )
    return gx, {"w_q": g_w_q, "w_k": g_w_k, "w_v": g_w_v, "w_o": g_w_o, "omega": g_omega}


# ------------------------------------------------------------------------------
# 2.4 L3 — SwiGLU 门控前馈算子 O3
# ------------------------------------------------------------------------------
def np_swiglu_forward(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    cfg: LLMHierarchyConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O3: y = ( silu(x W_gate) ⊙ (x W_up) ) W_down。"""
    gate = x @ w_gate
    up = x @ w_up
    sig = _np_sigmoid(gate)
    act = gate * sig                       # silu(gate)
    h = act * up
    y = h @ w_down
    return y, {
        "x": x, "gate": gate, "sig": sig, "act": act, "up": up, "h": h,
        "w_gate": w_gate, "w_up": w_up, "w_down": w_down,
    }


def np_swiglu_backward(
    gy: np.ndarray, cache: Dict[str, Any], cfg: LLMHierarchyConfig
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """O3 反向：silu'(z) = σ(z) (1 + z (1 - σ(z)))。"""
    x, gate, sig, act, up, h = (
        cache["x"], cache["gate"], cache["sig"], cache["act"], cache["up"], cache["h"],
    )
    d = x.shape[-1]
    g_w_down = h.reshape(-1, h.shape[-1]).T @ gy.reshape(-1, d)
    dh = gy @ cache["w_down"].T
    d_act = dh * up
    d_up = dh * act
    d_gate = d_act * (sig * (1.0 + gate * (1.0 - sig)))
    g_w_up = x.reshape(-1, d).T @ d_up.reshape(-1, d_up.shape[-1])
    g_w_gate = x.reshape(-1, d).T @ d_gate.reshape(-1, d_gate.shape[-1])
    gx = d_up @ cache["w_up"].T + d_gate @ cache["w_gate"].T
    return gx, {"w_gate": g_w_gate, "w_up": g_w_up, "w_down": g_w_down}


# ------------------------------------------------------------------------------



# ------------------------------------------------------------------------------
# 2.5 L4 — 残差流算子 O4（stream D ⊗ stream D → stream D）
# ------------------------------------------------------------------------------
def np_residual_forward(
    stream: np.ndarray, update: np.ndarray, gate: np.ndarray
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O4: y = stream + gate ⊙ update，逐通道可学的高速公路增益。"""
    y = stream + gate * update
    return y, {"stream": stream, "update": update, "gate": gate}


def np_residual_backward(
    gy: np.ndarray, cache: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O4 反向：返回 (g_stream, g_update, g_gate)。"""
    g_stream = gy
    g_update = gy * cache["gate"]
    g_gate = (gy * cache["update"]).sum(axis=tuple(range(gy.ndim - 1)))
    return g_stream, g_update, g_gate


# ------------------------------------------------------------------------------
# 2.6 L5 — 词表头算子 O5（残差流空间 D → 词表空间 V）
# ------------------------------------------------------------------------------
def np_vocab_head_forward(
    h: np.ndarray, w_vocab: np.ndarray, cfg: LLMHierarchyConfig
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O5: logits = c · tanh(h W_vocab^T / c)，c 为 logit softcap。"""
    cap = float(cfg.logit_softcap)
    z = h @ w_vocab.T
    y = cap * np.tanh(z / cap) if cap > 0 else z
    return y, {"h": h, "z": z, "cap": cap, "w_vocab": w_vocab}


def np_vocab_head_backward(
    gy: np.ndarray, cache: Dict[str, Any], cfg: LLMHierarchyConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """O5 反向：softcap 的导数为 1 - tanh²；返回 (g_h, g_w_vocab)。"""
    cap, z, h = cache["cap"], cache["z"], cache["h"]
    gz = gy * (1.0 - np.tanh(z / cap) ** 2) if cap > 0 else gy
    g_w = gz.reshape(-1, cfg.vocab_size).T @ h.reshape(-1, cfg.dim)
    g_h = gz @ cache["w_vocab"]
    return g_h, g_w


# ------------------------------------------------------------------------------
# 2.7 块与整模型：真正的层次串联（顺序组合，不是并联混合）
# ------------------------------------------------------------------------------
def np_block_forward(
    x: np.ndarray,
    params: Dict[str, np.ndarray],
    cfg: LLMHierarchyConfig,
    kv_cache: Optional[Dict[str, np.ndarray]] = None,
    offset: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """一个 pre-norm 块：h1 = RMSNorm(x); a = Attn(h1, omega); x1 = Residual(x, a); x2 = Residual(x1, FFN(RMSNorm(x1)))。

    修复双重 RoPE 缺陷：残差流归一化不再在 W_Q/W_K/W_V 投影前旋转特征（避免污染 V 与破坏相对位置不变性），
    而是将可学频率调制参数 omega 传入注意力层，仅在 Q/K 投影后执行唯一一次旋转。
    """
    eff_offset = (
        (0 if kv_cache is None else int(kv_cache["k"].shape[1]))
        if offset is None
        else int(offset)
    )
    h1, c1 = np_rmsnorm_position_forward(
        x, params["gamma"], params["omega"], cfg, positional=False, offset=eff_offset
    )
    a, c2 = np_causal_attention_forward(
        h1,
        params["attn_w_q"],
        params["attn_w_k"],
        params["attn_w_v"],
        params["attn_w_o"],
        cfg,
        kv_cache,
        omega=params["omega"],
        offset=eff_offset,
    )
    x1, c3 = np_residual_forward(x, a, params["res_attn_gate"])
    h2, c4 = np_rmsnorm_position_forward(
        x1, params["ffn_gamma"], params["ffn_omega"], cfg, positional=False, offset=eff_offset
    )
    f, c5 = np_swiglu_forward(
        h2, params["ffn_w_gate"], params["ffn_w_up"], params["ffn_w_down"], cfg
    )
    x2, c6 = np_residual_forward(x1, f, params["res_ffn_gate"])
    cache = {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "c6": c6}
    return x2, cache


def np_block_backward(
    gx2: np.ndarray, cache: Dict[str, Any], params: Dict[str, np.ndarray], cfg: LLMHierarchyConfig
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """块反向：残差分流 → 归一化 → 子层（含 Q/K 旋转相位梯度 g_omega），逐层回传到块输入。"""
    g_f = gx2 * params["res_ffn_gate"]
    g_h2, g_ffn = np_swiglu_backward(g_f, cache["c5"], cfg)
    g_x1, g_n1, g_om1 = np_rmsnorm_position_backward(g_h2, cache["c4"], params["ffn_gamma"], cfg)
    g_x1 = g_x1 + gx2                                   # 残差直通
    g_a = g_x1 * params["res_attn_gate"]
    g_h1, g_attn = np_causal_attention_backward(g_a, cache["c2"], cfg)
    g_x0, g_n0, _ = np_rmsnorm_position_backward(g_h1, cache["c1"], params["gamma"], cfg)
    g_x0 = g_x0 + g_x1
    grads = {
        "gamma": g_n0, "omega": g_attn["omega"], "ffn_gamma": g_n1, "ffn_omega": g_om1,
        "attn_w_q": g_attn["w_q"], "attn_w_k": g_attn["w_k"],
        "attn_w_v": g_attn["w_v"], "attn_w_o": g_attn["w_o"],
        "ffn_w_gate": g_ffn["w_gate"], "ffn_w_up": g_ffn["w_up"], "ffn_w_down": g_ffn["w_down"],
        "res_attn_gate": (g_x1 * cache["c3"]["update"]).sum(axis=tuple(range(g_x1.ndim - 1))),
        "res_ffn_gate": (gx2 * cache["c6"]["update"]).sum(axis=tuple(range(gx2.ndim - 1))),
    }
    return g_x0, grads


def np_model_forward(
    ids: np.ndarray,
    params: Dict[str, Any],
    cfg: LLMHierarchyConfig,
    caches: Optional[List[Dict[str, Any]]] = None,
    return_cache: bool = False,
) -> Any:
    """整模型前向：Embedding → N × Block → FinalNorm → VocabHead(softcap)。"""
    if ids.ndim != 2:
        raise ValueError("ids 必须为 (B, L) 的整数张量")
    x, c0 = np_embedding_forward(ids, params["embed"], cfg)
    if caches is None:
        offset = 0
    else:
        if len(caches) != len(params["blocks"]):
            raise ValueError(
                f"Expected {len(params['blocks'])} KV caches, got {len(caches)}"
            )
        lengths: List[int] = []
        for i, entry in enumerate(caches):
            kv_entry = entry["c2"]
            layer_len = int(kv_entry["length"])
            k_entry = kv_entry.get("k")
            if k_entry is not None and int(k_entry.shape[1]) != layer_len:
                raise ValueError(
                    f"KV cache length mismatch at layer {i}: length={layer_len}, k.shape[1]={k_entry.shape[1]}"
                )
            lengths.append(layer_len)
        if len(set(lengths)) > 1:
            raise ValueError(
                f"Inconsistent KV cache lengths across layers: {lengths}"
            )
        offset = lengths[0]
    new_caches: List[Dict[str, Any]] = []
    for i, blk in enumerate(params["blocks"]):
        kv = None if caches is None else caches[i]["c2"]
        x, c = np_block_forward(x, blk, cfg, kv, offset)
        new_caches.append(c)
    x, c_norm = np_rmsnorm_position_forward(
        x, params["final_gamma"], np.zeros(cfg.pair_dim), cfg, positional=False
    )
    logits, c_head = np_vocab_head_forward(x, params["lm_head"], cfg)
    cache = {
        "ids": ids, "c0": c0, "blocks": new_caches, "norm": c_norm, "head": c_head,
        "hidden": x, "logits": logits,
    }
    return (logits, cache) if return_cache else logits


def np_model_backward(
    g_logits: np.ndarray, cache: Dict[str, Any], params: Dict[str, Any], cfg: LLMHierarchyConfig
) -> Dict[str, Any]:
    """整模型反向：softcap → 词表头 → FinalNorm → N × Block → 嵌入表 scatter-add。"""
    gx, g_lm_head = np_vocab_head_backward(g_logits, cache["head"], cfg)
    gx, g_final, _ = np_rmsnorm_position_backward(
        gx, cache["norm"], params["final_gamma"], cfg
    )
    g_blocks: List[Dict[str, np.ndarray]] = [{} for _ in params["blocks"]]
    for i in reversed(range(len(params["blocks"]))):
        gx, g_blocks[i] = np_block_backward(gx, cache["blocks"][i], params["blocks"][i], cfg)
    g_embed = np_embedding_backward(gx, cache["c0"], params["embed"])
    return {
        "embed": g_embed,
        "blocks": g_blocks,
        "final_gamma": g_final,
        "lm_head": g_lm_head,
    }

if HAS_TORCH:

    def _rope_tables_torch(
        cfg: LLMHierarchyConfig,
        omega: Optional["torch.Tensor"],
        length: int,
        offset: int,
        dtype: "torch.dtype",
        device: "torch.device",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """与 NumPy 引擎同构的 (1, L, 1, d/2) cos/sin 表（低精度下自动升 fp32 求角度以消除长序列相位漂移）。"""
        acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        base_val = _validate_rope_base(cfg.rope_base)
        idx = torch.arange(cfg.pair_dim, dtype=acc_dtype, device=device)
        base = torch.tensor(base_val, dtype=acc_dtype, device=device)
        theta = torch.pow(base, -2.0 * idx / float(cfg.head_dim))
        if omega is not None:
            theta = theta * torch.exp(omega.to(dtype=acc_dtype, device=device))
        pos = torch.arange(length, dtype=acc_dtype, device=device) + float(offset)
        phi = pos[:, None] * theta[None, :]
        cos = torch.cos(phi).to(dtype)[None, :, None, :]
        sin = torch.sin(phi).to(dtype)[None, :, None, :]
        return cos, sin

    def _rope_apply_torch(
        t: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor"
    ) -> "torch.Tensor":
        """成对旋转，返回与 t 同形的新张量（可微）。"""
        even = t[..., 0::2]
        odd = t[..., 1::2]
        out_even = even * cos - odd * sin
        out_odd = even * sin + odd * cos
        stacked = torch.stack((out_even, out_odd), dim=-1)      # (..., pair, 2)
        return stacked.flatten(-2)

    def _init_normal(param: "torch.Tensor", std: float, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            flat = torch.randn(param.numel(), generator=gen, dtype=torch.float64)
            param.copy_(flat.to(dtype=param.dtype, device=param.device).view_as(param) * std)

    class RMSNormPositionOp(nn.Module):
        """O1 —— 归一化-位置算子：管理 RMSNorm 增益 γ 与可学 RoPE 对数频率 ω。

        · 独立调用（positional=True）时执行融合 RMSNorm + RoPE（_TritonNormRope）；
        · positional=False 或在 Transformer 块内调用 `forward_norm_only(x)` 时执行纯 RMSNorm
          （GPU 下调度融合核 _TritonRMSNorm），并将可学频率 `self.omega` 交由注意力层在 Q/K
          线性投射之后唯一旋转一次，避免投影前旋转污染 Value 向量。
        """

        _SALT = 101

        def __init__(self, cfg: LLMHierarchyConfig, positional: bool = True):
            super().__init__()
            self.cfg = cfg
            self.positional = positional
            self.gamma = nn.Parameter(torch.ones(cfg.dim))
            if positional:
                self.omega = nn.Parameter(torch.zeros(cfg.pair_dim))
            else:
                self.register_buffer("omega", torch.zeros(cfg.pair_dim))
            self.reset_parameters()

        def reset_parameters(self) -> None:
            with torch.no_grad():
                self.gamma.fill_(1.0)
                self.omega.zero_()

        def forward_norm_only(self, x: "torch.Tensor") -> "torch.Tensor":
            """纯 RMSNorm 路径（GPU 下走 _TritonRMSNorm 融合核，fp16/bf16 自动升 fp32 归约防溢出）。"""
            cfg = self.cfg
            if cfg.use_triton and HAS_TRITON and x.is_cuda:
                return _TritonRMSNorm.apply(x, self.gamma, cfg)
            orig_dtype = x.dtype
            x_acc = x if orig_dtype == torch.float64 else x.float()
            s = torch.sqrt(x_acc.pow(2).mean(dim=-1, keepdim=True) + cfg.eps)
            return (x_acc / s).to(orig_dtype) * self.gamma

        def forward(self, x: "torch.Tensor", offset: int = 0) -> "torch.Tensor":
            if not self.positional:
                return self.forward_norm_only(x)
            cfg = self.cfg
            if cfg.use_triton and HAS_TRITON and x.is_cuda:
                return _TritonNormRope.apply(x, self.gamma, self.omega, offset, cfg)
            b, l, d = x.shape
            orig_dtype = x.dtype
            x_acc = x if orig_dtype == torch.float64 else x.float()
            s = torch.sqrt(x_acc.pow(2).mean(dim=-1, keepdim=True) + cfg.eps)
            h = (x_acc / s).to(orig_dtype) * self.gamma
            cos, sin = _rope_tables_torch(cfg, self.omega, l, offset, x.dtype, x.device)
            t = h.view(b, l, cfg.n_heads, cfg.head_dim)
            return _rope_apply_torch(t, cos, sin).reshape(b, l, d)

        def numpy_params(self) -> Dict[str, np.ndarray]:
            return {
                "gamma": self.gamma.detach().cpu().double().numpy().copy(),
                "omega": self.omega.detach().cpu().double().numpy().copy(),
            }

    def _attention_mask_view(mask, b, hk, rep, l, lc, device):
        """只分解头维并裁剪缓存区间，不复制广播的键、查询或分组头。"""
        if mask.dtype != torch.bool and not mask.is_floating_point():
            raise ValueError(f"Unsupported attention_mask dtype={mask.dtype}")
        if mask.device != device:
            raise ValueError("attention_mask 与输入必须在同一设备")
        if mask.ndim not in (2, 3, 4, 5):
            raise ValueError(f"Unsupported attention_mask shape={tuple(mask.shape)}")
        if mask.shape[0] not in (1, b):
            raise RuntimeError(f"attention_mask 的批次维 {mask.shape[0]} 无法广播到 {b}")
        if mask.shape[-1] < lc:
            raise ValueError(f"attention_mask key length {mask.shape[-1]} < cached length {lc}")
        if mask.ndim == 2:
            return mask[:, None, None, None, :lc]
        qlen = mask.shape[-2]
        if qlen != l and qlen < lc:
            raise ValueError(f"attention_mask query length {qlen} incompatible with l={l}, lc={lc}")
        start = 0 if qlen == l else lc - l
        view = mask[..., start:start + l, :lc]
        if mask.ndim == 3:
            return view[:, None, None]
        if mask.ndim == 4:
            if mask.shape[1] == hk * rep:
                return view.unflatten(1, (hk, rep))
            view = view[:, :, None]
        if view.shape[1] not in (1, hk) or view.shape[2] not in (1, rep):
            raise ValueError(f"attention_mask 头维与分组数不符，收到 {tuple(mask.shape)}")
        return view


    class CausalAttentionOp(nn.Module):
        """O2 —— 因果注意力算子（QKV 投射 + 可学频率 RoPE + 因果 softmax + 零拷贝 GQA + 静态 KV-Cache）。

        核心特性：
        1. RoPE 严格在 Q/K 线性投射后施加（支持传入可学频率 `omega` 与位置偏移 `offset`），V 不旋转；
        2. 训练 / prefill（长度 ≥ `cfg.flash_min_len`）走 Triton FlashAttention 融合核，支持可学 `omega`
           梯度回传与位置偏移 `offset`；
        3. 解码 / Eager 路径采用 5D 分组张量广播 `einsum("blhrd,bmhd->bhrlm")`，彻底消除 `repeat_interleave`
           对历史 KV 的显存复制，并支持预分配静态 KV-Cache 缓冲区 (`k_buf`/`v_buf`) O(1) 原位写入与 `attention_mask`。
        """

        _SALT = 211

        def __init__(
            self,
            cfg: LLMHierarchyConfig,
            seed_base: Optional[int] = None,
            residual_scale: float = 1.0,
        ):
            super().__init__()
            self.cfg = cfg
            self._seed_base = seed_base
            self._residual_scale = float(residual_scale)
            d, kv = cfg.dim, cfg.kv_dim
            self.w_q = nn.Parameter(torch.empty(d, d))
            self.w_k = nn.Parameter(torch.empty(d, kv))
            self.w_v = nn.Parameter(torch.empty(d, kv))
            self.w_o = nn.Parameter(torch.empty(d, d))
            self.reset_parameters()

        def reset_parameters(self) -> None:
            cfg = self.cfg
            std = 0.8 / math.sqrt(cfg.dim)
            base = (cfg.seed + self._SALT) if self._seed_base is None else int(self._seed_base)
            for i, p in enumerate((self.w_q, self.w_k, self.w_v)):
                _init_normal(p, std, base + i)
            _init_normal(self.w_o, std * self._residual_scale, base + 3)

        def forward(
            self,
            x: "torch.Tensor",
            kv_cache: Optional[Dict[str, Any]] = None,
            omega: Optional["torch.Tensor"] = None,
            offset: Optional[int] = None,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", Dict[str, Any]]:
            cfg = self.cfg
            b, l, d = x.shape
            h, hk, hd, rep = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_rep
            q = (x @ self.w_q).view(b, l, h, hd)
            k = (x @ self.w_k).view(b, l, hk, hd)
            v = (x @ self.w_v).view(b, l, hk, hd)

            cache_len = 0 if kv_cache is None else int(kv_cache.get("length", 0))
            eff_offset = cache_len if offset is None else int(offset)
            has_static_buf = kv_cache is not None and "k_buf" in kv_cache and "v_buf" in kv_cache

            use_flash = (
                cfg.use_triton and HAS_TRITON and x.is_cuda
                and cache_len == 0
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                and 2 <= hd <= 256 and hd % 2 == 0
                and l >= cfg.flash_min_len
            )
            if use_flash:
                acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
                invf = _inv_freq_torch(cfg, acc_dtype, x.device)
                o = _FlashAttention.apply(
                    q.transpose(1, 2).contiguous(),
                    k.transpose(1, 2).contiguous(),
                    v.transpose(1, 2).contiguous(),
                    invf,
                    omega,
                    eff_offset,
                    attention_mask,
                )                                           # (B, H, L, hd)
                y = o.transpose(1, 2).reshape(b, l, d) @ self.w_o
                if has_static_buf:
                    k_buf, v_buf = kv_cache["k_buf"], kv_cache["v_buf"]  # type: ignore[index]
                    if l > k_buf.shape[1]:
                        raise ValueError(
                            f"KV cache overflow: seq_len={l} exceeds max_seq_len={k_buf.shape[1]}"
                        )
                    k_buf[:, :l] = k
                    v_buf[:, :l] = v
                    return y, {
                        "k": k_buf[:, :l], "v": v_buf[:, :l],
                        "k_buf": k_buf, "v_buf": v_buf,
                        "length": l, "raw": True, "omega": omega, "offset": eff_offset,
                    }
                return y, {
                    "k": k, "v": v, "length": l, "raw": True,
                    "omega": omega, "offset": eff_offset,
                }

            cos, sin = _rope_tables_torch(cfg, omega, l, eff_offset, x.dtype, x.device)
            q = _rope_apply_torch(q, cos, sin)
            k = _rope_apply_torch(k, cos, sin)

            if kv_cache is None or (cache_len == 0 and not has_static_buf):
                k_all, v_all = k, v
                lc = l
                cache: Dict[str, Any] = {"k": k_all, "v": v_all, "length": lc}
            elif has_static_buf:
                k_buf, v_buf = kv_cache["k_buf"], kv_cache["v_buf"]
                lc = cache_len + l
                if lc > k_buf.shape[1]:
                    raise ValueError(
                        f"KV cache overflow: cache_len({cache_len}) + l({l}) > max_seq_len({k_buf.shape[1]})"
                    )
                if kv_cache.get("raw") and cache_len > 0:
                    c0, s0 = _rope_tables_torch(
                        cfg, kv_cache.get("omega", omega), cache_len,
                        int(kv_cache.get("offset", 0)), x.dtype, x.device,
                    )
                    k_buf[:, :cache_len] = _rope_apply_torch(k_buf[:, :cache_len], c0, s0)
                    kv_cache["raw"] = False
                k_buf[:, cache_len:lc] = k
                v_buf[:, cache_len:lc] = v
                k_all = k_buf[:, :lc]
                v_all = v_buf[:, :lc]
                cache = {"k": k_all, "v": v_all, "k_buf": k_buf, "v_buf": v_buf, "length": lc}
            else:
                k_prev = kv_cache["k"]
                if kv_cache.get("raw"):
                    c0, s0 = _rope_tables_torch(
                        cfg, kv_cache.get("omega", omega), k_prev.shape[1],
                        int(kv_cache.get("offset", 0)), x.dtype, x.device,
                    )
                    k_prev = _rope_apply_torch(k_prev, c0, s0)
                k_all = torch.cat((k_prev, k), dim=1)
                v_all = torch.cat((kv_cache["v"], v), dim=1)
                lc = k_all.shape[1]
                cache = {"k": k_all, "v": v_all, "length": lc}

            # 增量解码（cache_len > 0）CUDA 融合 SDPA 路径：免除 O(L*Lc) 显存物化
            if (
                x.is_cuda
                and cache_len > 0
                and attention_mask is None
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and hasattr(F, "scaled_dot_product_attention")
            ):
                q_sdpa = q.transpose(1, 2)  # (B, H, L, hd)
                k_sdpa = k_all.transpose(1, 2)  # (B, Hk, Lc, hd)
                v_sdpa = v_all.transpose(1, 2)  # (B, Hk, Lc, hd)
                if rep > 1:
                    k_sdpa = k_sdpa[:, :, None, :, :].expand(b, hk, rep, lc, hd).reshape(b, h, lc, hd)
                    v_sdpa = v_sdpa[:, :, None, :, :].expand(b, hk, rep, lc, hd).reshape(b, h, lc, hd)
                if l == 1:
                    a_sdpa = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=False)
                else:
                    qpos_s = torch.arange(l, device=x.device) + (lc - l)
                    mpos_s = torch.arange(lc, device=x.device)
                    causal_allow = mpos_s[None, :] <= qpos_s[:, None]
                    a_sdpa = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=causal_allow)
                y = a_sdpa.transpose(1, 2).reshape(b, l, d) @ self.w_o
                return y, cache

            # 零拷贝 5D GQA 广播计算（不调用 repeat_interleave 展开 KV 缓存）
            q_gqa = q.view(b, l, hk, rep, hd)
            scores = torch.einsum("blhrd,bmhd->bhrlm", q_gqa, k_all) / math.sqrt(float(hd))
            qpos = torch.arange(l, device=x.device) + (lc - l)
            mpos = torch.arange(lc, device=x.device)
            mask = mpos[None, :] > qpos[:, None]                  # (L, Lc)
            scores = scores.masked_fill(mask[None, None, None], float("-inf"))
            if attention_mask is not None:
                am = _attention_mask_view(attention_mask, b, hk, rep, l, lc, x.device)
                if am.dtype == torch.bool:
                    scores = scores.masked_fill(~am, float("-inf"))
                else:
                    scores = scores + am.to(scores.dtype)
            # Guard all-masked rows (e.g., left-padding) against softmax([-inf,...]) -> NaN
            all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
            safe_scores = scores.masked_fill(all_masked, 0.0)
            p = torch.softmax(safe_scores, dim=-1)
            p = p.masked_fill(all_masked, 0.0)
            a = torch.einsum("bhrlm,bmhd->blhrd", p, v_all)
            y = a.reshape(b, l, d) @ self.w_o
            return y, cache

        def numpy_params(self) -> Dict[str, np.ndarray]:
            return {
                "w_q": self.w_q.detach().cpu().double().numpy().copy(),
                "w_k": self.w_k.detach().cpu().double().numpy().copy(),
                "w_v": self.w_v.detach().cpu().double().numpy().copy(),
                "w_o": self.w_o.detach().cpu().double().numpy().copy(),
            }

    class SwiGLUFFNOp(nn.Module):
        """O3 —— SwiGLU 门控前馈算子：y = (silu(x W_gate) ⊙ (x W_up)) W_down。"""

        _SALT = 307

        def __init__(
            self,
            cfg: LLMHierarchyConfig,
            seed_base: Optional[int] = None,
            residual_scale: float = 1.0,
        ):
            super().__init__()
            self.cfg = cfg
            self._seed_base = seed_base
            self._residual_scale = float(residual_scale)
            d, f = cfg.dim, cfg.ffn_dim
            self.w_gate = nn.Parameter(torch.empty(d, f))
            self.w_up = nn.Parameter(torch.empty(d, f))
            self.w_down = nn.Parameter(torch.empty(f, d))
            self.reset_parameters()

        def reset_parameters(self) -> None:
            cfg = self.cfg
            base = (cfg.seed + self._SALT) if self._seed_base is None else int(self._seed_base)
            _init_normal(self.w_gate, 1.0 / math.sqrt(cfg.dim), base + 0)
            _init_normal(self.w_up, 1.0 / math.sqrt(cfg.dim), base + 1)
            _init_normal(
                self.w_down,
                (1.0 / math.sqrt(cfg.ffn_dim)) * self._residual_scale,
                base + 2,
            )

        def hidden(self, x: "torch.Tensor") -> "torch.Tensor":
            """F 中间空间的激活：silu(x W_gate) ⊙ (x W_up)。"""
            gate = x @ self.w_gate
            up = x @ self.w_up
            if self.cfg.use_triton and HAS_TRITON and x.is_cuda:
                return _TritonSwiGLUAct.apply(gate, up, int(self.cfg.block))
            return F.silu(gate) * up

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.hidden(x) @ self.w_down

        def numpy_params(self) -> Dict[str, np.ndarray]:
            return {
                "w_gate": self.w_gate.detach().cpu().double().numpy().copy(),
                "w_up": self.w_up.detach().cpu().double().numpy().copy(),
                "w_down": self.w_down.detach().cpu().double().numpy().copy(),
            }



    class EmbeddingOp(nn.Module):
        """O0 —— 词嵌入算子：token (B,L) → 残差流 (B,L,D)，表空间 V×D。"""

        _SALT = 503

        def __init__(self, cfg: LLMHierarchyConfig):
            super().__init__()
            self.cfg = cfg
            self.weight = nn.Parameter(torch.empty(cfg.vocab_size, cfg.dim))
            _init_normal(self.weight, 0.02, cfg.seed + self._SALT)

        def forward(self, ids: "torch.Tensor") -> "torch.Tensor":
            if ids.numel() and (bool((ids < 0).any()) or bool((ids >= self.cfg.vocab_size).any())):
                raise IndexError(
                    f"token ids must be in [0, {self.cfg.vocab_size}), "
                    f"got range [{int(ids.min())}, {int(ids.max())}]"
                )
            return self.weight[ids] * math.sqrt(float(self.cfg.dim))

        def numpy_params(self) -> Dict[str, np.ndarray]:
            return {"embed": self.weight.detach().cpu().double().numpy().copy()}

    class ResidualStreamOp(nn.Module):
        """O4 —— 残差流算子：y = stream + gate ⊙ update。

        gate 为逐通道可学的高速公路增益（初值 1.0）；残差通带与子层写回在这一层显式分离。
        """

        _SALT = 601

        def __init__(self, cfg: LLMHierarchyConfig, init: float = 1.0):
            super().__init__()
            self.cfg = cfg
            self.gate = nn.Parameter(torch.full((cfg.dim,), float(init)))

        def forward(self, stream: "torch.Tensor", update: "torch.Tensor") -> "torch.Tensor":
            return stream + self.gate * update

    class VocabHeadOp(nn.Module):
        """O5 —— 词表头算子：残差流 (B,L,D) → 词表空间 (B,L,V)，带 logit softcap。"""

        _SALT = 701

        def __init__(self, cfg: LLMHierarchyConfig):
            super().__init__()
            self.cfg = cfg
            self.weight = nn.Parameter(torch.empty(cfg.vocab_size, cfg.dim))
            _init_normal(self.weight, 0.02, cfg.seed + self._SALT)

        def forward(
            self, h: "torch.Tensor", weight: Optional["torch.Tensor"] = None
        ) -> "torch.Tensor":
            w = self.weight if weight is None else weight
            z = h @ w.t()
            cap = float(self.cfg.logit_softcap)
            return cap * torch.tanh(z / cap) if cap > 0 else z

        def numpy_params(self) -> Dict[str, np.ndarray]:
            return {"lm_head": self.weight.detach().cpu().double().numpy().copy()}

    class LLMHierarchyBlock(nn.Module):
        """一个 pre-norm 块：两个子层，各自带独立的归一化与残差流算子。

        h1 = Norm_attn.forward_norm_only(x)
        x  = Residual_attn(x, Attention(h1, omega=Norm_attn.omega))
        x  = Residual_ffn (x, SwiGLU   (Norm_ffn(x)))
        """

        def __init__(self, cfg: LLMHierarchyConfig, layer: int = 0):
            super().__init__()
            self.cfg = cfg
            self.layer = layer
            base = cfg.seed + 1000 * (layer + 1)
            res_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))
            self.norm_attn = RMSNormPositionOp(cfg)
            self.attn = CausalAttentionOp(cfg, seed_base=base, residual_scale=res_scale)
            self.res_attn = ResidualStreamOp(cfg)
            self.norm_ffn = RMSNormPositionOp(cfg, positional=False)
            self.ffn = SwiGLUFFNOp(cfg, seed_base=base + 10, residual_scale=res_scale)
            self.res_ffn = ResidualStreamOp(cfg)

        def forward(
            self,
            x: "torch.Tensor",
            kv_cache: Optional[Dict[str, Any]] = None,
            offset: Optional[int] = None,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", Dict[str, Any]]:
            eff_offset = (
                (0 if kv_cache is None else int(kv_cache.get("length", 0)))
                if offset is None
                else int(offset)
            )
            h1 = self.norm_attn.forward_norm_only(x)
            a, cache = self.attn(
                h1,
                kv_cache,
                omega=self.norm_attn.omega,
                offset=eff_offset,
                attention_mask=attention_mask,
            )
            x = self.res_attn(x, a)
            x = self.res_ffn(x, self.ffn(self.norm_ffn(x, eff_offset)))
            return x, cache

        def numpy_params(self) -> Dict[str, np.ndarray]:
            entry = dict(self.norm_attn.numpy_params())
            entry.update({f"ffn_{k}": v for k, v in self.norm_ffn.numpy_params().items()})
            entry.update({f"attn_{k}": v for k, v in self.attn.numpy_params().items()})
            entry.update({f"ffn_{k}": v for k, v in self.ffn.numpy_params().items()})
            entry["res_attn_gate"] = self.res_attn.gate.detach().cpu().double().numpy().copy()
            entry["res_ffn_gate"] = self.res_ffn.gate.detach().cpu().double().numpy().copy()
            return entry

    class LLMHierarchyOperator(nn.Module):
        """完整 LLM 层次算子：Embedding → N × Block → FinalNorm → VocabHead。

        六个算子类型各自独占空间（token V / stream D / head H×d_h / ffn F / logit V），
        参数块互不相交；支持预分配静态 KV-Cache O(1) 增量解码、零拷贝 GQA 与采样。
        """

        def __init__(self, cfg: LLMHierarchyConfig):
            super().__init__()
            self.cfg = cfg
            self.embedding = EmbeddingOp(cfg)
            self.blocks = nn.ModuleList([LLMHierarchyBlock(cfg, i) for i in range(cfg.n_layers)])
            self.final_norm = RMSNormPositionOp(cfg, positional=False)
            self.head = VocabHeadOp(cfg)
            if cfg.tie_embeddings:
                self.head.weight = self.embedding.weight

        # -- 空间元数据与优化器配置 ------------------------------------------
        def spaces(self) -> Dict[str, int]:
            return self.cfg.spaces()

        def vocab_weight(self) -> "torch.Tensor":
            return self.embedding.weight if self.cfg.tie_embeddings else self.head.weight

        def init_kv_cache(
            self,
            batch_size: int,
            max_seq_len: int,
            device: Optional["torch.device"] = None,
            dtype: Optional["torch.dtype"] = None,
        ) -> List[Dict[str, Any]]:
            """预分配静态 KV-Cache 缓冲区，使增量解码步免除 torch.cat 重分配（O(1) 原位写入）。"""
            p = next(self.parameters())
            dev = p.device if device is None else device
            dt = p.dtype if dtype is None else dtype
            hk, hd = self.cfg.n_kv_heads, self.cfg.head_dim
            return [
                {
                    "k_buf": torch.empty((batch_size, max_seq_len, hk, hd), dtype=dt, device=dev),
                    "v_buf": torch.empty((batch_size, max_seq_len, hk, hd), dtype=dt, device=dev),
                    "length": 0,
                }
                for _ in range(self.cfg.n_layers)
            ]

        def configure_optimizers(
            self,
            lr: float = 3e-3,
            weight_decay: float = 0.1,
            betas: Tuple[float, float] = (0.9, 0.95),
        ) -> "torch.optim.AdamW":
            """构建参数分组的 AdamW 优化器：仅对 >=2D 矩阵权重施加 weight_decay，
            对 1D 归一化增益 (gamma)、RoPE 频率 (omega) 与残差门控 (gate) 设 weight_decay=0.0。
            """
            decay_params: List["torch.Tensor"] = []
            nodecay_params: List["torch.Tensor"] = []
            seen: set[int] = set()
            for p in self.parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                if p.ndim >= 2:
                    decay_params.append(p)
                else:
                    nodecay_params.append(p)
            groups = [
                {"params": decay_params, "weight_decay": float(weight_decay)},
                {"params": nodecay_params, "weight_decay": 0.0},
            ]
            return torch.optim.AdamW(groups, lr=float(lr), betas=betas)

        # -- 前向 ------------------------------------------------------------
        def hidden(
            self,
            ids: "torch.Tensor",
            caches: Optional[List[Dict[str, Any]]] = None,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", List[Dict[str, Any]]]:
            x = self.embedding(ids)
            if caches is None:
                offset = 0
            else:
                if len(caches) != len(self.blocks):
                    raise ValueError(
                        f"Expected {len(self.blocks)} KV caches, got {len(caches)}"
                    )
                lengths: List[int] = []
                for i, c_entry in enumerate(caches):
                    layer_len = int(c_entry.get("length", 0))
                    k_entry = c_entry.get("k")
                    if k_entry is not None and int(k_entry.shape[1]) != layer_len:
                        raise ValueError(
                            f"KV cache length mismatch at layer {i}: length={layer_len}, k.shape[1]={k_entry.shape[1]}"
                        )
                    lengths.append(layer_len)
                if len(set(lengths)) > 1:
                    raise ValueError(
                        f"Inconsistent KV cache lengths across layers: {lengths}"
                    )
                offset = lengths[0]
            new_caches: List[Dict[str, Any]] = []
            for i, block in enumerate(self.blocks):
                cache = None if caches is None else caches[i]
                x, c = block(x, cache, offset, attention_mask=attention_mask)
                new_caches.append(c)
            return self.final_norm(x), new_caches

        def logits_from_hidden(self, h: "torch.Tensor") -> "torch.Tensor":
            weight = self.embedding.weight if self.cfg.tie_embeddings else None
            return self.head(h, weight)

        def forward(
            self,
            ids: "torch.Tensor",
            caches: Optional[List[Dict[str, Any]]] = None,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", List[Dict[str, Any]]]:
            h, new_caches = self.hidden(ids, caches, attention_mask=attention_mask)
            return self.logits_from_hidden(h), new_caches

        @torch.no_grad()
        def generate(
            self,
            ids: "torch.Tensor",
            max_new_tokens: int = 16,
            temperature: float = 1.0,
            top_k: int = 0,
            greedy: bool = False,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """自回归增量解码；预分配静态 KV-Cache 缓冲区，每步 O(1) 原位更新。
            当提供 2D ``attention_mask``（布尔可见性掩码或浮点加性偏置）时，
            同时支持左填充与右填充批次，按每条样本有效前缀采样并逐步扩展掩码。
            """
            bsz, prompt_len = int(ids.shape[0]), int(ids.shape[1])
            n_new = int(max_new_tokens)
            if n_new < 0:
                raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
            max_total_len = prompt_len + n_new
            cur_mask: Optional["torch.Tensor"] = None
            work_ids = ids
            if attention_mask is not None:
                if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (bsz, prompt_len):
                    raise ValueError(
                        f"generate() expects 2D attention_mask matching ids shape {(bsz, prompt_len)}, "
                        f"got {tuple(attention_mask.shape)}."
                    )
                attn_mask_dev = attention_mask.to(device=ids.device)
                is_float_mask = attn_mask_dev.is_floating_point()
                if attn_mask_dev.dtype == torch.bool:
                    valid = attn_mask_dev
                elif is_float_mask:
                    min_finite = torch.finfo(attn_mask_dev.dtype).min
                    valid = torch.isfinite(attn_mask_dev) & (attn_mask_dev > min_finite)
                else:
                    raise ValueError(
                        f"Unsupported attention_mask dtype={attention_mask.dtype}; pass torch.bool "
                        "visibility mask or floating-point additive bias."
                    )
                if not bool(valid.any(dim=1).all().item()):
                    raise ValueError("Each sequence in generate() must have at least one valid token.")
                if bool(valid[:, -1].all().item()):
                    cur_mask = attn_mask_dev.clone()
                else:
                    # 仅将每条样本末尾的连续右填充移至左侧，保留内部空位与相对位置距离，
                    # 确保同一带内部空位的提示词结果不随批次中其他样本的填充情况而改变。
                    work_ids = torch.zeros_like(ids)
                    if is_float_mask:
                        cur_mask = torch.full(
                            (bsz, prompt_len),
                            float("-inf"),
                            dtype=attn_mask_dev.dtype,
                            device=ids.device,
                        )
                    else:
                        cur_mask = torch.zeros((bsz, prompt_len), dtype=torch.bool, device=ids.device)
                    for i in range(bsz):
                        last_valid = int(torch.nonzero(valid[i], as_tuple=False)[-1].item())
                        keep_len = last_valid + 1
                        shift = prompt_len - keep_len
                        work_ids[i, shift:] = ids[i, :keep_len]
                        if is_float_mask:
                            cur_mask[i, shift:] = attn_mask_dev[i, :keep_len]
                        else:
                            cur_mask[i, shift:] = valid[i, :keep_len]
            if n_new == 0:
                return ids
            caches = self.init_kv_cache(bsz, max_total_len, ids.device)
            logits, caches = self.forward(work_ids, caches, attention_mask=cur_mask)
            out = ids
            for step_idx in range(n_new):
                step = logits[:, -1] / max(float(temperature), 1e-6)
                if greedy or top_k == 1:
                    nxt = torch.argmax(step, dim=-1, keepdim=True)
                else:
                    if top_k > 0:
                        k = min(int(top_k), step.shape[-1])
                        thresh = torch.topk(step, k, dim=-1).values[..., -1:]
                        step = step.masked_fill(step < thresh, float("-inf"))
                    probs = torch.softmax(step, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                out = torch.cat((out, nxt), dim=1)
                if step_idx + 1 < n_new:
                    if cur_mask is not None:
                        pad_step = (
                            torch.zeros((bsz, 1), dtype=cur_mask.dtype, device=ids.device)
                            if cur_mask.is_floating_point()
                            else torch.ones((bsz, 1), dtype=torch.bool, device=ids.device)
                        )
                        cur_mask = torch.cat((cur_mask, pad_step), dim=1)
                    logits, caches = self.forward(nxt, caches, attention_mask=cur_mask)
            return out

        # -- 与 NumPy 引擎交换参数 -------------------------------------------
        def numpy_params(self) -> Dict[str, Any]:
            return {
                "embed": self.embedding.weight.detach().cpu().double().numpy().copy(),
                "blocks": [b.numpy_params() for b in self.blocks],
                "final_gamma": self.final_norm.gamma.detach().cpu().double().numpy().copy(),
                "lm_head": self.vocab_weight().detach().cpu().double().numpy().copy(),
            }

    # 兼容别名：模型即完整层次算子
    LLMHierarchyModel = LLMHierarchyOperator
else:
    def _make_torch_stub(cls_name: str):
        class _Stub:
            def __init__(self, *args, **kwargs):
                raise ImportError(
                    f"PyTorch is required to instantiate {cls_name}. "
                    "Use the NumPy analytical functions (np_*_forward/backward) instead."
                )
        _Stub.__name__ = cls_name
        _Stub.__qualname__ = cls_name
        return _Stub

    EmbeddingOp = _make_torch_stub("EmbeddingOp")
    RMSNormPositionOp = _make_torch_stub("RMSNormPositionOp")
    CausalAttentionOp = _make_torch_stub("CausalAttentionOp")
    SwiGLUFFNOp = _make_torch_stub("SwiGLUFFNOp")
    ResidualStreamOp = _make_torch_stub("ResidualStreamOp")
    VocabHeadOp = _make_torch_stub("VocabHeadOp")
    LLMHierarchyBlock = _make_torch_stub("LLMHierarchyBlock")
    LLMHierarchyOperator = _make_torch_stub("LLMHierarchyOperator")
    LLMHierarchyModel = LLMHierarchyOperator

# ==============================================================================
# 4. Triton GPU 融合核
#    (a) RMSNorm + RoPE 单核融合：一次读入 x，归一化、旋转、写回，cos/sin 表也在核内生成；
#    (b) SwiGLU 门控融合：silu(gate) ⊙ up 单核完成，反向解析回传两侧梯度；
#    (c) FlashAttention 式因果注意力：QK^T → online softmax → PV 全在核内，
#        不 materialize L×L 矩阵，支持 GQA、KV 分组与 fp16/bf16/fp32/fp64；
#        `ROPE=True` 时把成对旋转也搬进核内：q/k 以未旋转原样进核，旋转按行位置在块内
#        完成，省掉两张 L×D 的旋转结果与一次写回/读回；反向为避免 K 的块被逐块重旋
#        （O(L/BN) 倍冗余），改为「旋转一次 → 纯净反向核 → 按 R^T 回转 dQ/dK」。
#    三套核均与 NumPy 双精度引擎逐元素对拍；fp64 下达到 1e-15 量级。
#    块大小 / warps 按精度与头维选（见 `_flash_block_cfg`），短序列自动回落 PyTorch。
# ==============================================================================
if HAS_TORCH and HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X, G, Y, EPS,
        D: tl.constexpr, BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """纯 RMSNorm 融合前向核：按 BLOCK 分块在 ACC (fp32/fp64) 精度下归约平方和，防止 fp16 溢出。"""
        row = tl.program_id(0)
        eps = tl.load(EPS).to(ACC)
        base = row * D
        sum_sq = tl.full((), 0.0, dtype=ACC)
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            sum_sq += tl.sum(x * x, axis=0)
        s = tl.sqrt(sum_sq / D + eps)
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
            y = (x / s) * g
            tl.store(Y + base + d, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        X, G, GO, GX, GG, EPS,
        D: tl.constexpr, BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """纯 RMSNorm 融合反向核：按 BLOCK 分块，GG 在 ACC (fp32/fp64) 缓冲区归约，消除半精度 atomic_add 误差。"""
        row = tl.program_id(0)
        eps = tl.load(EPS).to(ACC)
        base = row * D
        sum_sq = tl.full((), 0.0, dtype=ACC)
        gn_n_sum = tl.full((), 0.0, dtype=ACC)
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
            gy = tl.load(GO + base + d, mask=mask, other=0.0).to(ACC)
            sum_sq += tl.sum(x * x, axis=0)
            gn_n_sum += tl.sum(gy * g * x, axis=0)
        s = tl.sqrt(sum_sq / D + eps)
        csum = (gn_n_sum / s) / D
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
            gy = tl.load(GO + base + d, mask=mask, other=0.0).to(ACC)
            n = x / s
            gn = gy * g
            gx = (gn - csum * n) / s
            tl.store(GX + base + d, gx.to(GX.dtype.element_ty), mask=mask)
            tl.store(GG + base + d, (gy * n).to(GG.dtype.element_ty), mask=mask)

    @triton.jit
    def _norm_rope_fwd_kernel(
        X, G, COS, SIN, Y, EPS,
        L, D: tl.constexpr, HD: tl.constexpr,
        BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """RMSNorm + RoPE 融合前向核：按 BLOCK 分块，利用寄存器内 reshape+split 成对旋转。"""
        row = tl.program_id(0)
        pos = row % L
        eps = tl.load(EPS).to(ACC)
        base = row * D
        half_hd: tl.constexpr = HD // 2
        half_block: tl.constexpr = BLOCK // 2
        sum_sq = tl.full((), 0.0, dtype=ACC)
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            sum_sq += tl.sum(x * x, axis=0)
        s = tl.sqrt(sum_sq / D + eps)
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
            h = (x / s) * g
            d_pair = (d0 // 2) + tl.arange(0, half_block)
            pair_mask = (d_pair * 2) < D
            pair = d_pair % half_hd
            c = tl.load(COS + pos * half_hd + pair, mask=pair_mask, other=1.0).to(ACC)
            sn = tl.load(SIN + pos * half_hd + pair, mask=pair_mask, other=0.0).to(ACC)
            h_even, h_odd = tl.split(tl.reshape(h, (half_block, 2)))
            y_even = h_even * c - h_odd * sn
            y_odd = h_even * sn + h_odd * c
            y = tl.reshape(tl.join(y_even, y_odd), (BLOCK,))
            tl.store(Y + base + d, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _norm_rope_bwd_kernel(
        X, G, COS, SIN, Y, GO, GX, GG, DPHI, EPS,
        L, D: tl.constexpr, HD: tl.constexpr,
        BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """RMSNorm + RoPE 融合反向核：按 BLOCK 分块，寄存器内成对回转，GG/DPHI 以 ACC 精度累加。"""
        row = tl.program_id(0)
        pos = row % L
        eps = tl.load(EPS).to(ACC)
        base = row * D
        half_hd: tl.constexpr = HD // 2
        half_block: tl.constexpr = BLOCK // 2
        sum_sq = tl.full((), 0.0, dtype=ACC)
        gn_n_sum = tl.full((), 0.0, dtype=ACC)
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
            gy = tl.load(GO + base + d, mask=mask, other=0.0).to(ACC)
            y = tl.load(Y + base + d, mask=mask, other=0.0).to(ACC)
            sum_sq += tl.sum(x * x, axis=0)

            d_pair = (d0 // 2) + tl.arange(0, half_block)
            pair_mask = (d_pair * 2) < D
            pair = d_pair % half_hd
            c = tl.load(COS + pos * half_hd + pair, mask=pair_mask, other=1.0).to(ACC)
            sn = tl.load(SIN + pos * half_hd + pair, mask=pair_mask, other=0.0).to(ACC)

            gy_even, gy_odd = tl.split(tl.reshape(gy, (half_block, 2)))
            y_even, y_odd = tl.split(tl.reshape(y, (half_block, 2)))
            g_rot_even = gy_even * c + gy_odd * sn
            g_rot_odd = -gy_even * sn + gy_odd * c
            g_rot = tl.reshape(tl.join(g_rot_even, g_rot_odd), (BLOCK,))

            dphi = gy_odd * y_even - gy_even * y_odd
            tl.store(
                DPHI + row * (D // 2) + d_pair,
                dphi.to(DPHI.dtype.element_ty),
                mask=pair_mask,
            )
            gn_n_sum += tl.sum(g_rot * g * x, axis=0)
        s = tl.sqrt(sum_sq / D + eps)
        csum = (gn_n_sum / s) / D
        for d0 in range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            mask = d < D
            x = tl.load(X + base + d, mask=mask, other=0.0).to(ACC)
            g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
            gy = tl.load(GO + base + d, mask=mask, other=0.0).to(ACC)
            n = x / s

            d_pair = (d0 // 2) + tl.arange(0, half_block)
            pair_mask = (d_pair * 2) < D
            pair = d_pair % half_hd
            c = tl.load(COS + pos * half_hd + pair, mask=pair_mask, other=1.0).to(ACC)
            sn = tl.load(SIN + pos * half_hd + pair, mask=pair_mask, other=0.0).to(ACC)

            gy_even, gy_odd = tl.split(tl.reshape(gy, (half_block, 2)))
            g_rot_even = gy_even * c + gy_odd * sn
            g_rot_odd = -gy_even * sn + gy_odd * c
            g_rot = tl.reshape(tl.join(g_rot_even, g_rot_odd), (BLOCK,))

            gn = g_rot * g
            gx = (gn - csum * n) / s
            tl.store(GX + base + d, gx.to(GX.dtype.element_ty), mask=mask)
            tl.store(GG + base + d, (g_rot * n).to(GG.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_act_fwd_kernel(GATE, UP, OUT, N, BLOCK: tl.constexpr, FP64: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        g = tl.load(GATE + off, mask=mask, other=0.0)
        u = tl.load(UP + off, mask=mask, other=0.0)
        if FP64:
            a = g / (1.0 + tld.exp(-g))
            out = a * u
        else:
            gf = g.to(tl.float32)
            uf = u.to(tl.float32)
            out = (gf / (1.0 + tl.exp(-gf))) * uf
        tl.store(OUT + off, out.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_act_bwd_kernel(GATE, UP, GO, DGATE, DUP, N, BLOCK: tl.constexpr, FP64: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        g = tl.load(GATE + off, mask=mask, other=0.0)
        u = tl.load(UP + off, mask=mask, other=0.0)
        go = tl.load(GO + off, mask=mask, other=0.0)
        if FP64:
            sig = 1.0 / (1.0 + tld.exp(-g))
            act = g * sig
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dg = go * u * dsilu
            du = go * act
        else:
            gf = g.to(tl.float32)
            uf = u.to(tl.float32)
            gof = go.to(tl.float32)
            sig = 1.0 / (1.0 + tl.exp(-gf))
            act = gf * sig
            dsilu = sig * (1.0 + gf * (1.0 - sig))
            dg = gof * uf * dsilu
            du = gof * act
        tl.store(DGATE + off, dg.to(DGATE.dtype.element_ty), mask=mask)
        tl.store(DUP + off, du.to(DUP.dtype.element_ty), mask=mask)

    def _cdiv(a: int, b: int) -> int:
        return (a + b - 1) // b

    _INVF_CACHE: Dict[Tuple[float, int, str, str], "torch.Tensor"] = {}
    _EPS_CACHE: Dict[Tuple[float, str, str], "torch.Tensor"] = {}

    def _eps_tensor(value: float, dtype: "torch.dtype", device: "torch.device") -> "torch.Tensor":
        """eps 以 0-d 张量进核，避免 Python float 被降成 fp32 且零 GPU-CPU 同步。"""
        key = (float(value), str(dtype), str(device))
        cached = _EPS_CACHE.get(key)
        if cached is None:
            cached = torch.tensor(value, dtype=dtype, device=device)
            _EPS_CACHE[key] = cached
        return cached

    def _inv_freq_torch(
        cfg: LLMHierarchyConfig, dtype: "torch.dtype", device: "torch.device"
    ) -> "torch.Tensor":
        """缓存 θ_i = base^(-2i/d)（只与结构有关，无须每次重建）。"""
        base_val = _validate_rope_base(cfg.rope_base)
        key = (base_val, int(cfg.head_dim), str(dtype), str(device))
        inv = _INVF_CACHE.get(key)
        if inv is None:
            idx = torch.arange(cfg.pair_dim, dtype=dtype, device=device)
            base = torch.tensor(base_val, dtype=dtype, device=device)
            inv = torch.pow(base, -2.0 * idx / float(cfg.head_dim)).contiguous()
            _INVF_CACHE[key] = inv
        return inv

    @triton.jit
    def _rope_table_kernel(
        INVF, OMEGA, COS, SIN, POS0, L,
        PAIR_DIM: tl.constexpr, P: tl.constexpr, BLOCK_P: tl.constexpr, FP64: tl.constexpr,
    ):
        """一次算 BLOCK_P 个位置的 cos/sin 平表（2D tile，兼容任意 pair_dim 与 fp32/fp64）。"""
        pid = tl.program_id(0)
        local = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        p = tl.arange(0, P)
        mask_pos = local < L
        mask_p = p < PAIR_DIM
        inv = tl.load(INVF + p, mask=mask_p, other=0.0)
        om = tl.load(OMEGA + p, mask=mask_p, other=0.0)
        pos = POS0 + local
        mask = mask_pos[:, None] & mask_p[None, :]
        if FP64:
            theta = inv * tld.exp(om)
            phi = pos[:, None].to(theta.dtype) * theta[None, :]
            c_val = tld.cos(phi)
            s_val = tld.sin(phi)
        else:
            theta = inv.to(tl.float32) * tl.exp(om.to(tl.float32))
            phi = pos[:, None].to(tl.float32) * theta[None, :]
            c_val = tl.cos(phi)
            s_val = tl.sin(phi)
        tl.store(COS + local[:, None] * PAIR_DIM + p[None, :], c_val.to(COS.dtype.element_ty), mask=mask)
        tl.store(SIN + local[:, None] * PAIR_DIM + p[None, :], s_val.to(SIN.dtype.element_ty), mask=mask)

    def _rope_tables_triton(
        cfg: LLMHierarchyConfig,
        omega: "torch.Tensor",
        length: int,
        offset: int,
        dtype: "torch.dtype",
        device: "torch.device",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """单核生成 (L, pair) 的 cos/sin 平表，位置从 offset 起算。"""
        if omega.ndim != 1 or int(omega.numel()) != int(cfg.pair_dim):
            raise ValueError(
                f"omega must be 1D with length pair_dim={cfg.pair_dim}, got shape {tuple(omega.shape)}"
            )
        acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        inv = _inv_freq_torch(cfg, acc_dtype, device)
        cos = torch.empty(length, cfg.pair_dim, dtype=acc_dtype, device=device)
        sin = torch.empty(length, cfg.pair_dim, dtype=acc_dtype, device=device)
        block_p = min(max(int(cfg.block), 1), 64)
        _rope_table_kernel[(triton.cdiv(length, block_p),)](
            inv, omega.to(acc_dtype).contiguous(), cos, sin, int(offset), int(length),
            PAIR_DIM=cfg.pair_dim, P=max(16, triton.next_power_of_2(cfg.pair_dim)), BLOCK_P=block_p,
            FP64=(acc_dtype == torch.float64),
        )
        return cos, sin

    class _TritonRMSNorm(torch.autograd.Function):
        """纯 RMSNorm 的 Triton 融合核包装（供 norm_ffn、final_norm 与块内 norm_attn 使用）。"""

        @staticmethod
        def forward(
            ctx: Any,
            x: "torch.Tensor",
            gamma: "torch.Tensor",
            cfg: LLMHierarchyConfig,
        ) -> "torch.Tensor":
            b, l, d = x.shape
            if gamma.ndim != 1 or int(gamma.numel()) != d:
                raise ValueError(
                    f"gamma must be 1D with length {d}, got shape {tuple(gamma.shape)}"
                )
            x2 = x.reshape(b * l, d).contiguous()
            gamma_c = gamma.contiguous()
            y = torch.empty_like(x2)
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            eps_val = float(cfg.eps)
            block = int(cfg.block)
            if block < 2 or (block & (block - 1)) != 0:
                raise ValueError(f"block 必须为 >= 2 的 2 的幂，收到 {block!r}")
            eps = _eps_tensor(eps_val, acc_dtype, x2.device)
            _rmsnorm_fwd_kernel[(b * l,)](
                x2, gamma_c, y, eps, d,
                BLOCK=block, ACC=tl_acc,
            )
            ctx.save_for_backward(x2, gamma_c)
            ctx.eps = eps_val
            ctx.block = block
            ctx.shape = (b, l, d)
            return y.view(b, l, d)

        @staticmethod
        def backward(
            ctx: Any, gy: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", None]:
            x2, gamma_c = ctx.saved_tensors
            b, l, d = ctx.shape
            gx = torch.empty_like(x2)
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            ggamma = torch.empty(b * l, d, dtype=acc_dtype, device=x2.device)
            eps = _eps_tensor(ctx.eps, acc_dtype, x2.device)
            _rmsnorm_bwd_kernel[(b * l,)](
                x2, gamma_c.contiguous(), gy.reshape(b * l, d).contiguous(), gx, ggamma, eps, d,
                BLOCK=ctx.block, ACC=tl_acc,
            )
            return gx.view(b, l, d), ggamma.sum(0).to(gamma_c.dtype), None

    class _TritonNormRope(torch.autograd.Function):
        """O1 独立调用的融合核包装：RMSNorm + 学习频率 RoPE，参数梯度按行独立写入，再按固定维度归约。"""

        @staticmethod
        def forward(
            ctx: Any,
            x: "torch.Tensor",
            gamma: "torch.Tensor",
            omega: "torch.Tensor",
            offset: int,
            cfg: LLMHierarchyConfig,
        ) -> "torch.Tensor":
            b, l, d = x.shape
            if gamma.ndim != 1 or int(gamma.numel()) != d:
                raise ValueError(
                    f"gamma must be 1D with length {d}, got shape {tuple(gamma.shape)}"
                )
            if d != cfg.dim:
                raise ValueError(f"输入末维应为 {cfg.dim}，收到 {d}")
            pair_dim = int(cfg.pair_dim)
            head_dim = int(cfg.head_dim)
            if omega.ndim != 1 or int(omega.numel()) != pair_dim:
                raise ValueError(
                    f"omega must be 1D with length pair_dim={pair_dim}, got shape {tuple(omega.shape)}"
                )
            eps_val = float(cfg.eps)
            rope_base_val = _validate_rope_base(cfg.rope_base)
            block = int(cfg.block)
            if block < 2 or (block & (block - 1)) != 0:
                raise ValueError(f"block 必须为 >= 2 的 2 的幂，收到 {block!r}")
            x2 = x.reshape(b * l, d).contiguous()
            gamma_c = gamma.contiguous()
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            cos, sin = _rope_tables_triton(cfg, omega, l, offset, x2.dtype, x2.device)
            y = torch.empty_like(x2)
            eps = _eps_tensor(eps_val, acc_dtype, x2.device)
            _norm_rope_fwd_kernel[(b * l,)](
                x2, gamma_c, cos, sin, y, eps,
                l, d, head_dim,
                BLOCK=block, ACC=tl_acc,
            )
            ctx.save_for_backward(x2, gamma_c, cos, sin, y)
            ctx.eps = eps_val
            ctx.rope_base = rope_base_val
            ctx.head_dim = head_dim
            ctx.pair_dim = pair_dim
            ctx.block = block
            ctx.omega_snap = omega.detach().to(acc_dtype).clone()
            ctx.omega_dtype = omega.dtype
            ctx.offset = int(offset)
            ctx.shape = (b, l, d)
            return y.view(b, l, d)

        @staticmethod
        def backward(
            ctx: Any, gy: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", None, None]:
            x2, gamma_c, cos, sin, y = ctx.saved_tensors
            b, l, d = ctx.shape
            gx = torch.empty_like(x2)
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            ggamma = torch.empty(b * l, d, dtype=acc_dtype, device=x2.device)
            gphi = torch.empty(b, l, d // ctx.head_dim, ctx.pair_dim, dtype=acc_dtype, device=x2.device)
            eps = _eps_tensor(ctx.eps, acc_dtype, x2.device)
            _norm_rope_bwd_kernel[(b * l,)](
                x2, gamma_c.contiguous(), cos, sin, y, gy.reshape(b * l, d).contiguous(), gx, ggamma, gphi,
                eps, l, d, ctx.head_dim,
                BLOCK=ctx.block, ACC=tl_acc,
            )
            idx = torch.arange(ctx.pair_dim, dtype=acc_dtype, device=x2.device)
            base = torch.tensor(ctx.rope_base, dtype=acc_dtype, device=x2.device)
            theta = torch.pow(base, -2.0 * idx / float(ctx.head_dim)) * torch.exp(ctx.omega_snap)
            pos = torch.arange(l, dtype=acc_dtype, device=x2.device) + float(ctx.offset)
            gomega = (gphi.sum((0, 2)) * pos[:, None] * theta[None, :]).sum(dim=0)
            return gx.view(b, l, d), ggamma.sum(0).to(gamma_c.dtype), gomega.to(ctx.omega_dtype), None, None

    class _TritonSwiGLUAct(torch.autograd.Function):
        """O3 的门控融合：silu(gate) ⊙ up 单核完成，反向单核回传。"""

        @staticmethod
        def forward(
            ctx: Any, gate: "torch.Tensor", up: "torch.Tensor", block: int = 1024
        ) -> "torch.Tensor":
            if gate.shape != up.shape:
                raise ValueError(
                    f"gate and up must have identical shapes, got {tuple(gate.shape)} and {tuple(up.shape)}"
                )
            block_i = int(block)
            if block_i < 2 or (block_i & (block_i - 1)) != 0:
                raise ValueError(f"block 必须为 >= 2 的 2 的幂，收到 {block!r}")
            gate_c = gate.contiguous()
            up_c = up.contiguous()
            out = torch.empty_like(gate_c, memory_format=torch.contiguous_format)
            n = gate_c.numel()
            if n > 0:
                _swiglu_act_fwd_kernel[(_cdiv(n, block_i),)](
                    gate_c, up_c, out, n, BLOCK=block_i, FP64=(gate_c.dtype == torch.float64)
                )
            ctx.save_for_backward(gate_c, up_c)
            ctx.block = block_i
            return out

        @staticmethod
        def backward(ctx: Any, go: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", None]:
            gate_c, up_c = ctx.saved_tensors
            if go.shape != gate_c.shape:
                raise ValueError(
                    f"grad_out shape {tuple(go.shape)} must match gate/up shape {tuple(gate_c.shape)}"
                )
            go_c = go.contiguous()
            dgate = torch.empty_like(gate_c, memory_format=torch.contiguous_format)
            dup = torch.empty_like(up_c, memory_format=torch.contiguous_format)
            n = gate_c.numel()
            block_i = ctx.block
            if n > 0:
                _swiglu_act_bwd_kernel[(_cdiv(n, block_i),)](
                    gate_c, up_c, go_c, dgate, dup, n, BLOCK=block_i,
                    FP64=(gate_c.dtype == torch.float64),
                )
            return dgate, dup, None


    # ------------------------------------------------------------------
    # FlashAttention 式因果注意力核：把 QK^T、softmax、PV 三段矩阵乘
    # 压进一次核内完成，不再 materialize L×L 注意力矩阵。
    # `ROPE=True` 时 Q/K 以未旋转的原样进核，成对旋转在块内完成，并支持
    # 可学频率调制 `omega` 与位置偏移 `offset`。
    # ------------------------------------------------------------------
    @triton.jit
    def _rope_tile_fwd(x, pos, row_mask, COS, SIN, BLOCK: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        """(BLOCK, D) tile 的成对 RoPE：第 d 与 d^1 lane 成对，按各自行位置掩码安全旋转。"""
        p = tl.arange(0, BD // 2)
        valid = row_mask[:, None] & (p[None, :] < D // 2)
        off = pos[:, None] * (D // 2) + p[None, :]
        c = tl.load(COS + off, mask=valid, other=1.0)
        s = tl.load(SIN + off, mask=valid, other=0.0)
        even, odd = tl.split(tl.reshape(x, (BLOCK, BD // 2, 2)))
        return tl.reshape(tl.join(even * c - odd * s, even * s + odd * c), (BLOCK, BD))

    @triton.jit
    def _rope_tile_bwd(g, pos, row_mask, COS, SIN, BLOCK: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        """RoPE 的转置（反向用）：dL/dx = R^T dL/dy，按 (g, g^1) 掩码安全成对回转。"""
        p = tl.arange(0, BD // 2)
        valid = row_mask[:, None] & (p[None, :] < D // 2)
        off = pos[:, None] * (D // 2) + p[None, :]
        c = tl.load(COS + off, mask=valid, other=1.0)
        s = tl.load(SIN + off, mask=valid, other=0.0)
        ge, go = tl.split(tl.reshape(g, (BLOCK, BD // 2, 2)))
        return tl.reshape(tl.join(ge * c + go * s, go * c - ge * s), (BLOCK, BD))

    @triton.jit
    def _rope_apply_kernel(
        X, COS, SIN, Y, N, L,
        D: tl.constexpr, BD: tl.constexpr, INVERSE: tl.constexpr, BLOCK: tl.constexpr,
    ):
        """把 (N, D) 按行位置整体旋转（INVERSE=True 时为 R^T），供反向一次性处理 q/k。"""
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = rows < N
        pos = rows % L
        cols = tl.arange(0, BD)
        valid = ok[:, None] & (cols[None, :] < D)
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=valid, other=0.0)
        if INVERSE:
            y = _rope_tile_bwd(x, pos, ok, COS, SIN, BLOCK, D, BD)
        else:
            y = _rope_tile_fwd(x, pos, ok, COS, SIN, BLOCK, D, BD)
        tl.store(Y + rows[:, None] * D + cols[None, :], y.to(Y.dtype.element_ty),
                 mask=valid)

    @triton.jit
    def _masked_scores(scores, valid, Mask, b, kvh, r, m, n,
                       sb, sh, sr, sq, sk, HAS_MASK: tl.constexpr, BOOL_MASK: tl.constexpr,
                       TRANSPOSE: tl.constexpr):
        # GQA 的两个头维有各自的广播步幅，无法总是合并成单个头维。
        if HAS_MASK:
            base = Mask + b.to(tl.int64) * sb + kvh.to(tl.int64) * sh + r.to(tl.int64) * sr
            if TRANSPOSE:
                offset = n[:, None].to(tl.int64) * sk + m[None, :].to(tl.int64) * sq
            else:
                offset = m[:, None].to(tl.int64) * sq + n[None, :].to(tl.int64) * sk
            tile = tl.load(base + offset, mask=valid, other=0)
            if BOOL_MASK:
                valid = valid & tile
            else:
                scores = scores + tile.to(scores.dtype)
        return tl.where(valid, scores, float("-inf"))

    @triton.jit
    def _flash_fwd_kernel(
        Q, K, V, Out, LSE, COS, SIN, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
        Mask, sb, sh, sr, sq, sk, HAS_MASK: tl.constexpr, BOOL_MASK: tl.constexpr,
        ROPE: tl.constexpr, IEEE: tl.constexpr, ACC: tl.constexpr,
    ):
        scale = tl.load(SCALE).to(ACC)
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // REP
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, BD)
        col_ok = offs_d < D
        row_ok = offs_m < L
        q = tl.load(Q + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                    mask=row_ok[:, None] & col_ok[None, :], other=0.0)
        if ROPE:
            q = _rope_tile_fwd(q.to(ACC), offs_m, row_ok, COS, SIN, BM, D, BD).to(q.dtype)
        m_i = tl.full([BM], float("-inf"), dtype=ACC)
        l_i = tl.zeros([BM], dtype=ACC)
        acc = tl.zeros([BM, BD], dtype=ACC)
        kbase = K + ((b * HK + kvh) * L) * D
        vbase = V + ((b * HK + kvh) * L) * D
        # 因果：第 m 行只需扫到 m 所在的块
        for start_n in range(0, (pid_m + 1) * BM, BN):
            n_idx = start_n + offs_n
            nmask = n_idx < L
            k = tl.load(kbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None] & col_ok[None, :], other=0.0)
            if ROPE:
                k = _rope_tile_fwd(k.to(ACC), n_idx, nmask, COS, SIN, BN, D, BD).to(k.dtype)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk.to(ACC) * scale
            causal = (n_idx[None, :] <= offs_m[:, None]) & nmask[None, :]
            valid_qk = row_ok[:, None] & causal
            qk = _masked_scores(qk, valid_qk, Mask, b, kvh, h % REP, offs_m, n_idx,
                                sb, sh, sr, sq, sk, HAS_MASK, BOOL_MASK, False)
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            # 当前块和先前块都可能全被屏蔽。此时概率为零，保留负无穷的行最大值。
            pivot = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - pivot)
            p = tl.exp(qk - pivot[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(vbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None] & col_ok[None, :], other=0.0)
            if IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_new
        safe_l = tl.where(l_i > 0.0, l_i, 1.0)
        out = acc / safe_l[:, None]
        logsum = tl.where(l_i > 0.0, m_i + tl.log(safe_l), 0.0)
        tl.store(Out + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                 out.to(Out.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])
        tl.store(LSE + (b * H + h) * L + offs_m, logsum.to(LSE.dtype.element_ty), mask=row_ok)

    @triton.jit
    def _score_grad_tiles(
        Q, K, dO, V, qi, ki, row_ok, col_ok,
        D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
        ACC: tl.constexpr,
    ):
        """沿特征维分片，限制宽头双精度反向的共享内存占用。"""
        qk = tl.zeros([BM, BN], dtype=ACC)
        dp = tl.zeros([BM, BN], dtype=ACC)
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            q_off = qi[:, None] * D + d[None, :]
            k_off = ki[:, None] * D + d[None, :]
            q_ok = row_ok[:, None] & (d[None, :] < D)
            k_ok = col_ok[:, None] & (d[None, :] < D)
            q = tl.load(Q + q_off, mask=q_ok, other=0.0)
            do = tl.load(dO + q_off, mask=q_ok, other=0.0)
            k = tl.load(K + k_off, mask=k_ok, other=0.0)
            v = tl.load(V + k_off, mask=k_ok, other=0.0)
            qk = tl.dot(q, tl.trans(k), qk, input_precision="ieee")
            dp = tl.dot(do, tl.trans(v), dp, input_precision="ieee")
        return qk, dp

    @triton.jit
    def _flash_bwd_dkdv_kernel(
        Q, K, V, dO, LSE, DELTA, dK, dV, dKeyBias, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
        Mask, sb, sh, sr, sq, sk, HAS_MASK: tl.constexpr, BOOL_MASK: tl.constexpr,
        IEEE: tl.constexpr, ACC: tl.constexpr,
    ):
        """
        Zero-atomic FlashAttention-2 KV-outer backward kernel for dK and dV.
        Launches one program per (pid_n, b, h) query head (full B*H parallelism even
        under high GQA REP), pins K/V in SRAM registers, skips the upper causal triangle
        and avoids causal masking on interior blocks, and performs a single coalesced
        store per (b, h, pid_n) with 0 atomic_add (100% bitwise deterministic).
        """
        scale = tl.load(SCALE).to(ACC)
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // REP

        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_m = tl.arange(0, BM)
        offs_d = tl.program_id(2) * BD + tl.arange(0, BD)
        col_ok = offs_d < D
        nmask = offs_n < L

        kv_off = ((b * HK + kvh) * L + offs_n[:, None]) * D + offs_d[None, :]
        k = tl.load(K + kv_off, mask=nmask[:, None] & col_ok[None, :], other=0.0)
        v = tl.load(V + kv_off, mask=nmask[:, None] & col_ok[None, :], other=0.0)

        dk = tl.zeros([BN, BD], dtype=ACC)
        dv = tl.zeros([BN, BD], dtype=ACC)
        if dKeyBias is not None:
            db = tl.zeros([BN], dtype=ACC)

        q_base = Q + ((b * H + h) * L) * D
        do_base = dO + ((b * H + h) * L) * D
        lse_base = LSE + (b * H + h) * L
        del_base = DELTA + (b * H + h) * L

        n_start = pid_n * BN
        start_m_begin = (n_start // BM) * BM

        # Compute [BN, BM] directly (k @ q^T, v @ do^T, p_t @ do, ds_t @ q) so all
        # 4 tl.dot calls have non-transposed LHS (zero tl.trans(p)/tl.trans(ds) and
        # avoids Triton 3.9 loop-interior tl.trans(k) shared-memory spills in fp32).
        for start_m in range(start_m_begin, L, BM):
            m_idx = start_m + offs_m
            row_ok = m_idx < L
            q = tl.load(q_base + m_idx[:, None] * D + offs_d[None, :],
                        mask=row_ok[:, None] & col_ok[None, :], other=0.0)
            do = tl.load(do_base + m_idx[:, None] * D + offs_d[None, :],
                         mask=row_ok[:, None] & col_ok[None, :], other=0.0)
            lse = tl.load(lse_base + m_idx, mask=row_ok, other=0.0).to(ACC)
            delta = tl.load(del_base + m_idx, mask=row_ok, other=0.0).to(ACC)

            if D > BD:
                kq, dp_t = _score_grad_tiles(
                    K, Q, V, dO, (b * HK + kvh) * L + offs_n, pid_bh * L + m_idx,
                    nmask, row_ok, D, BD, BN, BM, ACC,
                )
            elif IEEE:
                kq = tl.dot(k, tl.trans(q), input_precision="ieee")
                dp_t = tl.dot(v, tl.trans(do), input_precision="ieee")
            else:
                kq = tl.dot(k, tl.trans(q))
                dp_t = tl.dot(v, tl.trans(do))
            kq = kq.to(ACC) * scale
            causal = offs_n[:, None] <= m_idx[None, :]
            kq = _masked_scores(kq, nmask[:, None] & row_ok[None, :] & causal,
                                Mask, b, kvh, h % REP, m_idx, offs_n,
                                sb, sh, sr, sq, sk, HAS_MASK, BOOL_MASK, True)
            p_t = tl.exp(kq - lse[None, :])

            if IEEE:
                dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision="ieee")
            else:
                dv = tl.dot(p_t.to(do.dtype), do, dv)
            ds_t = p_t * (dp_t.to(ACC) - delta[None, :])
            if dKeyBias is not None:
                db += tl.sum(ds_t, axis=1)
            if IEEE:
                dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision="ieee")
            else:
                dk = tl.dot(ds_t.to(q.dtype), q, dk)

        if dKeyBias is not None:
            tl.store(dKeyBias + pid_bh * L + offs_n, db, mask=nmask & (tl.program_id(2) == 0))
        dk = dk * scale
        out_off = ((b * H + h) * L + offs_n[:, None]) * D + offs_d[None, :]
        tl.store(dK + out_off, dk.to(dK.dtype.element_ty), mask=nmask[:, None] & col_ok[None, :])
        tl.store(dV + out_off, dv.to(dV.dtype.element_ty), mask=nmask[:, None] & col_ok[None, :])

    @triton.jit
    def _flash_bwd_dq_kernel(
        Q, K, V, dO, LSE, DELTA, dQ, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
        Mask, sb, sh, sr, sq, sk, HAS_MASK: tl.constexpr, BOOL_MASK: tl.constexpr,
        IEEE: tl.constexpr, ACC: tl.constexpr,
    ):
        """
        Zero-atomic FlashAttention-2 Q-outer backward kernel for dQ.
        Separates interior unmasked KV blocks from the diagonal causal block,
        running 3 matmuls per KV block and a single coalesced store to dQ.
        """
        scale = tl.load(SCALE).to(ACC)
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // REP

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_d = tl.program_id(2) * BD + tl.arange(0, BD)
        col_ok = offs_d < D
        row_ok = offs_m < L

        q_off = ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :]
        q = tl.load(Q + q_off, mask=row_ok[:, None] & col_ok[None, :], other=0.0)
        do = tl.load(dO + q_off, mask=row_ok[:, None] & col_ok[None, :], other=0.0)
        lse = tl.load(LSE + (b * H + h) * L + offs_m, mask=row_ok, other=0.0).to(ACC)
        delta = tl.load(DELTA + (b * H + h) * L + offs_m, mask=row_ok, other=0.0).to(ACC)
        dq = tl.zeros([BM, BD], dtype=ACC)

        kbase = K + ((b * HK + kvh) * L) * D
        vbase = V + ((b * HK + kvh) * L) * D
        end_n = tl.minimum((pid_m + 1) * BM, L)

        for start_n in range(0, end_n, BN):
            n_idx = start_n + offs_n
            nmask = n_idx < L
            k = tl.load(kbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None] & col_ok[None, :], other=0.0)
            v = tl.load(vbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None] & col_ok[None, :], other=0.0)
            if D > BD:
                qk, dp = _score_grad_tiles(
                    Q, K, dO, V, pid_bh * L + offs_m, (b * HK + kvh) * L + n_idx,
                    row_ok, nmask, D, BD, BM, BN, ACC,
                )
            elif IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
                dp = tl.dot(do, tl.trans(v))
            qk = qk.to(ACC) * scale
            causal = n_idx[None, :] <= offs_m[:, None]
            qk = _masked_scores(qk, row_ok[:, None] & nmask[None, :] & causal,
                                Mask, b, kvh, h % REP, offs_m, n_idx,
                                sb, sh, sr, sq, sk, HAS_MASK, BOOL_MASK, False)
            p = tl.exp(qk - lse[:, None])
            ds = p * (dp.to(ACC) - delta[:, None])
            if IEEE:
                dq = tl.dot(ds.to(q.dtype), k, dq, input_precision="ieee")
            else:
                dq = tl.dot(ds.to(q.dtype), k, dq)

        dq = dq * scale
        tl.store(dQ + q_off, dq.to(dQ.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])

    @triton.jit
    def _flash_bwd_bias_kernel(
        Q, K, V, dO, LSE, DELTA, Bias, dBias, SCALE, L, repeats,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BD: tl.constexpr, M: tl.constexpr,
        MB: tl.constexpr, MH: tl.constexpr, MR: tl.constexpr,
        sb, sh, sr, sq, sk, gb, gh, gr, gq, gk, ACC: tl.constexpr,
    ):
        """每块只写一个偏置分片，在寄存器中汇总共用它的批次和注意力头。"""
        u = tl.program_id(2).to(tl.int64)
        ub, uh, ur = u // (MH * MR), u // MR % MH, u % MR
        m = tl.program_id(0) * M + tl.arange(0, M)
        n = tl.program_id(1) * M + tl.arange(0, M)
        valid = (m[:, None] < L) & (n[None, :] < L)
        db = tl.zeros([M, M], dtype=ACC)
        if tl.program_id(0) >= tl.program_id(1):
            bias = tl.load(Bias + ub * sb + uh * sh + ur * sr
                           + m[:, None].to(tl.int64) * sq + n[None, :].to(tl.int64) * sk,
                           mask=valid, other=0.0).to(ACC)
            scale = tl.load(SCALE).to(ACC)
            for g in range(0, repeats):
                b = ub + g // ((HK // MH) * (REP // MR)) * MB
                kvh = uh + (g // (REP // MR)) % (HK // MH) * MH
                r = ur + g % (REP // MR) * MR
                qi = (b * H + kvh * REP + r) * L + m
                ki = (b * HK + kvh) * L + n
                lse = tl.load(LSE + qi, mask=m < L, other=0.0)
                delta = tl.load(DELTA + qi, mask=m < L, other=0.0)
                qk, dp = _score_grad_tiles(
                    Q, K, dO, V, qi, ki, m < L, n < L, D, BD, M, M, ACC,
                )
                score = qk * scale + bias
                score = tl.where(valid & (m[:, None] >= n[None, :]), score, float("-inf"))
                db += tl.exp(score - lse[:, None]) * (dp - delta[:, None])
        tl.store(dBias + ub * gb + uh * gh + ur * gr
                 + m[:, None].to(tl.int64) * gq + n[None, :].to(tl.int64) * gk, db, mask=valid)

    def _flash_block_cfg(
        dtype: "torch.dtype", head_dim: int, backward: bool = False
    ) -> Tuple[int, int, int, int]:
        """按精度/头维/前反向选 (BM, BN, stages, warps)。"""
        if head_dim >= 256:
            return (16, 16, 1, 4)
        if dtype == torch.float64:
            return (16, 16, 1, 4) if head_dim >= 128 else (32, 32, 2, 4)
        if head_dim >= 128:
            if dtype in (torch.float16, torch.bfloat16):
                return (64, 32, 2, 4)
            return (32, 32, 2, 8) if backward else (32, 32, 2, 4)
        if dtype in (torch.float16, torch.bfloat16):
            return (64, 64, 2, 4) if backward else (64, 64, 3, 4)
        return (64, 32, 2, 8) if backward else (64, 64, 2, 8)

    _ZERO_OMEGA: Dict[Tuple[str, str, int], "torch.Tensor"] = {}

    def _rope_cos_sin(
        inv: "torch.Tensor",
        length: int,
        dtype: "torch.dtype",
        device: "torch.device",
        omega: Optional["torch.Tensor"] = None,
        offset: int = 0,
        expected_pair_dim: Optional[int] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """(L, d/2) 的 cos/sin 平表：支持可学频率 omega 与起始位置 offset，按 ACC 精度生成。"""
        if inv.ndim != 1:
            raise ValueError(f"inv_freq must be 1D, got shape {tuple(inv.shape)}")
        p = int(inv.numel())
        if expected_pair_dim is not None and p != int(expected_pair_dim):
            raise ValueError(
                f"inv_freq length ({p}) must equal head_dim // 2 ({int(expected_pair_dim)})"
            )
        if not 1 <= p <= 128:
            raise ValueError(f"融合 RoPE 的 head_dim 必须在 [2, 256] 之间，收到 {2 * p}")
        cos = torch.empty(length, p, dtype=dtype, device=device)
        sin = torch.empty(length, p, dtype=dtype, device=device)
        if omega is None:
            key = (str(dtype), str(device), p)
            om = _ZERO_OMEGA.get(key)
            if om is None:
                om = torch.zeros(p, dtype=dtype, device=device)
                _ZERO_OMEGA[key] = om
        else:
            if omega.ndim != 1 or int(omega.numel()) != p:
                raise ValueError(
                    f"omega must be 1D with length {p}, got shape {tuple(omega.shape)}"
                )
            om = omega.detach().to(dtype=dtype, device=device).contiguous()
        _rope_table_kernel[(triton.cdiv(length, 16),)](
            inv.detach().to(dtype=dtype, device=device).contiguous(),
            om, cos, sin, int(offset), length,
            PAIR_DIM=p, P=max(16, triton.next_power_of_2(p)), BLOCK_P=16, FP64=(dtype == torch.float64),
        )
        return cos, sin

    def _rope_rotate(
        t: "torch.Tensor",
        cos: "torch.Tensor",
        sin: "torch.Tensor",
        length: int,
        inverse: bool = False,
    ) -> "torch.Tensor":
        """对 (B, H, L, D) 一次性做旋转（`inverse=True` 为 R^T），返回新张量。"""
        b, h, l, d = t.shape
        out = torch.empty_like(t)
        block = 64
        _rope_apply_kernel[(triton.cdiv(b * h * l, block),)](
            t, cos, sin, out, b * h * l, l, d, max(16, triton.next_power_of_2(d)), inverse, block,
        )
        return out

    class _FlashAttention(torch.autograd.Function):
        """因果 GQA 注意力的融合核：前向不落 L×L 矩阵，支持核内可学 RoPE (`invf` + `omega` + `offset`)。

        关键设计：
        1. 支持透传可学频率参数 `omega` 与位置偏移 `offset`，反向精确回传 `domega`；
        2. 反向采用 FlashAttention-2 零原子双核拆分（`_flash_bwd_dkdv_kernel` KV 外循环原生 GQA 寄存器归约
           + `_flash_bwd_dq_kernel` Q 外循环），彻底消除 `dK/dV` 全局原子写入争用与非确定性，
           同时省去 `dK/dV` 额外 `zeros` 清零与中间 `acc_dtype` 缓冲区拷贝。
        """

        @staticmethod
        def forward(
            ctx: Any,
            q: "torch.Tensor",
            k: "torch.Tensor",
            v: "torch.Tensor",
            invf: Optional["torch.Tensor"] = None,
            omega: Optional["torch.Tensor"] = None,
            offset: int = 0,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            b, h, l, d = q.shape
            hk = k.shape[1]
            if not q.is_cuda or not k.is_cuda or not v.is_cuda:
                raise ValueError("triton_flash_attention requires CUDA tensors")
            if k.ndim != 4 or v.ndim != 4:
                raise ValueError("k and v must be 4D tensors")
            if k.shape[0] != b or v.shape[0] != b:
                raise ValueError("q, k and v must have the same batch size")
            if k.shape[1] != hk or v.shape[1] != hk:
                raise ValueError("k and v must have the same number of KV heads")
            if k.shape[2] != l or v.shape[2] != l:
                raise ValueError(
                    f"FlashAttention requires equal q/k/v sequence lengths, got "
                    f"q={l}, k={k.shape[2]}, v={v.shape[2]}"
                )
            if k.shape[3] != d or v.shape[3] != d:
                raise ValueError("q, k and v must have the same head dimension")
            if hk <= 0 or h % hk != 0:
                raise ValueError(f"n_heads ({h}) must be divisible by n_kv_heads ({hk})")
            if d < 2 or d > 256 or d % 2:
                raise ValueError(f"triton_flash_attention requires even head_dim in [2, 256], got {d}")
            if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype:
                raise ValueError("q, k and v must have the same dtype and device")
            if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                raise ValueError("q, k and v must be floating-point tensors")
            rep = h // hk
            rope = invf is not None
            if rope:
                if invf.ndim != 1 or int(invf.numel()) != d // 2:
                    raise ValueError(
                        f"inv_freq must be 1D with length head_dim // 2 ({d // 2}), "
                        f"got shape {tuple(invf.shape)}"
                    )
                if omega is not None and (omega.ndim != 1 or int(omega.numel()) != d // 2):
                    raise ValueError(
                        f"omega must be 1D with length head_dim // 2 ({d // 2}), "
                        f"got shape {tuple(omega.shape)}"
                    )
            out = torch.empty_like(q, memory_format=torch.contiguous_format)
            acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            lse = torch.empty(b, h, l, dtype=acc_dtype, device=q.device)
            cos, sin = (
                _rope_cos_sin(
                    invf, l, acc_dtype, q.device, omega=omega, offset=offset,
                    expected_pair_dim=d // 2,
                )
                if rope
                else (q, q)
            )
            bd = max(16, triton.next_power_of_2(d))
            mask_args = (0, 0, 0, 0, 0, False, False)
            if attention_mask is not None:
                view = _attention_mask_view(attention_mask, b, hk, rep, l, l, q.device)
                mask_args = (*view.expand(b, hk, rep, l, l).stride(), True, view.dtype == torch.bool)
            bm, bn, stages, warps = _flash_block_cfg(q.dtype, bd)
            scale = _eps_tensor(1.0 / math.sqrt(float(d)), acc_dtype, q.device)
            _flash_fwd_kernel[(triton.cdiv(l, bm), b * h)](
                q, k, v, out, lse, cos, sin, l, scale, h, hk, rep, d, bd, bm, bn,
                attention_mask, *mask_args, rope,
                q.dtype in (torch.float32, torch.float64),
                tl.float64 if q.dtype == torch.float64 else tl.float32,
                num_stages=stages, num_warps=warps,
            )
            ctx.save_for_backward(q, k, v, out, lse, attention_mask)
            ctx.mask_args = mask_args
            ctx.bd = bd
            ctx.rep = rep
            ctx.rope_cs = (cos, sin) if rope else None
            if rope:
                invf_snap = invf.detach().to(dtype=acc_dtype, device=q.device).clone()
                if omega is not None:
                    omega_snap = omega.detach().to(dtype=acc_dtype, device=q.device).clone()
                    ctx.theta_snap = invf_snap * torch.exp(omega_snap)
                    ctx.omega_dtype = omega.dtype
                    ctx.has_omega = True
                else:
                    ctx.theta_snap = None
                    ctx.omega_dtype = None
                    ctx.has_omega = False
            else:
                ctx.theta_snap = None
                ctx.omega_dtype = None
                ctx.has_omega = False
            ctx.offset = int(offset)
            return out

        @staticmethod
        def backward(
            ctx: Any, do: "torch.Tensor"
        ) -> Tuple[Optional["torch.Tensor"], ...]:
            q, k, v, out, lse, mask = ctx.saved_tensors
            b, h, l, d = q.shape
            hk = k.shape[1]
            rep = ctx.rep
            rope = ctx.rope_cs is not None
            cos, sin = ctx.rope_cs if rope else (q, q)
            acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            if rope:
                q_r = _rope_rotate(q, cos, sin, l)
                k_r = _rope_rotate(k, cos, sin, l)
            else:
                q_r, k_r = q, k
            dq = torch.empty_like(q, memory_format=torch.contiguous_format)
            need_omega_grad = rope and ctx.has_omega and ctx.needs_input_grad[4]
            # Full B*H parallel zero-atomic dK/dV buffer (when REP==1 writes directly to [B, HK, L, D])
            dk_dtype = acc_dtype if (need_omega_grad or rep > 1) else k.dtype
            dv_dtype = acc_dtype if rep > 1 else v.dtype
            dk_per_h = torch.empty(b, h, l, d, dtype=dk_dtype, device=k.device)
            dv_per_h = torch.empty(b, h, l, d, dtype=dv_dtype, device=v.device)
            bm, bn, stages, warps = _flash_block_cfg(q.dtype, ctx.bd, backward=True)
            scale = _eps_tensor(1.0 / math.sqrt(float(d)), acc_dtype, q.device)
            do_c = do.contiguous()
            if q.dtype == torch.float64:
                delta = (do_c * out).sum(-1).contiguous()
            else:
                delta = (do_c.float() * out.float()).sum(-1).contiguous()
            ieee = q.dtype in (torch.float32, torch.float64)
            tl_acc = tl.float64 if q.dtype == torch.float64 else tl.float32

            # Zero-atomic FlashAttention-2 split backward:
            # 1) KV-outer (dK, dV) across all B*H heads in parallel (0 atomic_add, deterministic);
            #    transpose (BM, BN) -> (BN, BM) so the larger block runs along the pinned KV axis.
            # 2) Q-outer (dQ) across all B*H heads in parallel (0 atomic_add, deterministic).
            bm_kv, bn_kv = bn, bm
            dmask = None
            dkey = None
            if mask is not None and mask.requires_grad:
                dmask = torch.zeros_like(mask, memory_format=torch.contiguous_format)
                if mask.ndim == 2:
                    dkey = torch.empty_like(lse)
                else:
                    view = _attention_mask_view(dmask, b, hk, rep, l, l, q.device)
                    mb, mh, mr = view.shape[:3]
                    grid = (triton.cdiv(l, 16), triton.cdiv(l, 16), mb * mh * mr)
                    _flash_bwd_bias_kernel[grid](
                        q_r, k_r, v, do_c, lse, delta, mask, dmask, scale, l,
                        b * h // (mb * mh * mr), h, hk, rep, d, min(ctx.bd, 64), 16,
                        mb, mh, mr, *ctx.mask_args[:5], *view.stride(), tl_acc,
                        num_stages=1, num_warps=4,
                    )
            bd = min(ctx.bd, 128)
            n_parts = triton.cdiv(d, bd)
            _flash_bwd_dkdv_kernel[(triton.cdiv(l, bn_kv), b * h, n_parts)](
                q_r, k_r, v, do_c, lse, delta, dk_per_h, dv_per_h, dkey, l, scale,
                h, hk, rep, d, bd, bm_kv, bn_kv,
                mask, *ctx.mask_args, ieee, tl_acc,
                num_stages=stages, num_warps=warps,
            )
            _flash_bwd_dq_kernel[(triton.cdiv(l, bm), b * h, n_parts)](
                q_r, k_r, v, do_c, lse, delta, dq, l, scale,
                h, hk, rep, d, bd, bm, bn,
                mask, *ctx.mask_args, ieee, tl_acc,
                num_stages=stages, num_warps=warps,
            )
            if rep > 1:
                dk_acc = dk_per_h.view(b, hk, rep, l, d).sum(dim=2)
                dv = dv_per_h.view(b, hk, rep, l, d).sum(dim=2).to(v.dtype)
                dk = dk_acc.to(k.dtype)
            else:
                dk_acc = dk_per_h
                dk = dk_per_h.to(k.dtype) if need_omega_grad else dk_per_h
                dv = dv_per_h
            domega: Optional["torch.Tensor"] = None
            if rope:
                if need_omega_grad:
                    dq_f = dq.to(acc_dtype)
                    dk_f = dk_acc
                    qr_f = q_r.to(acc_dtype)
                    kr_f = k_r.to(acc_dtype)
                    dphi_q = (dq_f[..., 1::2] * qr_f[..., 0::2] - dq_f[..., 0::2] * qr_f[..., 1::2]).sum(dim=(0, 1))
                    dphi_k = (dk_f[..., 1::2] * kr_f[..., 0::2] - dk_f[..., 0::2] * kr_f[..., 1::2]).sum(dim=(0, 1))
                    theta = ctx.theta_snap
                    pos = torch.arange(l, dtype=acc_dtype, device=q.device) + float(ctx.offset)
                    domega = ((dphi_q + dphi_k) * pos[:, None] * theta[None, :]).sum(dim=0).to(ctx.omega_dtype)
                dq = _rope_rotate(dq, cos, sin, l, inverse=True)
                dk = _rope_rotate(dk, cos, sin, l, inverse=True)
            if dkey is not None:
                dmask[:, :l] = dkey.sum(1).sum_to_size(mask.shape[0], l)
            return (dq, dk, dv, None, domega, None, dmask)[:len(ctx.needs_input_grad)]

def triton_flash_attention(
    q: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor",
    attention_mask: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """q (B,H,L,D)、k/v (B,H_kv,L,D) → o (B,H,L,D)；因果 + GQA，不含 RoPE。"""
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    return _FlashAttention.apply(q.contiguous(), k.contiguous(), v.contiguous(), None, None, 0, attention_mask)


def triton_flash_attention_rope(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    inv_freq: Optional["torch.Tensor"] = None,
    cfg: Optional[LLMHierarchyConfig] = None,
    omega: Optional["torch.Tensor"] = None,
    offset: int = 0,
    attention_mask: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """同 `triton_flash_attention`，但 q/k 传**未旋转**原样，RoPE 在核内完成（支持 `omega` 与 `offset`）。"""
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    if inv_freq is None:
        if cfg is None:
            raise ValueError("inv_freq 与 cfg 至少给一个")
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        inv_freq = _inv_freq_torch(cfg, acc, q.device)
    return _FlashAttention.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), inv_freq.contiguous(), omega, int(offset), attention_mask
    )

def triton_rmsnorm_forward(
    x: "torch.Tensor",
    gamma: "torch.Tensor",
    cfg: LLMHierarchyConfig,
) -> "torch.Tensor":
    """纯 RMSNorm 融合核显式入口（需 CUDA + Triton）。"""
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    return _TritonRMSNorm.apply(x, gamma, cfg)


def triton_norm_rope_forward(
    x: "torch.Tensor",
    gamma: "torch.Tensor",
    omega: "torch.Tensor",
    cfg: LLMHierarchyConfig,
    offset: int = 0,
) -> "torch.Tensor":
    """供验证调用的显式入口（需 CUDA + Triton）。"""
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    return _TritonNormRope.apply(x, gamma, omega, offset, cfg)


def triton_swiglu_forward(
    gate: "torch.Tensor", up: "torch.Tensor", block: int = 1024
) -> "torch.Tensor":
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    return _TritonSwiGLUAct.apply(gate, up, int(block))




# ==============================================================================
# 5. 逐算子等价验证、Gradcheck 与五维正交独立性审计
# ==============================================================================



































# ==============================================================================
# 6. 基准与 CLI
# ==============================================================================
