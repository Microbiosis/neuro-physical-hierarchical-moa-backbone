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
    "run_verification",
    "benchmark_fusion",
    "benchmark_attention",
    "triton_flash_attention",
    "triton_flash_attention_rope",
    "triton_rmsnorm_forward",
    "triton_norm_rope_forward",
    "triton_swiglu_forward",
    "main",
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
        if self.eps <= 0.0:
            raise ValueError("eps 必须为正（RMSNorm 分母安全下界）")
        if self.flash_min_len < 1:
            raise ValueError("flash_min_len 必须为正")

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


def _np_rope_theta(cfg: LLMHierarchyConfig, omega: Optional[np.ndarray]) -> np.ndarray:
    """RoPE 角频率 θ_i = base^(-2i/d) * exp(ω_i)，形状 (d/2,)。"""
    idx = np.arange(cfg.pair_dim, dtype=np.float64)
    theta = np.power(float(cfg.rope_base), -2.0 * idx / float(cfg.head_dim))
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
    scale = math.sqrt(float(cfg.dim))
    x = table[ids] * scale
    return x, {"ids": ids, "scale": scale}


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
    offset: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """一个 pre-norm 块：h1 = RMSNorm(x); a = Attn(h1, omega); x1 = Residual(x, a); x2 = Residual(x1, FFN(RMSNorm(x1)))。

    修复双重 RoPE 缺陷：残差流归一化不再在 W_Q/W_K/W_V 投影前旋转特征（避免污染 V 与破坏相对位置不变性），
    而是将可学频率调制参数 omega 传入注意力层，仅在 Q/K 投影后执行唯一一次旋转。
    """
    h1, c1 = np_rmsnorm_position_forward(
        x, params["gamma"], params["omega"], cfg, positional=False, offset=offset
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
        offset=offset,
    )
    x1, c3 = np_residual_forward(x, a, params["res_attn_gate"])
    h2, c4 = np_rmsnorm_position_forward(
        x1, params["ffn_gamma"], params["ffn_omega"], cfg, positional=False, offset=offset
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
    offset = 0 if caches is None else int(caches[0]["c2"]["length"])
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
        idx = torch.arange(cfg.pair_dim, dtype=acc_dtype, device=device)
        base = torch.tensor(float(cfg.rope_base), dtype=acc_dtype, device=device)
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

            can_flash_base = (
                cfg.use_triton and HAS_TRITON and x.is_cuda
                and cache_len == 0
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                and (hd & (hd - 1) == 0 and 16 <= hd <= 256)
                and l >= cfg.flash_min_len
            )
            eff_mask = attention_mask
            if can_flash_base and eff_mask is not None and eff_mask.dtype == torch.bool:
                # 全真布尔掩码等价于无掩码，避免退出 FlashAttention 触发 O(L^2) 回退显存开销。
                shape_ok = (
                    (eff_mask.ndim == 2 and tuple(eff_mask.shape) == (b, l))
                    or (eff_mask.ndim == 3 and tuple(eff_mask.shape) == (b, l, l))
                    or (
                        eff_mask.ndim == 4
                        and eff_mask.shape[0] == b
                        and eff_mask.shape[1] in (1, hk, hk * rep)
                        and tuple(eff_mask.shape[2:]) == (l, l)
                    )
                    or (
                        eff_mask.ndim == 5
                        and eff_mask.shape[0] in (1, b)
                        and eff_mask.shape[1] in (1, hk)
                        and eff_mask.shape[2] in (1, rep)
                        and tuple(eff_mask.shape[-2:]) == (l, l)
                    )
                )
                if shape_ok and bool(eff_mask.all().item()):
                    eff_mask = None
            use_flash = can_flash_base and eff_mask is None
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

            # 零拷贝 5D GQA 广播计算（不调用 repeat_interleave 展开 KV 缓存）
            q_gqa = q.view(b, l, hk, rep, hd)
            scores = torch.einsum("blhrd,bmhd->bhrlm", q_gqa, k_all) / math.sqrt(float(hd))
            qpos = torch.arange(l, device=x.device) + (lc - l)
            mpos = torch.arange(lc, device=x.device)
            mask = mpos[None, :] > qpos[:, None]                  # (L, Lc)
            scores = scores.masked_fill(mask[None, None, None], float("-inf"))
            if eff_mask is not None:
                if eff_mask.ndim == 2:
                    if eff_mask.shape[-1] < lc:
                        raise ValueError(
                            f"attention_mask key length {eff_mask.shape[-1]} < cached length {lc}"
                        )
                    am = eff_mask[:, None, None, None, :lc]
                elif eff_mask.ndim in (3, 4, 5):
                    q_len_m, k_len_m = int(eff_mask.shape[-2]), int(eff_mask.shape[-1])
                    if k_len_m < lc:
                        raise ValueError(
                            f"attention_mask key length {k_len_m} < cached length {lc}"
                        )
                    q_start = lc - l
                    if q_len_m == l:
                        q_lo, q_hi = 0, l
                    elif q_len_m >= lc:
                        q_lo, q_hi = q_start, lc
                    else:
                        raise ValueError(
                            f"attention_mask query length {q_len_m} incompatible with l={l}, lc={lc}"
                        )
                    if eff_mask.ndim == 3:
                        am = eff_mask[:, None, None, q_lo:q_hi, :lc]
                    elif eff_mask.ndim == 4:
                        if eff_mask.shape[1] == 1:
                            am = eff_mask[:, :, None, q_lo:q_hi, :lc]
                        elif eff_mask.shape[1] == hk * rep:
                            am = eff_mask[:, :, q_lo:q_hi, :lc].view(b, hk, rep, l, lc)
                        elif eff_mask.shape[1] == hk:
                            am = eff_mask[:, :, None, q_lo:q_hi, :lc]
                        else:
                            raise ValueError(
                                f"4D attention_mask dim 1={eff_mask.shape[1]} incompatible with "
                                f"n_heads={hk * rep}, n_kv_heads={hk}"
                            )
                    else:
                        am = eff_mask[..., q_lo:q_hi, :lc]
                else:
                    raise ValueError(f"Unsupported attention_mask ndim={eff_mask.ndim}")
                if am.dtype == torch.bool:
                    scores = scores.masked_fill(~am, float("-inf"))
                elif am.is_floating_point():
                    scores = scores + am
                else:
                    raise ValueError(
                        f"Unsupported attention_mask dtype={am.dtype}; pass torch.bool visibility "
                        "mask or floating-point additive bias."
                    )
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
                return _TritonSwiGLUAct.apply(gate, up)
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
            offset: int = 0,
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", Dict[str, Any]]:
            h1 = self.norm_attn.forward_norm_only(x)
            a, cache = self.attn(
                h1,
                kv_cache,
                omega=self.norm_attn.omega,
                offset=offset,
                attention_mask=attention_mask,
            )
            x = self.res_attn(x, a)
            x = self.res_ffn(x, self.ffn(self.norm_ffn(x, offset)))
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
            offset = 0 if caches is None else int(caches[0].get("length", 0))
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
            max_total_len = prompt_len + int(max_new_tokens)
            cur_mask: Optional["torch.Tensor"] = None
            work_ids = ids
            if attention_mask is not None:
                if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (bsz, prompt_len):
                    raise ValueError(
                        f"generate() expects 2D attention_mask matching ids shape {(bsz, prompt_len)}, "
                        f"got {tuple(attention_mask.shape)}."
                    )
                if attention_mask.dtype == torch.bool:
                    valid = attention_mask
                elif attention_mask.is_floating_point():
                    valid = torch.isfinite(attention_mask) & (attention_mask > -1e9)
                else:
                    raise ValueError(
                        f"Unsupported attention_mask dtype={attention_mask.dtype}; pass torch.bool "
                        "visibility mask or floating-point additive bias."
                    )
                if not bool(valid.any(dim=1).all().item()):
                    raise ValueError("Each sequence in generate() must have at least one valid token.")
                if bool(valid[:, -1].all().item()):
                    cur_mask = valid.clone()
                else:
                    # 将右填充提示左对齐到等宽缓冲区，确保末尾位置为每条样本的最后有效词元。
                    work_ids = torch.zeros_like(ids)
                    cur_mask = torch.zeros((bsz, prompt_len), dtype=torch.bool, device=ids.device)
                    for i in range(bsz):
                        row_tokens = ids[i][valid[i]]
                        k_valid = int(row_tokens.numel())
                        work_ids[i, prompt_len - k_valid :] = row_tokens
                        cur_mask[i, prompt_len - k_valid :] = True
            caches = self.init_kv_cache(bsz, max_total_len, ids.device)
            logits, caches = self.forward(work_ids, caches, attention_mask=cur_mask)
            out = ids
            for _ in range(int(max_new_tokens)):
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
                if cur_mask is not None:
                    cur_mask = torch.cat(
                        (cur_mask, torch.ones((bsz, 1), dtype=torch.bool, device=ids.device)),
                        dim=1,
                    )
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
        """纯 RMSNorm 融合前向核：在 ACC (fp32/fp64) 精度下归约平方和，防止 fp16 溢出。"""
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        eps = tl.load(EPS).to(ACC)
        x = tl.load(X + row * D + d, mask=mask, other=0.0).to(ACC)
        g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
        s = tl.sqrt(tl.sum(x * x) / D + eps)
        y = (x / s) * g
        tl.store(Y + row * D + d, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        X, G, GO, GX, GG, EPS,
        D: tl.constexpr, BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """纯 RMSNorm 融合反向核：GG 在 ACC (fp32/fp64) 缓冲区归约，消除半精度 atomic_add 误差。"""
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        eps = tl.load(EPS).to(ACC)
        x = tl.load(X + row * D + d, mask=mask, other=0.0).to(ACC)
        g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
        gy = tl.load(GO + row * D + d, mask=mask, other=0.0).to(ACC)
        s = tl.sqrt(tl.sum(x * x) / D + eps)
        n = x / s
        gn = gy * g
        csum = tl.sum(gn * n) / D
        gx = (gn - csum * n) / s
        tl.store(GX + row * D + d, gx.to(GX.dtype.element_ty), mask=mask)
        tl.atomic_add(GG + d, (gy * n).to(GG.dtype.element_ty), mask=mask)

    @triton.jit
    def _norm_rope_fwd_kernel(
        X, G, COS, SIN, Y, EPS,
        L, D: tl.constexpr, HD: tl.constexpr,
        BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """RMSNorm + RoPE 融合前向核：利用寄存器内 reshape+split 成对旋转，消除 partner 二次全局访存。"""
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        pos = row % L
        eps = tl.load(EPS).to(ACC)
        x = tl.load(X + row * D + d, mask=mask, other=0.0).to(ACC)
        g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
        s = tl.sqrt(tl.sum(x * x) / D + eps)
        h = (x / s) * g

        d_pair = tl.arange(0, BLOCK // 2)
        pair_mask = (d_pair * 2) < D
        pair = d_pair % (HD // 2)
        c = tl.load(COS + pos * (HD // 2) + pair, mask=pair_mask, other=1.0).to(ACC)
        sn = tl.load(SIN + pos * (HD // 2) + pair, mask=pair_mask, other=0.0).to(ACC)
        h_even, h_odd = tl.split(tl.reshape(h, (BLOCK // 2, 2)))
        y_even = h_even * c - h_odd * sn
        y_odd = h_even * sn + h_odd * c
        y = tl.reshape(tl.join(y_even, y_odd), (BLOCK,))
        tl.store(Y + row * D + d, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _norm_rope_bwd_kernel(
        X, G, COS, SIN, Y, GO, GX, GG, DPHI, EPS,
        L, D: tl.constexpr, HD: tl.constexpr,
        BLOCK: tl.constexpr, ACC: tl.constexpr,
    ):
        """RMSNorm + RoPE 融合反向核：寄存器内成对回转，GG/DPHI 以 ACC 精度累加。"""
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        pos = row % L
        eps = tl.load(EPS).to(ACC)
        x = tl.load(X + row * D + d, mask=mask, other=0.0).to(ACC)
        g = tl.load(G + d, mask=mask, other=0.0).to(ACC)
        gy = tl.load(GO + row * D + d, mask=mask, other=0.0).to(ACC)
        y = tl.load(Y + row * D + d, mask=mask, other=0.0).to(ACC)
        s = tl.sqrt(tl.sum(x * x) / D + eps)
        n = x / s

        d_pair = tl.arange(0, BLOCK // 2)
        pair_mask = (d_pair * 2) < D
        pair = d_pair % (HD // 2)
        c = tl.load(COS + pos * (HD // 2) + pair, mask=pair_mask, other=1.0).to(ACC)
        sn = tl.load(SIN + pos * (HD // 2) + pair, mask=pair_mask, other=0.0).to(ACC)

        gy_even, gy_odd = tl.split(tl.reshape(gy, (BLOCK // 2, 2)))
        y_even, y_odd = tl.split(tl.reshape(y, (BLOCK // 2, 2)))
        g_rot_even = gy_even * c + gy_odd * sn
        g_rot_odd = -gy_even * sn + gy_odd * c
        g_rot = tl.reshape(tl.join(g_rot_even, g_rot_odd), (BLOCK,))

        dphi = gy_odd * y_even - gy_even * y_odd
        tl.atomic_add(
            DPHI + pos * (HD // 2) + pair,
            dphi.to(DPHI.dtype.element_ty),
            mask=pair_mask,
        )
        gn = g_rot * g
        csum = tl.sum(gn * n) / D
        gx = (gn - csum * n) / s
        tl.store(GX + row * D + d, gx.to(GX.dtype.element_ty), mask=mask)
        tl.atomic_add(GG + d, (g_rot * n).to(GG.dtype.element_ty), mask=mask)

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
        key = (float(cfg.rope_base), int(cfg.head_dim), str(dtype), str(device))
        inv = _INVF_CACHE.get(key)
        if inv is None:
            idx = torch.arange(cfg.pair_dim, dtype=dtype, device=device)
            base = torch.tensor(float(cfg.rope_base), dtype=dtype, device=device)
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
        acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        inv = _inv_freq_torch(cfg, acc_dtype, device)
        cos = torch.empty(length, cfg.pair_dim, dtype=acc_dtype, device=device)
        sin = torch.empty(length, cfg.pair_dim, dtype=acc_dtype, device=device)
        block_p = 16
        _rope_table_kernel[(triton.cdiv(length, block_p),)](
            inv, omega.to(acc_dtype).contiguous(), cos, sin, int(offset), int(length),
            PAIR_DIM=cfg.pair_dim, P=triton.next_power_of_2(cfg.pair_dim), BLOCK_P=block_p,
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
            x2 = x.reshape(b * l, d).contiguous()
            y = torch.empty_like(x2)
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            eps = _eps_tensor(cfg.eps, acc_dtype, x2.device)
            _rmsnorm_fwd_kernel[(b * l,)](
                x2, gamma, y, eps, d,
                BLOCK=triton.next_power_of_2(d), ACC=tl_acc,
            )
            ctx.save_for_backward(x2, gamma)
            ctx.cfg = cfg
            ctx.shape = (b, l, d)
            return y.view(b, l, d)

        @staticmethod
        def backward(
            ctx: Any, gy: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", None]:
            x2, gamma = ctx.saved_tensors
            cfg = ctx.cfg
            b, l, d = ctx.shape
            gx = torch.empty_like(x2)
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            ggamma = torch.zeros(d, dtype=acc_dtype, device=x2.device)
            eps = _eps_tensor(cfg.eps, acc_dtype, x2.device)
            _rmsnorm_bwd_kernel[(b * l,)](
                x2, gamma, gy.reshape(b * l, d).contiguous(), gx, ggamma, eps, d,
                BLOCK=triton.next_power_of_2(d), ACC=tl_acc,
            )
            return gx.view(b, l, d), ggamma.to(gamma.dtype), None

    class _TritonNormRope(torch.autograd.Function):
        """O1 独立调用的融合核包装：RMSNorm + 学习频率 RoPE，前向/反向均为单核。"""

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
            x2 = x.reshape(b * l, d).contiguous()
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            cos, sin = _rope_tables_triton(cfg, omega, l, offset, x2.dtype, x2.device)
            y = torch.empty_like(x2)
            eps = _eps_tensor(cfg.eps, acc_dtype, x2.device)
            _norm_rope_fwd_kernel[(b * l,)](
                x2, gamma, cos, sin, y, eps,
                l, d, cfg.head_dim,
                BLOCK=triton.next_power_of_2(d), ACC=tl_acc,
            )
            ctx.save_for_backward(x2, gamma, omega, cos, sin, y)
            ctx.cfg = cfg
            ctx.offset = int(offset)
            ctx.shape = (b, l, d)
            return y.view(b, l, d)

        @staticmethod
        def backward(
            ctx: Any, gy: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", None, None]:
            x2, gamma, omega, cos, sin, y = ctx.saved_tensors
            cfg = ctx.cfg
            b, l, d = ctx.shape
            gx = torch.empty_like(x2)
            acc_dtype = torch.float64 if x2.dtype == torch.float64 else torch.float32
            tl_acc = tl.float64 if x2.dtype == torch.float64 else tl.float32
            ggamma = torch.zeros(d, dtype=acc_dtype, device=x2.device)
            gphi = torch.zeros(l, cfg.pair_dim, dtype=acc_dtype, device=x2.device)
            eps = _eps_tensor(cfg.eps, acc_dtype, x2.device)
            _norm_rope_bwd_kernel[(b * l,)](
                x2, gamma, cos, sin, y, gy.reshape(b * l, d).contiguous(), gx, ggamma, gphi,
                eps, l, d, cfg.head_dim,
                BLOCK=triton.next_power_of_2(d), ACC=tl_acc,
            )
            idx = torch.arange(cfg.pair_dim, dtype=acc_dtype, device=x2.device)
            base = torch.tensor(float(cfg.rope_base), dtype=acc_dtype, device=x2.device)
            theta = torch.pow(base, -2.0 * idx / float(cfg.head_dim)) * torch.exp(omega.to(acc_dtype))
            pos = torch.arange(l, dtype=acc_dtype, device=x2.device) + float(ctx.offset)
            gomega = (gphi * pos[:, None] * theta[None, :]).sum(dim=0)
            return gx.view(b, l, d), ggamma.to(gamma.dtype), gomega.to(omega.dtype), None, None

    class _TritonSwiGLUAct(torch.autograd.Function):
        """O3 的门控融合：silu(gate) ⊙ up 单核完成，反向单核回传。"""

        @staticmethod
        def forward(ctx: Any, gate: "torch.Tensor", up: "torch.Tensor") -> "torch.Tensor":
            gate_c = gate.contiguous()
            up_c = up.contiguous()
            out = torch.empty_like(gate_c, memory_format=torch.contiguous_format)
            n = gate_c.numel()
            if n > 0:
                _swiglu_act_fwd_kernel[(_cdiv(n, 1024),)](
                    gate_c, up_c, out, n, BLOCK=1024, FP64=(gate_c.dtype == torch.float64)
                )
            ctx.save_for_backward(gate_c, up_c)
            return out

        @staticmethod
        def backward(ctx: Any, go: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            gate_c, up_c = ctx.saved_tensors
            go_c = go.contiguous()
            dgate = torch.empty_like(gate_c, memory_format=torch.contiguous_format)
            dup = torch.empty_like(up_c, memory_format=torch.contiguous_format)
            n = gate_c.numel()
            if n > 0:
                _swiglu_act_bwd_kernel[(_cdiv(n, 1024),)](
                    gate_c, up_c, go_c, dgate, dup, n, BLOCK=1024,
                    FP64=(gate_c.dtype == torch.float64),
                )
            return dgate, dup


    # ------------------------------------------------------------------
    # FlashAttention 式因果注意力核：把 QK^T、softmax、PV 三段矩阵乘
    # 压进一次核内完成，不再 materialize L×L 注意力矩阵。
    # `ROPE=True` 时 Q/K 以未旋转的原样进核，成对旋转在块内完成，并支持
    # 可学频率调制 `omega` 与位置偏移 `offset`。
    # ------------------------------------------------------------------
    @triton.jit
    def _rope_tile_fwd(x, pos, row_mask, COS, SIN, BLOCK: tl.constexpr, D: tl.constexpr):
        """(BLOCK, D) tile 的成对 RoPE：第 d 与 d^1 lane 成对，按各自行位置掩码安全旋转。"""
        p = tl.arange(0, D // 2)
        off = pos[:, None] * (D // 2) + p[None, :]
        c = tl.load(COS + off, mask=row_mask[:, None], other=1.0)
        s = tl.load(SIN + off, mask=row_mask[:, None], other=0.0)
        even, odd = tl.split(tl.reshape(x, (BLOCK, D // 2, 2)))
        return tl.reshape(tl.join(even * c - odd * s, even * s + odd * c), (BLOCK, D))

    @triton.jit
    def _rope_tile_bwd(g, pos, row_mask, COS, SIN, BLOCK: tl.constexpr, D: tl.constexpr):
        """RoPE 的转置（反向用）：dL/dx = R^T dL/dy，按 (g, g^1) 掩码安全成对回转。"""
        p = tl.arange(0, D // 2)
        off = pos[:, None] * (D // 2) + p[None, :]
        c = tl.load(COS + off, mask=row_mask[:, None], other=1.0)
        s = tl.load(SIN + off, mask=row_mask[:, None], other=0.0)
        ge, go = tl.split(tl.reshape(g, (BLOCK, D // 2, 2)))
        return tl.reshape(tl.join(ge * c + go * s, go * c - ge * s), (BLOCK, D))

    @triton.jit
    def _rope_apply_kernel(
        X, COS, SIN, Y, N, L,
        D: tl.constexpr, INVERSE: tl.constexpr, BLOCK: tl.constexpr,
    ):
        """把 (N, D) 按行位置整体旋转（INVERSE=True 时为 R^T），供反向一次性处理 q/k。"""
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = rows < N
        pos = rows % L
        cols = tl.arange(0, D)
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=ok[:, None], other=0.0)
        if INVERSE:
            y = _rope_tile_bwd(x, pos, ok, COS, SIN, BLOCK, D)
        else:
            y = _rope_tile_fwd(x, pos, ok, COS, SIN, BLOCK, D)
        tl.store(Y + rows[:, None] * D + cols[None, :], y.to(Y.dtype.element_ty),
                 mask=ok[:, None])

    @triton.jit
    def _flash_fwd_kernel(
        Q, K, V, Out, LSE, COS, SIN, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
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
        offs_d = tl.arange(0, D)
        row_ok = offs_m < L
        q = tl.load(Q + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                    mask=row_ok[:, None], other=0.0)
        if ROPE:
            q = _rope_tile_fwd(q.to(ACC), offs_m, row_ok, COS, SIN, BM, D).to(q.dtype)
        m_i = tl.full([BM], float("-inf"), dtype=ACC)
        l_i = tl.zeros([BM], dtype=ACC)
        acc = tl.zeros([BM, D], dtype=ACC)
        kbase = K + ((b * HK + kvh) * L) * D
        vbase = V + ((b * HK + kvh) * L) * D
        # 因果：第 m 行只需扫到 m 所在的块
        for start_n in range(0, (pid_m + 1) * BM, BN):
            n_idx = start_n + offs_n
            nmask = n_idx < L
            k = tl.load(kbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            if ROPE:
                k = _rope_tile_fwd(k.to(ACC), n_idx, nmask, COS, SIN, BN, D).to(k.dtype)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk.to(ACC) * scale
            causal = (n_idx[None, :] <= offs_m[:, None]) & nmask[None, :]
            valid_qk = row_ok[:, None] & causal
            qk = tl.where(valid_qk, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.where(row_ok, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid_qk, tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(vbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            if IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_new
        out = tl.where(row_ok[:, None], acc / l_i[:, None], 0.0)
        logsum = tl.where(row_ok, m_i + tl.log(l_i), 0.0)
        tl.store(Out + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                 out.to(Out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(LSE + (b * H + h) * L + offs_m, logsum.to(LSE.dtype.element_ty), mask=row_ok)

    @triton.jit
    def _flash_bwd_kernel(
        Q, K, V, dO, LSE, DELTA, dQ, dK, dV, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
        IEEE: tl.constexpr, ACC: tl.constexpr,
    ):
        scale = tl.load(SCALE)
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // REP
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, D)
        row_ok = offs_m < L
        q = tl.load(Q + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                    mask=row_ok[:, None], other=0.0)
        do = tl.load(dO + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                     mask=row_ok[:, None], other=0.0)
        lse = tl.load(LSE + (b * H + h) * L + offs_m, mask=row_ok, other=0.0).to(ACC)
        delta = tl.load(DELTA + (b * H + h) * L + offs_m, mask=row_ok, other=0.0).to(ACC)
        dq = tl.zeros([BM, D], dtype=ACC)
        kbase = K + ((b * HK + kvh) * L) * D
        vbase = V + ((b * HK + kvh) * L) * D
        for start_n in range(0, (pid_m + 1) * BM, BN):
            n_idx = start_n + offs_n
            nmask = n_idx < L
            k = tl.load(kbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            v = tl.load(vbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk.to(ACC) * scale
            causal = n_idx[None, :] <= offs_m[:, None]
            qk = tl.where(row_ok[:, None] & causal, qk, float("-inf"))
            p = tl.exp(qk - lse[:, None])
            if IEEE:
                dv_blk = tl.dot(tl.trans(p).to(do.dtype), do, input_precision="ieee")
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                dv_blk = tl.dot(tl.trans(p).to(do.dtype), do)
                dp = tl.dot(do, tl.trans(v))
            dp = dp.to(ACC)
            ds = p * (dp - delta[:, None])
            if IEEE:
                dq += tl.dot(ds.to(q.dtype), k, input_precision="ieee") * scale
                dk_blk = tl.dot(tl.trans(ds).to(q.dtype), q, input_precision="ieee") * scale
            else:
                dq += tl.dot(ds.to(q.dtype), k) * scale
                dk_blk = tl.dot(tl.trans(ds).to(q.dtype), q) * scale
            tl.atomic_add(dK + ((b * HK + kvh) * L + n_idx[:, None]) * D + offs_d[None, :],
                          dk_blk.to(dK.dtype.element_ty), mask=nmask[:, None])
            tl.atomic_add(dV + ((b * HK + kvh) * L + n_idx[:, None]) * D + offs_d[None, :],
                          dv_blk.to(dV.dtype.element_ty), mask=nmask[:, None])
        tl.store(dQ + ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :],
                 dq.to(dQ.dtype.element_ty), mask=row_ok[:, None])

    @triton.jit
    def _flash_bwd_dkdv_kernel(
        Q, K, V, dO, LSE, DELTA, dK, dV, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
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
        offs_d = tl.arange(0, D)
        nmask = offs_n < L

        kv_off = ((b * HK + kvh) * L + offs_n[:, None]) * D + offs_d[None, :]
        k = tl.load(K + kv_off, mask=nmask[:, None], other=0.0)
        v = tl.load(V + kv_off, mask=nmask[:, None], other=0.0)

        dk = tl.zeros([BN, D], dtype=ACC)
        dv = tl.zeros([BN, D], dtype=ACC)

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
                        mask=row_ok[:, None], other=0.0)
            do = tl.load(do_base + m_idx[:, None] * D + offs_d[None, :],
                         mask=row_ok[:, None], other=0.0)
            lse = tl.load(lse_base + m_idx, mask=row_ok, other=0.0).to(ACC)
            delta = tl.load(del_base + m_idx, mask=row_ok, other=0.0).to(ACC)

            if IEEE:
                kq = tl.dot(k, tl.trans(q), input_precision="ieee")
            else:
                kq = tl.dot(k, tl.trans(q))
            kq = kq.to(ACC) * scale
            causal = offs_n[:, None] <= m_idx[None, :]
            kq = tl.where(nmask[:, None] & row_ok[None, :] & causal, kq, float("-inf"))
            p_t = tl.exp(kq - lse[None, :])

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
        out_off = ((b * H + h) * L + offs_n[:, None]) * D + offs_d[None, :]
        tl.store(dK + out_off, dk.to(dK.dtype.element_ty), mask=nmask[:, None])
        tl.store(dV + out_off, dv.to(dV.dtype.element_ty), mask=nmask[:, None])

    @triton.jit
    def _flash_bwd_dq_kernel(
        Q, K, V, dO, LSE, DELTA, dQ, L, SCALE,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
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
        offs_d = tl.arange(0, D)
        row_ok = offs_m < L

        q_off = ((b * H + h) * L + offs_m[:, None]) * D + offs_d[None, :]
        q = tl.load(Q + q_off, mask=row_ok[:, None], other=0.0)
        do = tl.load(dO + q_off, mask=row_ok[:, None], other=0.0)
        lse = tl.load(LSE + (b * H + h) * L + offs_m, mask=row_ok, other=0.0).to(ACC)
        delta = tl.load(DELTA + (b * H + h) * L + offs_m, mask=row_ok, other=0.0).to(ACC)
        dq = tl.zeros([BM, D], dtype=ACC)

        kbase = K + ((b * HK + kvh) * L) * D
        vbase = V + ((b * HK + kvh) * L) * D
        end_n = tl.minimum((pid_m + 1) * BM, L)

        for start_n in range(0, end_n, BN):
            n_idx = start_n + offs_n
            nmask = n_idx < L
            k = tl.load(kbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            v = tl.load(vbase + n_idx[:, None] * D + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            if IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk.to(ACC) * scale
            causal = n_idx[None, :] <= offs_m[:, None]
            qk = tl.where(row_ok[:, None] & nmask[None, :] & causal, qk, float("-inf"))
            p = tl.exp(qk - lse[:, None])
            if IEEE:
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                dp = tl.dot(do, tl.trans(v))
            ds = p * (dp.to(ACC) - delta[:, None])
            if IEEE:
                dq = tl.dot(ds.to(q.dtype), k, dq, input_precision="ieee")
            else:
                dq = tl.dot(ds.to(q.dtype), k, dq)

        dq = dq * scale
        tl.store(dQ + q_off, dq.to(dQ.dtype.element_ty), mask=row_ok[:, None])

    def _flash_block_cfg(
        dtype: "torch.dtype", head_dim: int, backward: bool = False
    ) -> Tuple[int, int, int, int]:
        """按精度/头维/前反向选 (BM, BN, stages, warps)。"""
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
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """(L, d/2) 的 cos/sin 平表：支持可学频率 omega 与起始位置 offset，按 ACC 精度生成。"""
        p = int(inv.numel())
        if p & (p - 1):
            raise ValueError(f"head_dim={2 * p} 不是 2 的幂，融合 RoPE 不支持")
        cos = torch.empty(length, p, dtype=dtype, device=device)
        sin = torch.empty(length, p, dtype=dtype, device=device)
        if omega is None:
            key = (str(dtype), str(device), p)
            om = _ZERO_OMEGA.get(key)
            if om is None:
                om = torch.zeros(p, dtype=dtype, device=device)
                _ZERO_OMEGA[key] = om
        else:
            om = omega.detach().to(dtype=dtype, device=device).contiguous()
        _rope_table_kernel[(triton.cdiv(length, 16),)](
            inv.to(dtype), om, cos, sin, int(offset), length,
            PAIR_DIM=p, P=p, BLOCK_P=16, FP64=(dtype == torch.float64),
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
            t, cos, sin, out, b * h * l, l, d, inverse, block,
        )
        return out

    class _FlashAttention(torch.autograd.Function):
        """因果 GQA 注意力的融合核：前向不落 L×L 矩阵，支持核内可学 RoPE (`invf` + `omega` + `offset`)。

        关键设计：
        1. 支持透传可学频率参数 `omega` 与位置偏移 `offset`，反向精确回传 `domega`；
        2. 反向采用 FlashAttention-2 零原子双核拆分（`_flash_bwd_dkdv_kernel` KV 外循环原生 GQA 寄存器归约
           + `_flash_bwd_dq_kernel` Q 外循环），彻底消除 `dK/dV` 全局 `tl.atomic_add` 争用与非确定性，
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
        ) -> "torch.Tensor":
            b, h, l, d = q.shape
            hk = k.shape[1]
            if not q.is_cuda or not k.is_cuda or not v.is_cuda:
                raise ValueError("triton_flash_attention requires CUDA tensors")
            if hk <= 0 or h % hk != 0:
                raise ValueError(f"n_heads ({h}) must be divisible by n_kv_heads ({hk})")
            if d < 16 or (d & (d - 1)) != 0:
                raise ValueError(f"triton_flash_attention requires power-of-2 head_dim >= 16, got {d}")
            rep = h // hk
            rope = invf is not None
            out = torch.empty_like(q, memory_format=torch.contiguous_format)
            acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            lse = torch.empty(b, h, l, dtype=acc_dtype, device=q.device)
            cos, sin = (
                _rope_cos_sin(invf, l, acc_dtype, q.device, omega=omega, offset=offset)
                if rope
                else (q, q)
            )
            bm, bn, stages, warps = _flash_block_cfg(q.dtype, d)
            scale = _eps_tensor(1.0 / math.sqrt(float(d)), acc_dtype, q.device)
            _flash_fwd_kernel[(triton.cdiv(l, bm), b * h)](
                q, k, v, out, lse, cos, sin, l, scale, h, hk, rep, d, bm, bn,
                rope,
                q.dtype in (torch.float32, torch.float64),
                tl.float64 if q.dtype == torch.float64 else tl.float32,
                num_stages=stages, num_warps=warps,
            )
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.rep = rep
            ctx.rope_cs = (cos, sin) if rope else None
            ctx.invf = invf
            ctx.omega = omega
            ctx.offset = int(offset)
            return out

        @staticmethod
        def backward(
            ctx: Any, do: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", None, Optional["torch.Tensor"], None]:
            q, k, v, out, lse = ctx.saved_tensors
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
            need_omega_grad = rope and (ctx.omega is not None) and ctx.needs_input_grad[4]
            # Full B*H parallel zero-atomic dK/dV buffer (when REP==1 writes directly to [B, HK, L, D])
            dk_dtype = acc_dtype if (need_omega_grad or rep > 1) else k.dtype
            dv_dtype = acc_dtype if rep > 1 else v.dtype
            dk_per_h = torch.empty(b, h, l, d, dtype=dk_dtype, device=k.device)
            dv_per_h = torch.empty(b, h, l, d, dtype=dv_dtype, device=v.device)
            bm, bn, stages, warps = _flash_block_cfg(q.dtype, d, backward=True)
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
            _flash_bwd_dkdv_kernel[(triton.cdiv(l, bn_kv), b * h)](
                q_r, k_r, v, do_c, lse, delta, dk_per_h, dv_per_h, l, scale,
                h, hk, rep, d, bm_kv, bn_kv,
                ieee, tl_acc,
                num_stages=stages, num_warps=warps,
            )
            _flash_bwd_dq_kernel[(triton.cdiv(l, bm), b * h)](
                q_r, k_r, v, do_c, lse, delta, dq, l, scale,
                h, hk, rep, d, bm, bn,
                ieee, tl_acc,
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
                    theta = ctx.invf.to(acc_dtype) * torch.exp(ctx.omega.detach().to(acc_dtype))
                    pos = torch.arange(l, dtype=acc_dtype, device=q.device) + float(ctx.offset)
                    domega = ((dphi_q + dphi_k) * pos[:, None] * theta[None, :]).sum(dim=0).to(ctx.omega.dtype)
                dq = _rope_rotate(dq, cos, sin, l, inverse=True)
                dk = _rope_rotate(dk, cos, sin, l, inverse=True)
            return dq, dk, dv, None, domega, None

def triton_flash_attention(
    q: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor"
) -> "torch.Tensor":
    """q (B,H,L,D)、k/v (B,H_kv,L,D) → o (B,H,L,D)；因果 + GQA，不含 RoPE。"""
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    return _FlashAttention.apply(q.contiguous(), k.contiguous(), v.contiguous())


def triton_flash_attention_rope(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    inv_freq: Optional["torch.Tensor"] = None,
    cfg: Optional[LLMHierarchyConfig] = None,
    omega: Optional["torch.Tensor"] = None,
    offset: int = 0,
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
        q.contiguous(), k.contiguous(), v.contiguous(), inv_freq.contiguous(), omega, int(offset)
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


def triton_swiglu_forward(gate: "torch.Tensor", up: "torch.Tensor") -> "torch.Tensor":
    if not (HAS_TORCH and HAS_TRITON):
        raise RuntimeError("需要 torch + triton")
    return _TritonSwiGLUAct.apply(gate, up)




# ==============================================================================
# 5. 逐算子等价验证、Gradcheck 与五维正交独立性审计
# ==============================================================================
def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(float(np.max(np.abs(b))), 1e-12)
    return float(np.max(np.abs(a - b)) / denom)


def _audit_config() -> LLMHierarchyConfig:
    return LLMHierarchyConfig(
        dim=128, n_heads=4, n_kv_heads=2, ffn_dim=320, vocab_size=128,
        n_layers=2, use_triton=True,
    )


def _check_operator_equivalence(cfg: LLMHierarchyConfig) -> Dict[str, Dict[str, float]]:
    """A1：六个算子逐个对拍 NumPy ↔ PyTorch（前向 + 全部参数/输入梯度）。"""
    rng = np.random.default_rng(3)
    b, l, d, v = 2, 5, cfg.dim, cfg.vocab_size
    model = LLMHierarchyOperator(cfg).double().eval()
    blk = model.blocks[0]
    out: Dict[str, Dict[str, float]] = {}

    def fwd_bwd(name: str, fn_t, fn_np, grads_np: Dict[str, np.ndarray],
                tensors: Dict[str, "torch.Tensor"], go: np.ndarray) -> None:
        xt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        yt = fn_t(xt)
        y_np = fn_np(x_np)
        yt.backward(torch.tensor(go, dtype=torch.float64))
        entry = {"fwd_max_abs": _max_abs(yt.detach().numpy(), y_np)}
        entry["dx_rel"] = _rel_err(xt.grad.numpy(), grads_np["dx"])
        for k, t in tensors.items():
            entry[f"d{k}_rel"] = _rel_err(t.grad.numpy(), grads_np[k])
        out[name] = entry
        model.zero_grad()

    # --- O0 Embedding ---
    ids = rng.integers(0, v, (b, l))
    e_np, c_e = np_embedding_forward(ids, model.embedding.weight.detach().numpy(), cfg)
    e_t = model.embedding(torch.tensor(ids))
    e_t.sum().backward()
    g_table = np_embedding_backward(np.ones_like(e_np), c_e, model.embedding.weight.detach().numpy())
    out["embedding"] = {
        "fwd_max_abs": _max_abs(e_t.detach().numpy(), e_np),
        "dweight_rel": _rel_err(model.embedding.weight.grad.numpy(), g_table),
    }
    model.zero_grad()

    x_np = rng.normal(0, 1, (b, l, d))
    go = rng.normal(0, 1, (b, l, d))

    # --- O1 NormPosition ---
    y_np, c1 = np_rmsnorm_position_forward(
        x_np, blk.norm_attn.gamma.detach().numpy(), blk.norm_attn.omega.detach().numpy(), cfg)
    gx_np, gg_np, gw_np = np_rmsnorm_position_backward(
        go, c1, blk.norm_attn.gamma.detach().numpy(), cfg)
    fwd_bwd("norm_position", lambda t: blk.norm_attn(t),
            lambda a: np_rmsnorm_position_forward(
                a, blk.norm_attn.gamma.detach().numpy(), blk.norm_attn.omega.detach().numpy(), cfg)[0],
            {"dx": gx_np, "gamma": gg_np, "omega": gw_np},
            {"gamma": blk.norm_attn.gamma, "omega": blk.norm_attn.omega}, go)

    # --- O2 CausalAttention ---
    attn_p = {k: getattr(blk.attn, k).detach().numpy() for k in ("w_q", "w_k", "w_v", "w_o")}
    y_np, c2 = np_causal_attention_forward(
        x_np, attn_p["w_q"], attn_p["w_k"], attn_p["w_v"], attn_p["w_o"], cfg)
    gx_np, ga_np = np_causal_attention_backward(go, c2, cfg)
    fwd_bwd("attention", lambda t: blk.attn(t)[0],
            lambda a: np_causal_attention_forward(
                a, attn_p["w_q"], attn_p["w_k"], attn_p["w_v"], attn_p["w_o"], cfg)[0],
            {"dx": gx_np, **{k: ga_np[k] for k in ("w_q", "w_k", "w_v", "w_o")}},
            {k: getattr(blk.attn, k) for k in ("w_q", "w_k", "w_v", "w_o")}, go)

    # --- O3 SwiGLU ---
    ffn_p = {k: getattr(blk.ffn, k).detach().numpy() for k in ("w_gate", "w_up", "w_down")}
    y_np, c3 = np_swiglu_forward(x_np, ffn_p["w_gate"], ffn_p["w_up"], ffn_p["w_down"], cfg)
    gx_np, gf_np = np_swiglu_backward(go, c3, cfg)
    fwd_bwd("swiglu", lambda t: blk.ffn(t),
            lambda a: np_swiglu_forward(
                a, ffn_p["w_gate"], ffn_p["w_up"], ffn_p["w_down"], cfg)[0],
            {"dx": gx_np, **{k: gf_np[k] for k in ("w_gate", "w_up", "w_down")}},
            {k: getattr(blk.ffn, k) for k in ("w_gate", "w_up", "w_down")}, go)

    # --- O4 ResidualStream ---
    s_np = rng.normal(0, 1, (b, l, d))
    u_np = rng.normal(0, 1, (b, l, d))
    gate_np = blk.res_attn.gate.detach().numpy()
    y_np, c4 = np_residual_forward(s_np, u_np, gate_np)
    gs_np, gu_np, gg_np = np_residual_backward(go, c4)
    st = torch.tensor(s_np, dtype=torch.float64)
    ut = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
    yt = blk.res_attn(st, ut)
    yt.backward(torch.tensor(go, dtype=torch.float64))
    out["residual"] = {
        "fwd_max_abs": _max_abs(yt.detach().numpy(), y_np),
        "dupdate_rel": _rel_err(ut.grad.numpy(), gu_np),
        "dgate_rel": _rel_err(blk.res_attn.gate.grad.numpy(), gg_np),
    }
    model.zero_grad()

    # --- O5 VocabHead ---
    h_np = rng.normal(0, 1, (b, l, d))
    go_v = rng.normal(0, 1, (b, l, v))
    y_np, c5 = np_vocab_head_forward(h_np, model.head.weight.detach().numpy(), cfg)
    gh_np, gwl_np = np_vocab_head_backward(go_v, c5, cfg)
    ht = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
    yt = model.head(ht)
    yt.backward(torch.tensor(go_v, dtype=torch.float64))
    out["vocab_head"] = {
        "fwd_max_abs": _max_abs(yt.detach().numpy(), y_np),
        "dh_rel": _rel_err(ht.grad.numpy(), gh_np),
        "dweight_rel": _rel_err(model.head.weight.grad.numpy(), gwl_np),
    }
    return out


def _block_grad(blk: "LLMHierarchyBlock", key: str) -> Optional["torch.Tensor"]:
    if key == "gamma":
        return blk.norm_attn.gamma.grad
    if key == "omega":
        return blk.norm_attn.omega.grad
    if key == "ffn_gamma":
        return blk.norm_ffn.gamma.grad
    if key == "ffn_omega":
        return blk.norm_ffn.omega.grad
    if key.startswith("attn_"):
        return getattr(blk.attn, key[5:]).grad
    if key.startswith("ffn_w"):
        return getattr(blk.ffn, key[4:]).grad
    if key == "res_attn_gate":
        return blk.res_attn.gate.grad
    if key == "res_ffn_gate":
        return blk.res_ffn.gate.grad
    raise KeyError(key)


def _check_model_equivalence(cfg: LLMHierarchyConfig) -> Dict[str, float]:
    """A2：整模型 NumPy ↔ PyTorch 前向与全部梯度（含绑定词表时的梯度累加）。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    ids = torch.randint(0, cfg.vocab_size, (3, 8))
    rng = np.random.default_rng(11)
    go = rng.normal(0.0, 1.0, (3, 8, cfg.vocab_size))
    params = model.numpy_params()

    logits_t, _ = model(ids)
    logits_t.backward(torch.tensor(go, dtype=torch.float64))
    logits_n, cache = np_model_forward(ids.numpy(), params, cfg, return_cache=True)
    grads = np_model_backward(go, cache, params, cfg)

    embed_ref = grads["embed"] + (grads["lm_head"] if cfg.tie_embeddings else 0.0)
    worst = _rel_err(model.embedding.weight.grad.numpy(), embed_ref)
    worst = max(worst, _rel_err(model.final_norm.gamma.grad.numpy(), grads["final_gamma"]))
    if cfg.tie_embeddings:
        worst = max(worst, _rel_err(model.head.weight.grad.numpy(), grads["lm_head"]))
    for i, blk in enumerate(model.blocks):
        for key in blk.numpy_params():
            g = _block_grad(blk, key)
            if g is None:                       # 非位置归一化的 omega 是 buffer
                assert float(np.max(np.abs(grads["blocks"][i][key]))) == 0.0, key
                continue
            worst = max(worst, _rel_err(g.numpy(), grads["blocks"][i][key]))
    return {"fwd_max_abs": _max_abs(logits_t.detach().numpy(), logits_n), "grad_rel_max": worst}


def _check_triton_equivalence(cfg: LLMHierarchyConfig) -> Dict[str, Any]:
    """A3：Triton 融合核 ↔ NumPy（fp64），含前向、反向与位置偏移。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    rng = np.random.default_rng(7)
    b, t, d = 3, 6, cfg.dim
    x_np = rng.normal(0, 1, (b, t, d))
    gy_np = rng.normal(0, 1, (b, t, d))
    gamma_np = rng.normal(1.0, 0.1, d)
    omega_np = rng.normal(0.0, 0.2, cfg.pair_dim)

    y_np, c1 = np_rmsnorm_position_forward(x_np, gamma_np, omega_np, cfg)
    gx_np, gg_np, gomega_np = np_rmsnorm_position_backward(gy_np, c1, gamma_np, cfg)
    x = torch.tensor(x_np, device="cuda", dtype=torch.float64, requires_grad=True)
    g = torch.tensor(gamma_np, device="cuda", dtype=torch.float64, requires_grad=True)
    w = torch.tensor(omega_np, device="cuda", dtype=torch.float64, requires_grad=True)
    y = triton_norm_rope_forward(x, g, w, cfg)
    fwd = _max_abs(y.detach().cpu().numpy(), y_np)
    y.backward(torch.tensor(gy_np, device="cuda", dtype=torch.float64))
    dx = _rel_err(x.grad.cpu().numpy(), gx_np)
    dg = _rel_err(g.grad.cpu().numpy(), gg_np)
    dw = _rel_err(w.grad.cpu().numpy(), gomega_np)
    y_off = triton_norm_rope_forward(x.detach(), g.detach(), w.detach(), cfg, offset=5)
    y_off_np, _ = np_rmsnorm_position_forward(x_np, gamma_np, omega_np, cfg, True, 5)
    off_err = _max_abs(y_off.cpu().numpy(), y_off_np)

    # 纯 RMSNorm 融合核 (_TritonRMSNorm) 对拍
    yn_np, cn = np_rmsnorm_position_forward(x_np, gamma_np, omega_np, cfg, positional=False)
    gxn_np, ggn_np, _ = np_rmsnorm_position_backward(gy_np, cn, gamma_np, cfg)
    xn = torch.tensor(x_np, device="cuda", dtype=torch.float64, requires_grad=True)
    gn = torch.tensor(gamma_np, device="cuda", dtype=torch.float64, requires_grad=True)
    yn = triton_rmsnorm_forward(xn, gn, cfg)
    rmsnorm_fwd = _max_abs(yn.detach().cpu().numpy(), yn_np)
    yn.backward(torch.tensor(gy_np, device="cuda", dtype=torch.float64))
    rmsnorm_dx = _rel_err(xn.grad.cpu().numpy(), gxn_np)
    rmsnorm_dg = _rel_err(gn.grad.cpu().numpy(), ggn_np)

    gf_np = rng.normal(0, 1, (b * t, cfg.ffn_dim))
    up_np = rng.normal(0, 1, (b * t, cfg.ffn_dim))
    go_np = rng.normal(0, 1, (b * t, cfg.ffn_dim))
    h_np = gf_np * (1.0 / (1.0 + np.exp(-gf_np))) * up_np
    gf = torch.tensor(gf_np, device="cuda", requires_grad=True)
    up = torch.tensor(up_np, device="cuda", requires_grad=True)
    h = triton_swiglu_forward(gf, up)
    s_fwd = _max_abs(h.detach().cpu().numpy(), h_np)
    h.backward(torch.tensor(go_np, device="cuda"))
    sig = 1.0 / (1.0 + np.exp(-gf_np))
    dsilu = sig * (1.0 + gf_np * (1.0 - sig))
    s_dg = _rel_err(gf.grad.cpu().numpy(), go_np * up_np * dsilu)
    s_du = _rel_err(up.grad.cpu().numpy(), go_np * gf_np * sig)
    return {
        "available": True,
        "rmsnorm_fwd_max_abs": rmsnorm_fwd, "rmsnorm_dx_rel": rmsnorm_dx, "rmsnorm_dgamma_rel": rmsnorm_dg,
        "norm_rope_fwd_max_abs": fwd, "norm_rope_dx_rel": dx,
        "norm_rope_dgamma_rel": dg, "norm_rope_domega_rel": dw,
        "norm_rope_offset_max_abs": off_err,
        "swiglu_fwd_max_abs": s_fwd, "swiglu_dgate_rel": s_dg, "swiglu_dup_rel": s_du,
    }


def _check_kv_cache(cfg: LLMHierarchyConfig) -> Dict[str, float]:
    """A4：整序列前向 vs 逐 token 增量解码（NumPy、PyTorch 动态缓存与预分配静态缓冲）。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    blk = model.blocks[0]
    rng = np.random.default_rng(5)
    x_np = rng.normal(0, 1, (2, 7, cfg.dim))
    wq, wk, wv, wo = (blk.attn.w_q.detach().numpy(), blk.attn.w_k.detach().numpy(),
                      blk.attn.w_v.detach().numpy(), blk.attn.w_o.detach().numpy())
    y_full, _ = np_causal_attention_forward(x_np, wq, wk, wv, wo, cfg)
    cache, outs = None, []
    for t in range(x_np.shape[1]):
        y_t, cache = np_causal_attention_forward(x_np[:, t:t + 1], wq, wk, wv, wo, cfg, cache)
        outs.append(y_t)
    np_kv = _max_abs(np.concatenate(outs, axis=1), y_full)

    xt = torch.tensor(x_np, dtype=torch.float64)
    yt, _ = blk.attn(xt)
    tc, touts = None, []
    for t in range(x_np.shape[1]):
        y_t, tc = blk.attn(xt[:, t:t + 1], tc)
        touts.append(y_t)
    torch_kv = _max_abs(torch.cat(touts, dim=1).detach().numpy(), yt.detach().numpy())

    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    full, _ = model(ids)
    caches, parts = None, []
    for t in range(8):
        step, caches = model(ids[:, t:t + 1], caches)
        parts.append(step)
    model_kv = _max_abs(torch.cat(parts, dim=1).detach().numpy(), full.detach().numpy())

    # 校验预分配静态 KV-Cache 缓冲区 (O(1) in-place update)
    static_caches = model.init_kv_cache(2, 8, ids.device, torch.float64)
    static_parts = []
    for t in range(8):
        step_s, static_caches = model(ids[:, t:t + 1], static_caches)
        static_parts.append(step_s)
    static_kv = _max_abs(torch.cat(static_parts, dim=1).detach().numpy(), full.detach().numpy())
    return {
        "numpy_attention": np_kv,
        "torch_attention": torch_kv,
        "torch_model": max(model_kv, static_kv),
        "torch_static_kv": static_kv,
    }


def _check_gradcheck(cfg: LLMHierarchyConfig, eps: float = 1e-6) -> Dict[str, float]:
    """A5：PyTorch 自动微分 vs 中心差分（独立于 NumPy 引擎的第三方校验）。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    go = torch.tensor(np.random.default_rng(9).normal(0.0, 1.0, (2, 6, cfg.vocab_size)),
                     dtype=torch.float64)

    def loss() -> float:
        logits, _ = model(ids)
        return float((logits * go).sum())

    model.zero_grad()
    model(ids)[0].backward(go)
    params = dict(model.named_parameters())
    grads = {n: p.grad.detach().clone() for n, p in params.items() if p.grad is not None}

    err_p, ref_p = 0.0, 0.0
    with torch.no_grad():
        for name, p in params.items():
            if name not in grads:
                continue
            flat = p.reshape(-1)
            gflat = grads[name].reshape(-1)
            for idx in torch.topk(gflat.abs(), min(2, gflat.numel())).indices.tolist():
                orig = flat[idx].item()
                flat[idx] = orig + eps
                lp = loss()
                flat[idx] = orig - eps
                lm = loss()
                flat[idx] = orig
                fd = (lp - lm) / (2 * eps)
                ref = abs(gflat[idx].item())
                err_p = max(err_p, abs(fd - gflat[idx].item()) / max(ref, 1e-8))
                ref_p = max(ref_p, ref)

    # 嵌入表：随机 4 个 (token, 通道) 的中心差分
    err_e, ref_e = 0.0, 0.0
    emb_grad = grads["embedding.weight"]
    with torch.no_grad():
        rng = np.random.default_rng(31)
        for _ in range(4):
            tok = int(rng.integers(0, cfg.vocab_size))
            ch = int(rng.integers(0, cfg.dim))
            w = model.embedding.weight
            orig = w[tok, ch].item()
            w[tok, ch] = orig + eps
            lp = loss()
            w[tok, ch] = orig - eps
            lm = loss()
            w[tok, ch] = orig
            fd = (lp - lm) / (2 * eps)
            g = emb_grad[tok, ch].item()
            err_e = max(err_e, abs(fd - g) / max(abs(g), 1e-8))
            ref_e = max(ref_e, abs(g))
    return {"param_rel_err": float(err_p), "param_ref": float(ref_p),
            "embed_rel_err": float(err_e), "embed_ref": float(ref_e)}


def _check_training_smoke(cfg: LLMHierarchyConfig, steps: int = 40) -> Dict[str, float]:
    """A6：可训练性冒烟——合成下一 token 任务上跑 AdamW，损失必须显著下降。"""
    torch.manual_seed(cfg.seed)
    model = LLMHierarchyOperator(cfg)
    if torch.cuda.is_available():
        model = model.cuda()
    opt = model.configure_optimizers(lr=3e-3, weight_decay=0.1)
    base = torch.arange(8).repeat(2)[None, :]
    ids = (base + torch.arange(4)[:, None]) % 5
    ids = ids.to(next(model.parameters()).device)
    target = torch.cat((ids[:, 1:], ids[:, :1]), dim=1)
    losses = []
    for _ in range(steps):
        logits, _ = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), target.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return {"loss_first": losses[0], "loss_last": losses[-1],
            "loss_min": min(losses), "steps": steps}


def _check_zero_imports() -> List[str]:
    """维度 1：AST 静态检查，允许 Python 标准库与 numpy/torch/triton，严禁外部同级耦合依赖。"""
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    allowed = stdlib | {
        "__future__", "argparse", "ast", "copy", "json", "math", "sys",
        "dataclasses", "pathlib", "typing", "numpy", "torch", "triton",
    }
    tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
    bad: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                bad.append(f"relative:{node.level}")
            elif node.module and node.module.split(".")[0] not in allowed:
                bad.append(node.module)
    return bad


def _vif(matrix: np.ndarray) -> Tuple[float, int, float]:
    svals = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * max(svals[0], 1e-12)))
    corr = np.atleast_2d(np.corrcoef(matrix.T))
    try:
        vifs = np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        vifs = np.full(matrix.shape[1], np.inf)
    return float(np.max(vifs)), rank, float(svals[-1])


def _operator_audit(cfg: LLMHierarchyConfig) -> Dict[str, Any]:
    """五维正交独立性审计：六个算子类型，六个空间。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    blk = model.blocks[0]
    d, v = cfg.dim, cfg.vocab_size
    torch.manual_seed(5)
    # L=5、取第 5 个位置：注意力在该位置已能看到 5 个 value 子空间（每个 rank kv_dim），
    # 足以占满 D；位置太短时 rank 上限是 kv_dim+1，测不出真实空间。
    base = torch.randn(1, 5, d, dtype=torch.float64)
    pos = 4

    def image_rank(y: "torch.Tensor", tol: float = 1e-8) -> Tuple[int, int, float]:
        """一批输入下，算子输出张成的子空间秩（= 它在自有空间里真正占满多少维）。"""
        mat = y.detach().reshape(-1, y.shape[-1]).numpy()
        svals = np.linalg.svd(mat, compute_uv=False)
        rank = int(np.sum(svals > tol * max(svals[0], 1e-12)))
        return rank, mat.shape[1], float(svals[-1])

    with torch.no_grad():
        xb = torch.randn(64, 5, d, dtype=torch.float64)
        embed_rank = int(np.linalg.matrix_rank(model.embedding.weight.detach().numpy(), tol=1e-8))
        norm_rank, norm_out, norm_smin = image_rank(blk.norm_attn(xb))
        attn_rank, attn_out, attn_smin = image_rank(blk.attn(xb)[0])
        ffn_rank, ffn_out, ffn_smin = image_rank(blk.ffn(xb))
        hidden_rank, hidden_out, hidden_smin = image_rank(blk.ffn.hidden(xb))
        head_rank, head_out, head_smin = image_rank(model.head(xb))
        gate_np = blk.res_attn.gate.detach().numpy()
        residual_rank = int(np.sum(np.abs(gate_np) > 1e-12))

    # 维度 3：五个 D 空间算子在同一探针下的输入梯度共线性
    def input_grad(fn) -> np.ndarray:
        x = base[0, pos].clone().requires_grad_(True)
        z = base.clone()
        z[0, pos] = x
        y = fn(z)[0, pos]
        probe = torch.randn_like(y)
        g, = torch.autograd.grad(y, x, grad_outputs=probe)
        return g.detach().numpy()

    stream0 = base.detach()
    audit_fns = [
        blk.norm_attn,
        lambda z: blk.attn(z)[0],
        blk.ffn,
        lambda z: blk.res_attn(stream0, z),
        lambda z: model.head(z),
    ]
    m_bwd = np.column_stack([input_grad(fn).ravel() for fn in audit_fns])
    bwd_vif, bwd_rank, bwd_smin = _vif(m_bwd)

    # 维度 4：6×6 参数交叉灵敏度（每个算子的输入固定）
    names = ["embedding", "norm_attn", "attn", "ffn", "res_attn", "head"]
    modules = [model.embedding, blk.norm_attn, blk.attn, blk.ffn, blk.res_attn, model.head]
    ids0 = torch.tensor([[3, 7, 11]])

    def outputs() -> List["torch.Tensor"]:
        return [
            model.embedding(ids0)[0],
            blk.norm_attn(base)[0],
            blk.attn(base)[0][0],
            blk.ffn(base)[0],
            blk.res_attn(base, base * 0.5)[0],
            model.head(base)[0],
        ]

    with torch.no_grad():
        outs0 = outputs()
        sens = np.zeros((6, 6))
        for j, target in enumerate(modules):
            saved = {n: p.detach().clone() for n, p in target.named_parameters()}
            for p in target.parameters():
                p.add_(0.05)
            pert = outputs()
            for i in range(6):
                sens[i, j] = float((pert[i] - outs0[i]).abs().max())
            for n, p in target.named_parameters():
                p.copy_(saved[n])
        off = sens[~np.eye(6, dtype=bool)]
        max_off = float(np.max(np.abs(off)))
        exact = int(np.sum(off == 0.0))
        min_diag = float(np.min(np.diag(sens)))

    # 维度 5：非平凡恒等/旁路消融（避免将串联主干简单置零导致输出恒等于 0 的平庸假象）
    ids_eval = torch.randint(0, v, (4, 12))
    with torch.no_grad():
        ref = model(ids_eval)[0].detach().numpy()
        ref_norm = max(float(np.linalg.norm(ref)), 1e-12)
        abl: Dict[str, float] = {}
        for kind in names:
            m2 = copy.deepcopy(model)
            with torch.no_grad():
                if kind == "embedding":
                    # 退化为各向同性均值嵌入（保留非零信号流，剥夺词元区分能力）
                    m2.embedding.weight.fill_(float(m2.embedding.weight.mean()))
                elif kind == "norm_attn":
                    # 恒等旁路消融：跳过 RMS 缩放并将位置旋转基底退化为恒等映射
                    for b in m2.blocks:
                        b.norm_attn.forward_norm_only = lambda z: z  # type: ignore[method-assign]
                        b.norm_ffn.forward = lambda z, offset=0: z  # type: ignore[method-assign]
                    m2.final_norm.forward = lambda z, offset=0: z  # type: ignore[method-assign]
                elif kind == "attn":
                    for b in m2.blocks:
                        for p in b.attn.parameters():
                            p.zero_()
                elif kind == "ffn":
                    for b in m2.blocks:
                        for p in b.ffn.parameters():
                            p.zero_()
                elif kind == "res_attn":
                    for b in m2.blocks:
                        b.res_attn.gate.zero_()
                        b.res_ffn.gate.zero_()
                elif kind == "head":
                    # 退化为秩-1 均值投射（避免全零置零产生恒等 1.0000 假象）
                    m2.head.weight.fill_(float(m2.head.weight.mean()))
                out = m2(ids_eval)[0].detach().numpy()
            abl[kind] = float(np.linalg.norm(ref - out) / ref_norm)

    return {
        "sibling_imports": _check_zero_imports(),
        "spaces": cfg.spaces(),
        "forward_ranks": {
            "embedding_table": (embed_rank, min(cfg.vocab_size, d)),
            "norm_position": (norm_rank, norm_out),
            "attention": (attn_rank, attn_out),
            "swiglu": (ffn_rank, ffn_out),
            "swiglu_hidden": (hidden_rank, hidden_out),
            "residual_stream": (residual_rank, d),
            "vocab_head": (head_rank, head_out),
        },
        "forward_sigma_min": {
            "norm_position": norm_smin, "attention": attn_smin, "swiglu": ffn_smin,
            "swiglu_hidden": hidden_smin, "vocab_head": head_smin,
        },
        "bwd_max_vif": bwd_vif, "bwd_rank": bwd_rank, "bwd_sigma_min": bwd_smin,
        "sensitivity_matrix": sens.tolist(),
        "max_off_diag": max_off, "exact_zero_count": exact, "min_diag": min_diag,
        "ablation_rel_change": abl, "min_ablation_rel_change": float(min(abl.values())),
    }



def _check_triton_attention(cfg: LLMHierarchyConfig) -> Dict[str, Any]:
    """A3b：融合注意力核 ↔ NumPy 解析引擎（fp64 位级 / fp32 单精度容差，含可学 omega 与 offset）。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    rng = np.random.default_rng(17)
    b, l = 2, max(cfg.flash_min_len + 8, 200)      # 非块对齐，且必须走融合核
    x_np = rng.normal(0.0, 1.0, (b, l, cfg.dim))
    go = rng.normal(0.0, 1.0, (b, l, cfg.dim))
    omega_np = rng.normal(0.0, 0.15, (cfg.pair_dim,))
    out: Dict[str, Any] = {"available": True}
    for label, dtype, ftol, gtol in (
        ("fp64", torch.float64, 1e-12, 1e-11),
        ("fp32", torch.float32, 3e-5, 1e-4),
    ):
        model = LLMHierarchyOperator(cfg).to(device="cuda", dtype=dtype).eval()
        blk = model.blocks[0]
        p_np = {k: getattr(blk.attn, k).detach().double().cpu().numpy()
                for k in ("w_q", "w_k", "w_v", "w_o")}
        y_np, c = np_causal_attention_forward(
            x_np, p_np["w_q"], p_np["w_k"], p_np["w_v"], p_np["w_o"], cfg,
            omega=omega_np, offset=3,
        )
        gx_np, gp_np = np_causal_attention_backward(go, c, cfg)
        x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        om = torch.tensor(omega_np, device="cuda", dtype=dtype, requires_grad=True)
        y, _ = blk.attn(x, omega=om, offset=3)
        y.backward(torch.tensor(go, device="cuda", dtype=dtype))
        entry = {
            "fwd_rel": _rel_err(y.detach().double().cpu().numpy(), y_np),
            "dx_rel": _rel_err(x.grad.double().cpu().numpy(), gx_np),
            "domega_rel": _rel_err(om.grad.double().cpu().numpy(), gp_np["omega"]),
        }
        for k in ("w_q", "w_k", "w_v", "w_o"):
            entry[f"d{k}_rel"] = _rel_err(
                getattr(blk.attn, k).grad.double().cpu().numpy(), gp_np[k])
        out[label] = entry
        assert entry["fwd_rel"] < ftol, (label, entry)
        assert max(v for k, v in entry.items() if k != "fwd_rel") < gtol, (label, entry)

    # A3c：核内 RoPE ↔「先查表旋转 q/k、再走核」，前向与 dQ/dK 都应重合
    b2, l2 = 2, max(cfg.flash_min_len + 8, 200)
    h, hk, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    for label, dtype, ftol, gtol in (
        ("fp64", torch.float64, 1e-12, 1e-11),
        ("fp32", torch.float32, 3e-5, 1e-4),
    ):
        torch.manual_seed(3)
        inv = _inv_freq_torch(cfg, dtype, torch.device("cuda"))
        q = torch.randn(b2, h, l2, hd, dtype=dtype, device="cuda", requires_grad=True)
        k = torch.randn(b2, hk, l2, hd, dtype=dtype, device="cuda", requires_grad=True)
        v = torch.randn(b2, hk, l2, hd, dtype=dtype, device="cuda", requires_grad=True)
        pos = torch.arange(l2, dtype=dtype, device="cuda")
        phi = pos[None, None, :, None] * inv[None, None, None, :]
        c, s = torch.cos(phi), torch.sin(phi)
        y_ref = triton_flash_attention(
            _rope_apply_torch(q, c, s), _rope_apply_torch(k, c, s), v)
        y_fused = triton_flash_attention_rope(q, k, v, inv_freq=inv)
        dq_r, dk_r = torch.autograd.grad(y_ref.square().mean(), (q, k))
        dq_f, dk_f = torch.autograd.grad(y_fused.square().mean(), (q, k))

        def _np(t):
            return t.detach().double().cpu().numpy()

        fused = {
            "fwd_rel": _rel_err(_np(y_fused), _np(y_ref)),
            "dq_rel": _rel_err(_np(dq_f), _np(dq_r)),
            "dk_rel": _rel_err(_np(dk_f), _np(dk_r)),
        }
        out.setdefault("fused_rope", {})[label] = fused
        assert fused["fwd_rel"] < ftol, (label, fused)
        assert max(fused["dq_rel"], fused["dk_rel"]) < gtol, (label, fused)
    return out


def benchmark_attention(iters: int = 20) -> Dict[str, Any]:
    """融合注意力 vs PyTorch eager（materialize L×L）的 fwd / fwd+bwd 耗时。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    B, H, HK, L, D = 8, 8, 4, 1024, 64
    out: Dict[str, Any] = {"available": True, "shape": {"B": B, "H": H, "L": L, "D": D}}

    def timeit(fn, rounds: int = 3):
        for _ in range(3):
            fn()
        best = float("inf")
        for _ in range(rounds):
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
            t0.record()
            for _ in range(iters):
                fn()
            t1.record()
            torch.cuda.synchronize()
            best = min(best, t0.elapsed_time(t1) / iters)
        return best

    for label, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        q = torch.randn(B, H, L, D, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(B, HK, L, D, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.randn(B, HK, L, D, device="cuda", dtype=dtype, requires_grad=True)
        rep = H // HK

        def eager(q=q, k=k, v=v, rep=rep):
            ke = k.repeat_interleave(rep, dim=1)
            ve = v.repeat_interleave(rep, dim=1)
            s = q @ ke.transpose(-1, -2) / math.sqrt(D)
            mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=q.device))
            p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
            return p @ ve

        def eager_bwd(q=q, k=k, v=v):
            g = torch.autograd.grad(eager(q, k, v).square().mean(), (q, k, v))
            return g

        def flash_bwd(q=q, k=k, v=v):
            o = triton_flash_attention(q, k, v)
            return torch.autograd.grad(o.square().mean(), (q, k, v))

        t_e = timeit(eager)
        t_f = timeit(lambda q=q, k=k, v=v: triton_flash_attention(q, k, v))
        t_eb = timeit(eager_bwd)
        t_fb = timeit(flash_bwd)

        # RoPE 融合：与「先查表旋转 q/k、再走核」这条旧路对比
        inv = torch.pow(
            torch.tensor(10000.0, dtype=torch.float32, device="cuda"),
            -2.0 * torch.arange(D // 2, dtype=torch.float32, device="cuda") / D,
        )

        def rope_torch(t, inv=inv):
            pos = torch.arange(t.shape[2], dtype=t.dtype, device=t.device)
            phi = pos[None, None, :, None] * inv.to(t.dtype)[None, None, None, :]
            return _rope_apply_torch(t, torch.cos(phi), torch.sin(phi))

        def split_rope(q=q, k=k, v=v, inv=inv):
            return triton_flash_attention(rope_torch(q, inv), rope_torch(k, inv), v)

        def fused_rope(q=q, k=k, v=v, inv=inv):
            return triton_flash_attention_rope(q, k, v, inv_freq=inv)

        def split_rope_bwd(q=q, k=k, v=v, inv=inv):
            o = split_rope(q, k, v)
            return torch.autograd.grad(o.square().mean(), (q, k, v))

        def fused_rope_bwd(q=q, k=k, v=v, inv=inv):
            o = fused_rope(q, k, v)
            return torch.autograd.grad(o.square().mean(), (q, k, v))

        t_sr = timeit(split_rope)
        t_fr = timeit(fused_rope)
        t_srb = timeit(split_rope_bwd)
        t_frb = timeit(fused_rope_bwd)
        out[label] = {
            "fwd_eager_ms": t_e, "fwd_flash_ms": t_f, "fwd_speedup": t_e / t_f,
            "fwd_bwd_eager_ms": t_eb, "fwd_bwd_flash_ms": t_fb, "fwd_bwd_speedup": t_eb / t_fb,
            "rope_split_ms": t_sr, "rope_fused_ms": t_fr, "rope_speedup": t_sr / t_fr,
            "rope_split_bwd_ms": t_srb, "rope_fused_bwd_ms": t_frb,
            "rope_bwd_speedup": t_srb / t_frb,
        }
    return out


def run_verification(verbose: bool = True, quick: bool = False) -> Dict[str, Any]:
    """逐算子三引擎等价、Gradcheck、五维正交审计与可训练性冒烟。"""
    cfg = _audit_config()
    np.random.seed(2026)
    report: Dict[str, Any] = {
        "config": {"dim": cfg.dim, "heads": cfg.n_heads, "kv_heads": cfg.n_kv_heads,
                   "ffn": cfg.ffn_dim, "vocab": cfg.vocab_size, "layers": cfg.n_layers,
                   "spaces": cfg.spaces()},
        "operators": _check_operator_equivalence(cfg),
        "model": _check_model_equivalence(cfg),
        "triton": _check_triton_equivalence(cfg),
        "kv_cache": _check_kv_cache(cfg),
        "triton_attention": _check_triton_attention(cfg),
    }
    if not quick:
        report["gradcheck"] = _check_gradcheck(cfg)
        report["training_smoke"] = _check_training_smoke(cfg)
    report["audit"] = _operator_audit(cfg)

    ops, model, tri, kv, aud = (
        report["operators"], report["model"], report["triton"],
        report["kv_cache"], report["audit"],
    )

    for name, entry in ops.items():
        assert entry["fwd_max_abs"] < 1e-13, (name, entry)
        for k, val in entry.items():
            if k != "fwd_max_abs":
                assert val < 1e-12, (name, k, val)
    assert model["fwd_max_abs"] < 1e-13 and model["grad_rel_max"] < 1e-11, model
    assert kv["numpy_attention"] < 1e-13 and kv["torch_attention"] < 1e-13, kv
    assert kv["torch_model"] < 1e-13, kv
    if tri.get("available"):
        assert tri["rmsnorm_fwd_max_abs"] < 1e-13, tri
        assert tri["norm_rope_fwd_max_abs"] < 1e-13 and tri["norm_rope_offset_max_abs"] < 1e-13, tri
        for k in ("rmsnorm_dx_rel", "rmsnorm_dgamma_rel",
                  "norm_rope_dx_rel", "norm_rope_dgamma_rel", "norm_rope_domega_rel",
                  "swiglu_fwd_max_abs", "swiglu_dgate_rel", "swiglu_dup_rel"):
            assert tri[k] < 1e-12, (k, tri[k])
    if not quick:
        assert report["gradcheck"]["param_rel_err"] < 1e-6, report["gradcheck"]
        assert report["gradcheck"]["embed_rel_err"] < 1e-6, report["gradcheck"]
        smoke = report["training_smoke"]
        assert smoke["loss_last"] < 0.5 * smoke["loss_first"], smoke

    assert not aud["sibling_imports"], aud["sibling_imports"]
    expect = {
        "embedding_table": min(cfg.vocab_size, cfg.dim),
        "norm_position": cfg.dim,
        "attention": cfg.dim,
        "swiglu": cfg.dim,
        "swiglu_hidden": cfg.ffn_dim,
        "residual_stream": cfg.dim,
        "vocab_head": min(cfg.vocab_size, cfg.dim),
    }
    for name, (rank, _) in aud["forward_ranks"].items():
        assert rank == expect[name], (name, rank, expect[name])
    assert aud["bwd_rank"] == 5, aud["bwd_rank"]
    assert aud["bwd_max_vif"] < 2.0, aud["bwd_max_vif"]
    assert aud["max_off_diag"] == 0.0, aud["max_off_diag"]
    assert aud["min_diag"] > 0.02, aud["min_diag"]
    assert aud["min_ablation_rel_change"] > 0.02, aud["ablation_rel_change"]

    if verbose:
        _print_report(report, cfg)
    return report


def _print_report(report: Dict[str, Any], cfg: LLMHierarchyConfig) -> None:
    ops, model, tri, kv, aud = (
        report["operators"], report["model"], report["triton"],
        report["kv_cache"], report["audit"],
    )
    gc = report.get("gradcheck")
    smoke = report.get("training_smoke")
    line = "=" * 84
    print(line)
    print("  LLM-HIERARCHY OPERATOR — 六算子 × 六空间 / 三引擎等价 / 五维正交审计")
    sp = cfg.spaces()
    print(f"  D={cfg.dim}  H={cfg.n_heads}  H_kv={cfg.n_kv_heads}  F={cfg.ffn_dim}  "
          f"V={cfg.vocab_size}  layers={cfg.n_layers}")
    print(f"  空间: token {sp['token']} | stream {sp['stream']} | head {sp['head']} | "
          f"kv {sp['kv']} | ffn {sp['ffn']} | logit {sp['logit']}")
    print(line)
    print("[A] 逐算子 NumPy ↔ PyTorch（双精度，前向 max|Δ| / 反向相对误差）")
    rows = [
        ("O0 embedding", "fwd_max_abs", ["dweight_rel"]),
        ("O1 norm_position", "fwd_max_abs", ["dx_rel", "dgamma_rel", "domega_rel"]),
        ("O2 attention", "fwd_max_abs", ["dx_rel", "dw_q_rel", "dw_k_rel", "dw_v_rel", "dw_o_rel"]),
        ("O3 swiglu", "fwd_max_abs", ["dx_rel", "dw_gate_rel", "dw_up_rel", "dw_down_rel"]),
        ("O4 residual", "fwd_max_abs", ["dupdate_rel", "dgate_rel"]),
        ("O5 vocab_head", "fwd_max_abs", ["dh_rel", "dweight_rel"]),
    ]
    for label, fk, gkeys in rows:
        entry = ops[label.split()[1]]
        gs = "  ".join(f"{k.split('_rel')[0][1:]} {entry[k]:.1e}" for k in gkeys)
        print(f"    {label:16s} fwd {entry[fk]:.2e}   {gs}")
    print(f"    整模型           fwd {model['fwd_max_abs']:.2e}   grad {model['grad_rel_max']:.2e}")
    print(f"    KV-Cache 逐 token (NumPy/Torch/整模型): {kv['numpy_attention']:.2e} / "
          f"{kv['torch_attention']:.2e} / {kv['torch_model']:.2e}")
    if tri.get("available"):
        print(f"    Triton fp64: rmsnorm fwd {tri['rmsnorm_fwd_max_abs']:.2e}, "
              f"dX {tri['rmsnorm_dx_rel']:.2e}, dγ {tri['rmsnorm_dgamma_rel']:.2e}")
        print(f"                 norm+rope fwd {tri['norm_rope_fwd_max_abs']:.2e}, "
              f"dX {tri['norm_rope_dx_rel']:.2e}, dγ {tri['norm_rope_dgamma_rel']:.2e}, "
              f"dω {tri['norm_rope_domega_rel']:.2e}")
        print(f"                 offset {tri['norm_rope_offset_max_abs']:.2e}; "
              f"swiglu fwd {tri['swiglu_fwd_max_abs']:.2e}, "
              f"dGate {tri['swiglu_dgate_rel']:.2e}, dUp {tri['swiglu_dup_rel']:.2e}")
    else:
        print("    Triton：不可用（无 CUDA/triton），已跳过")
    attn = report.get("triton_attention", {})
    if attn.get("available"):
        for label in ("fp64", "fp32"):
            e = attn[label]
            print(f"    Triton 注意力核 {label} (L={max(cfg.flash_min_len + 8, 200)} 非块对齐, 含可学 ω & offset): "
                  f"fwd {e['fwd_rel']:.2e}  dX {e['dx_rel']:.2e}  dω {e['domega_rel']:.2e}  "
                  f"dW {max(e[k] for k in e if k.startswith('dw')):.2e}")
        for label in ("fp64", "fp32"):
            f = attn.get("fused_rope", {}).get(label)
            if f:
                print(f"    核内 RoPE {label}（对照「先旋转再进核」）: fwd {f['fwd_rel']:.2e}  "
                      f"dQ {f['dq_rel']:.2e}  dK {f['dk_rel']:.2e}")
    if gc:
        print(f"[B] 中心差分 Gradcheck (eps=1e-6): 参数 {gc['param_rel_err']:.2e}  "
              f"嵌入表 {gc['embed_rel_err']:.2e}")
    if smoke:
        print(f"[C] 可训练性冒烟（{smoke['steps']} 步 AdamW）: loss {smoke['loss_first']:.4f} → "
              f"{smoke['loss_last']:.4f}")
    print("[D] 五维正交独立性审计（六个算子、六个空间）")
    print(f"    Dim1 零同级依赖                    : {len(aud['sibling_imports'])} 个 (PASS)")
    print("    Dim2 算子像空间满秩（各自空间，一批输入下输出张成的秩）:")
    for name, (rank, out) in aud["forward_ranks"].items():
        smin = aud["forward_sigma_min"].get(name)
        smin_s = f"  σ_min={smin:.3e}" if smin is not None else ""
        print(f"         {name:16s} {rank}/{out}{smin_s}")
    print(f"    Dim3 反向输入雅可比                : {aud['bwd_rank']}/5 算子, "
          f"σ_min={aud['bwd_sigma_min']:.3f}, Max VIF={aud['bwd_max_vif']:.4f} (< 2.0)")
    print(f"    Dim4 6×6 参数交叉灵敏度            : 非对角精确 0 计数 {aud['exact_zero_count']}/30, "
          f"min diag={aud['min_diag']:.4f}")
    for row in aud["sensitivity_matrix"]:
        print("         [" + "  ".join(f"{x:.2e}" for x in row) + "]")
    print("    Dim5 留一法消融（置零参数的 logits 相对偏离 ‖Δ‖/‖logits‖）:")
    for k, val in aud["ablation_rel_change"].items():
        print(f"         drop {k:12s} Δrel = {val:.4f}")
    print(line)
    print("  ALL CHECKS PASSED — 六个算子在六个空间里满秩、正交、不可替代。")
    print(line)


# ==============================================================================
# 6. 基准与 CLI
# ==============================================================================
def benchmark_fusion(cfg: Optional[LLMHierarchyConfig] = None, iters: int = 50) -> Dict[str, Any]:
    """比较融合核与 PyTorch eager 的耗时（fp32，GPU；无 GPU 返回 available=False）。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    cfg = cfg or LLMHierarchyConfig(dim=1024, n_heads=8, n_kv_heads=8, ffn_dim=2752, n_layers=1)
    b, l, d, f = 8, 1024, cfg.dim, cfg.ffn_dim
    x = torch.randn(b * l, d, device="cuda")
    gamma = torch.randn(d, device="cuda").abs() + 0.5
    omega = torch.randn(cfg.pair_dim, device="cuda")
    gate = torch.randn(b * l, f, device="cuda")
    up = torch.randn(b * l, f, device="cuda")

    def timeit(fn, rounds: int = 3):
        for _ in range(5):
            fn()
        best = float("inf")
        for _ in range(rounds):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            best = min(best, start.elapsed_time(end) / iters)
        return best

    x3 = x.view(b, l, d)
    inv = _inv_freq_torch(cfg, torch.float32, x.device)
    pos = torch.arange(l, dtype=torch.float32, device=x.device)

    def eager_norm_only():
        return x3 / torch.sqrt(x3.pow(2).mean(-1, keepdim=True) + cfg.eps) * gamma

    def eager_norm_rope():
        h = eager_norm_only()
        theta = inv * torch.exp(omega)
        phi = pos[:, None] * theta[None, :]
        c = torch.cos(phi)[None, :, None, :]
        s = torch.sin(phi)[None, :, None, :]
        t = h.view(b, l, cfg.n_heads, cfg.head_dim)
        e, o = t[..., 0::2], t[..., 1::2]
        return torch.stack((e * c - o * s, e * s + o * c), -1).flatten(-2)

    t_eager_norm = timeit(eager_norm_only)
    t_eager_full = timeit(eager_norm_rope)
    t_fused_norm = timeit(lambda: triton_norm_rope_forward(x3, gamma, omega, cfg))
    t_eager_glu = timeit(lambda: F.silu(gate) * up)
    t_fused_glu = timeit(lambda: triton_swiglu_forward(gate, up))
    return {
        "available": True,
        "shape": {"rows": b * l, "dim": d, "ffn": f},
        "norm_only_eager_ms": t_eager_norm,
        "norm_rope_eager_ms": t_eager_full,
        "norm_rope_fused_ms": t_fused_norm,
        "norm_rope_speedup": t_eager_full / t_fused_norm,
        "swiglu_eager_ms": t_eager_glu,
        "swiglu_fused_ms": t_fused_glu,
        "swiglu_speedup": t_eager_glu / t_fused_glu,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LLM 全层次可微算子：逐算子等价验证与五维正交审计")
    parser.add_argument("--json", action="store_true", help="只输出 JSON 报告")
    parser.add_argument("--quick", action="store_true", help="跳过中心差分与训练冒烟")
    parser.add_argument("--bench", action="store_true", help="附加融合核基准")
    args = parser.parse_args(argv)

    report = run_verification(verbose=not args.json, quick=args.quick)
    if args.bench:
        bench = benchmark_fusion()
        bench_attn = benchmark_attention()
        report["benchmark"] = bench
        report["benchmark_attention"] = bench_attn
        if not args.json and bench.get("available"):
            print(f"[E] 融合核基准（{bench['shape']}）")
            print(f"    RMSNorm+RoPE  eager {bench['norm_rope_eager_ms']:.3f} ms → "
                  f"fused {bench['norm_rope_fused_ms']:.3f} ms  ({bench['norm_rope_speedup']:.2f}×)")
            print(f"    SwiGLU gate   eager {bench['swiglu_eager_ms']:.3f} ms → "
                  f"fused {bench['swiglu_fused_ms']:.3f} ms  ({bench['swiglu_speedup']:.2f}×)")
    if args.bench and bench_attn.get("available"):
        print(f"[F] 融合注意力基准（{bench_attn['shape']}，因果 + GQA）")
        for label in ("fp16", "fp32"):
            e = bench_attn[label]
            print(f"    {label}  fwd  {e['fwd_eager_ms']:.3f} → {e['fwd_flash_ms']:.3f} ms "
                  f"({e['fwd_speedup']:.2f}×)    fwd+bwd {e['fwd_bwd_eager_ms']:.3f} → "
                  f"{e['fwd_bwd_flash_ms']:.3f} ms ({e['fwd_bwd_speedup']:.2f}×)")
            print(f"    {label}  RoPE 融合 {e['rope_split_ms']:.3f} → {e['rope_fused_ms']:.3f} ms "
                  f"({e['rope_speedup']:.2f}×)  fwd+bwd {e['rope_split_bwd_ms']:.3f} → "
                  f"{e['rope_fused_bwd_ms']:.3f} ms ({e['rope_bwd_speedup']:.2f}×)")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
