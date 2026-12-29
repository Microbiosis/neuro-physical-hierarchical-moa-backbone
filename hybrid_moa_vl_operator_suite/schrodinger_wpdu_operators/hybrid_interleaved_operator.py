"""Hybrid Interleaved Operator (Woodbury Cayley + Causal Born-Sparse KV).

Implements the formally verified three-solution architecture from
``ThreeSolutionsVerification.lean``:

1. **Intra-block Path B (Woodbury Cayley Unitary Mixing)**:
   Block-diagonal rank-``r`` Hermitian Hamiltonian ``H = V V^H`` evolved via
   ``U_W psi = psi - 2 i alpha V (I_r + i alpha V^H V)^{-1} V^H psi`` in
   ``O(M B r^2 + M r^3)`` time with exact ``U_W^H U_W = I``.
2. **Cross-block Relaxed Path A (Causal Born-Gated Sparse KV + Per-Token
   Energy Matching)**:
   Born energy ``p_j = ||psi_j||^2 / sum ||psi_t||^2`` selects causal Top-``k``
   candidate keys, row-stochastic softmax over ``Re<q_i, k_j> / sqrt(d)``
   recovers phase discrimination and 1-to-``N`` anchor broadcasting, and
   causal per-token energy matching
   ``r_tilde_i = min(1, ||psi_i|| / (||r_i|| + eps)) * r_i`` eliminates
   ``l^2`` broadcast amplification without future norm leakage.
3. **Convex Residual Gating**:
   逐通道门的凸组合可能放大能量。每个独立块按本块输入范数约束输出，
   保留块内幺正变换且不引入跨块的未来信息。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional dependency guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment, misc]
    HAS_TORCH = False


@dataclass(frozen=True)
class HybridInterleavedConfig:
    """Configuration for ``HybridInterleavedBlock`` and NumPy reference.

    Attributes:
        embed_dim: Complex channel dimension ``D``.
        block_size: Intra-block length ``B`` for block-diagonal Cayley mixing.
        woodbury_rank: Low-rank factor width ``r`` (``r <= B`` recommended).
        top_k: Number of causal Born-gated sparse KV slots per query token.
        alpha: Real Cayley evolution step size.
        born_bias_scale: Weight ``beta`` on ``log(p_j + eps)`` Born prior.
        eps: Positive numerical stabilizer for energy-matched projection.
        init_gate_bias: Initial sigmoid bias ``b_gamma`` for convex gating.
        interface: Tensor interface (``"complex"`` or ``"real_imag"``).

    """

    embed_dim: int = 64
    block_size: int = 16
    woodbury_rank: int = 4
    top_k: int = 8
    alpha: float = 0.5
    born_bias_scale: float = 0.25
    eps: float = 1e-6
    init_gate_bias: float = -2.0
    interface: Literal["complex", "real_imag"] = "complex"
    causal_intra_block: bool = False

    def __post_init__(self) -> None:
        """Validate configuration invariants."""
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive.")
        if self.woodbury_rank <= 0:
            raise ValueError("woodbury_rank must be positive.")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if self.eps <= 0.0:
            raise ValueError("eps must be strictly positive.")
        if self.interface not in ("complex", "real_imag"):
            raise ValueError("interface must be 'complex' or 'real_imag'.")


@dataclass
class HybridInterleavedOutput:
    """Structured output container for a hybrid interleaved layer."""

    output: Any
    unitary_branch: Any
    kv_branch: Any
    gate: Any
    energy_ratio: float

    def __getattribute__(self, name):
        # 保留公开诊断值的标量接口，在实际读取时再取回设备值。
        value = super().__getattribute__(name)
        if HAS_TORCH and torch.is_tensor(value) and value.ndim == 0 and not value.requires_grad:
            return value.item()
        return value


# ---------------------------------------------------------------------------
# Pure NumPy exact reference implementation (for torch-free formal testing)
# ---------------------------------------------------------------------------


def woodbury_cayley_block_apply_np(
    psi_block: np.ndarray,
    v_factor: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Apply exact rank-``r`` Woodbury Cayley unitary operator to one block.

    Computes ``U_W psi = psi - 2 i alpha V (I_r + i alpha V^H V)^{-1} V^H psi``
    in ``O(B r^2 + r^3)`` time without forming the ``B x B`` inverse.

    Args:
        psi_block: Complex array of shape ``(B, D)``.
        v_factor: Complex low-rank factor ``V`` of shape ``(B, r)``.
        alpha: Real step size.

    Returns:
        Unitary-evolved complex block of shape ``(B, D)``.

    """
    rank = v_factor.shape[1]
    c = 1j * float(alpha)
    v_h = v_factor.conj().T  # (r, B)
    gram = v_h @ v_factor  # (r, r) Hermitian
    core = np.eye(rank, dtype=np.complex128) + c * gram
    proj = v_h @ psi_block  # (r, D)
    solved = np.linalg.solve(core, proj)  # (r, D)
    return psi_block - (2.0 * c) * (v_factor @ solved)


def block_diag_woodbury_cayley_np(
    psi: np.ndarray,
    v_factors: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Apply block-diagonal Woodbury Cayley evolution across ``M`` blocks.

    Args:
        psi: Complex sequence of shape ``(L, D)`` where ``L = M * B``.
        v_factors: Complex factors of shape ``(M, B, r)``.
        alpha: Real step size.

    Returns:
        Evolved sequence of shape ``(L, D)`` with zero cross-block leakage.

    """
    num_blocks, block_size, _ = v_factors.shape
    seq_len, dim = psi.shape
    if seq_len != num_blocks * block_size:
        raise ValueError("Sequence length must equal num_blocks * block_size.")
    blocks = psi.reshape(num_blocks, block_size, dim)
    out = np.empty_like(blocks)
    for m in range(num_blocks):
        out[m] = woodbury_cayley_block_apply_np(blocks[m], v_factors[m], alpha)
    return out.reshape(seq_len, dim)


def per_token_energy_match_np(
    psi: np.ndarray,
    readout: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply causal per-token energy-matched projection.

    Scales each token ``i`` solely by ``min(1, ||psi_i|| / (||r_i|| + eps))``,
    guaranteeing ``||r_tilde_i|| <= ||psi_i||`` with zero future norm leakage.

    Args:
        psi: Input reference sequence of shape ``(..., D)``.
        readout: Raw KV readout of shape ``(..., D)``.
        eps: Positive stabilizer.

    Returns:
        Energy-matched readout of the same shape.

    """
    psi_norm = np.linalg.norm(psi, axis=-1, keepdims=True)
    r_norm = np.linalg.norm(readout, axis=-1, keepdims=True)
    scale = np.minimum(1.0, psi_norm / (r_norm + eps))
    return scale * readout


def causal_born_sparse_kv_np(
    psi: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    top_k: int,
    born_bias_scale: float = 0.25,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute causal Born-gated Top-``k`` sparse KV readout with energy match.

    Uses causal prefix Born energy ``||psi_j||^2`` to select at most ``top_k``
    keys ``j <= i`` for each query ``i``, applies row-stochastic softmax over
    ``Re<q_i, k_j> / sqrt(D) + beta * log(p_j + eps)``, and finishes with
    causal per-token energy-matched normalization.

    Args:
        psi: Complex state sequence ``(L, D)``.
        q: Complex query sequence ``(L, D)``.
        k: Complex key sequence ``(L, D)``.
        v: Complex value sequence ``(L, D)``.
        top_k: Maximum sparse keys attended per query.
        born_bias_scale: Born log-energy prior weight ``beta``.
        eps: Positive stabilizer.

    Returns:
        Energy-matched complex readout of shape ``(L, D)``.

    """
    seq_len, dim = psi.shape
    if seq_len < 1 or top_k < 1 or eps <= 0:
        raise ValueError("序列长度、候选数和 eps 必须为正。")
    scale_inv_sqrt = 1.0 / np.sqrt(float(dim))
    token_energy = np.sum(np.abs(psi) ** 2, axis=-1)  # (L,)
    raw_out = np.zeros_like(psi)

    for i in range(seq_len):
        prefix_energy = token_energy[: i + 1]
        prefix_total = float(np.sum(prefix_energy)) + eps
        born_probs = prefix_energy / prefix_total
        cand_count = min(top_k, i + 1)
        if cand_count == i + 1:
            idx = np.arange(i + 1)
        else:
            idx = np.argsort(-prefix_energy, kind="stable")[:cand_count]

        # Complex inner product real part Re<q_i, k_j> preserves relative phase
        logits = (
            np.real(np.sum(np.conj(q[i : i + 1]) * k[idx], axis=-1))
            * scale_inv_sqrt
            + born_bias_scale * np.log(born_probs[idx] + eps)
        )
        logits = logits - float(np.max(logits))
        weights = np.exp(logits)
        weights = weights / float(np.sum(weights))
        raw_out[i] = np.sum(weights[:, None] * v[idx], axis=0)

    return per_token_energy_match_np(psi, raw_out, eps=eps)


def hybrid_interleaved_forward_np(
    psi: np.ndarray,
    v_factors: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    gamma: np.ndarray,
    cfg: HybridInterleavedConfig,
) -> HybridInterleavedOutput:
    """Run one NumPy reference ``HybridInterleavedBlock`` forward pass.

    Args:
        psi: Complex input ``(L, D)``.
        v_factors: Block-diagonal low-rank factors ``(M, B, r)``.
        q: Complex queries ``(L, D)``.
        k: Complex keys ``(L, D)``.
        v: Complex values ``(L, D)``.
        gamma: Convex gate in ``[0, 1]``, broadcastable to ``(L, D)``.
        cfg: Operator configuration.

    Returns:
        ``HybridInterleavedOutput`` containing branches and energy ratio.

    """
    gamma_arr = np.asarray(gamma, dtype=np.float64)
    if (
        not np.all(np.isfinite(gamma_arr))
        or np.any(gamma_arr < 0.0)
        or np.any(gamma_arr > 1.0)
    ):
        raise ValueError("Convex gate gamma must be finite and lie in [0, 1].")
    if cfg.causal_intra_block:
        # 每个位置仅由块内前缀确定实生成元，Cayley 相位逐位置保持模长。
        power = np.cumsum(np.sum(np.abs(v_factors) ** 2, axis=-1), axis=1)
        phase = 1j * cfg.alpha * power.reshape(-1, 1)
        u_branch = psi * ((1 - phase) / (1 + phase))
    else:
        u_branch = block_diag_woodbury_cayley_np(psi, v_factors, cfg.alpha)
    r_branch = causal_born_sparse_kv_np(
        psi=psi,
        q=q,
        k=k,
        v=v,
        top_k=cfg.top_k,
        born_bias_scale=cfg.born_bias_scale,
        eps=cfg.eps,
    )
    out = (1.0 - gamma_arr) * u_branch + gamma_arr * r_branch
    shape = (len(psi), 1, psi.shape[-1]) if cfg.causal_intra_block else (*v_factors.shape[:2], psi.shape[-1])
    limit = np.linalg.norm(psi.reshape(shape), axis=(-2, -1), keepdims=True)
    actual = np.linalg.norm(out.reshape(shape), axis=(-2, -1), keepdims=True)
    scale = np.divide(limit, actual, out=np.ones_like(actual), where=actual > limit)
    out = (out.reshape(shape) * scale).reshape(psi.shape)
    in_energy = float(np.sum(np.abs(psi) ** 2))
    out_energy = float(np.sum(np.abs(out) ** 2))
    ratio = out_energy / in_energy if in_energy > 0.0 else 0.0
    return HybridInterleavedOutput(
        output=out,
        unitary_branch=u_branch,
        kv_branch=r_branch,
        gate=gamma,
        energy_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# PyTorch differentiable production modules (guarded by HAS_TORCH)
# ---------------------------------------------------------------------------

if HAS_TORCH:

    class BlockWoodburyCayleyLayer(nn.Module):
        """Block-diagonal rank-``r`` Hermitian Woodbury Cayley unitary layer."""

        def __init__(
            self,
            embed_dim: int,
            block_size: int,
            woodbury_rank: int,
            alpha: float = 0.5,
        ) -> None:
            """Initialize low-rank complex factor projection and step size."""
            super().__init__()
            self.embed_dim = embed_dim
            self.block_size = block_size
            self.woodbury_rank = woodbury_rank
            self.v_real = nn.Linear(embed_dim * 2, woodbury_rank, bias=False)
            self.v_imag = nn.Linear(embed_dim * 2, woodbury_rank, bias=False)
            self.alpha = nn.Parameter(torch.tensor(float(alpha)))

        def forward(self, psi: torch.Tensor, *, causal=False) -> torch.Tensor:
            """Apply exact ``O(M B r^2 + M r^3)`` intra-block Cayley step.

            Args:
                psi: Complex tensor of shape ``(Batch, L, D)``.

            Returns:
                Unitary-evolved complex tensor of shape ``(Batch, L, D)``.

            """
            batch, seq_len, dim = psi.shape
            pad = (self.block_size - (seq_len % self.block_size)) % self.block_size
            if pad > 0:
                psi_padded = F.pad(psi, (0, 0, 0, pad))
            else:
                psi_padded = psi

            num_blocks = psi_padded.shape[1] // self.block_size
            blocks = psi_padded.reshape(batch, num_blocks, self.block_size, dim)
            ri = torch.cat([blocks.real, blocks.imag], dim=-1)
            v_factor = torch.complex(F.linear(ri, self.v_real.weight.to(ri.dtype)), F.linear(ri, self.v_imag.weight.to(ri.dtype)))
            if causal:
                power = v_factor.abs().square().sum(-1, keepdim=True).cumsum(dim=2)
                phase = 1j * self.alpha.to(power.dtype) * power
                evolved = blocks * ((1 - phase) / (1 + phase))
                return evolved.reshape(batch, -1, dim)[:, :seq_len]
            v_factor = v_factor / (
                torch.linalg.vector_norm(v_factor, dim=-2, keepdim=True) + 1e-6
            )

            # V: (Batch, M, B, r), V^H: (Batch, M, r, B)
            v_h = v_factor.conj().transpose(-1, -2)
            gram = torch.matmul(v_h, v_factor)  # (Batch, M, r, r)
            eye_r = torch.eye(
                self.woodbury_rank,
                dtype=psi.dtype,
                device=psi.device,
            )
            c = 1j * self.alpha.to(psi.real.dtype)
            core = eye_r + c * gram
            proj = torch.matmul(v_h, blocks)  # (Batch, M, r, D)
            solved = torch.linalg.solve(core, proj)
            evolved = blocks - (2.0 * c) * torch.matmul(v_factor, solved)
            out = evolved.reshape(batch, num_blocks * self.block_size, dim)
            return out[:, :seq_len, :]

    class CausalBornSparseKVLayer(nn.Module):
        """Causal Born-gated Top-``k`` sparse KV with per-token energy match."""

        def __init__(
            self,
            embed_dim: int,
            top_k: int = 8,
            born_bias_scale: float = 0.25,
            eps: float = 1e-6,
        ) -> None:
            """Initialize complex Q/K/V projections and Born prior parameters."""
            super().__init__()
            self.embed_dim = embed_dim
            if top_k < 1 or eps <= 0:
                raise ValueError("候选数和 eps 必须为正。")
            self.top_k = top_k
            self.eps = eps
            self.born_bias_scale = nn.Parameter(
                torch.tensor(float(born_bias_scale)),
            )
            self.q_proj = nn.Linear(embed_dim * 2, embed_dim * 2, bias=False)
            self.k_proj = nn.Linear(embed_dim * 2, embed_dim * 2, bias=False)
            self.v_proj = nn.Linear(embed_dim * 2, embed_dim * 2, bias=False)

        @staticmethod
        def _to_complex(x_ri: torch.Tensor) -> torch.Tensor:
            """Convert concatenated ``(real, imag)`` tensor to complex."""
            real, imag = x_ri.chunk(2, dim=-1)
            return torch.complex(real, imag)

        @staticmethod
        @torch.no_grad()
        def _prefix_indices(energy: torch.Tensor, count: int) -> torch.Tensor:
            """合并相邻区间的前 k 项。同分保留较早位置，-1 仅表示空位。"""
            batch, length = energy.shape
            indices = torch.arange(length, device=energy.device)[None, :, None].expand(batch, -1, -1)
            rows = torch.arange(batch, device=energy.device)[:, None, None]
            width = 1
            while width < length:
                previous = F.pad(indices[:, :-width], (0, 0, width, 0), value=-1)
                choices = torch.cat((previous, indices), dim=-1)
                values = energy[rows, choices.clamp_min(0)].masked_fill(choices < 0, -torch.inf)
                order = torch.argsort(values, descending=True, stable=True)[..., :count]
                indices = choices.gather(-1, order)
                width *= 2
            return indices

        def forward(self, psi: torch.Tensor) -> torch.Tensor:
            """Compute causal sparse KV readout with per-token energy bound.

            Args:
                psi: Complex tensor of shape ``(Batch, L, D)``.

            Returns:
                Energy-matched complex readout of shape ``(Batch, L, D)``.

            """
            _, seq_len, dim = psi.shape
            ri = torch.cat([psi.real, psi.imag], dim=-1)
            q = self._to_complex(F.linear(ri, self.q_proj.weight.to(ri.dtype)))
            k = self._to_complex(F.linear(ri, self.k_proj.weight.to(ri.dtype)))
            v = self._to_complex(F.linear(ri, self.v_proj.weight.to(ri.dtype)))

            if seq_len == 0:
                raise ValueError("稀疏读出需要非空序列。")
            # 先按因果前缀中的能量选候选，再在候选内计算相位相关性。
            energy = (psi.real.square() + psi.imag.square()).sum(dim=-1)
            prefix = energy.cumsum(dim=-1) + self.eps
            idx = self._prefix_indices(energy, min(self.top_k, seq_len))
            rows = torch.arange(psi.shape[0], device=psi.device)[:, None, None]
            selected = idx.clamp_min(0)
            prob = energy[rows, selected] / prefix.unsqueeze(-1)
            keys = k[rows, selected]
            scores = (q.unsqueeze(-2).conj() * keys).real.sum(dim=-1) / (float(dim) ** 0.5)
            scores = scores + self.born_bias_scale * torch.log(prob + self.eps)
            weights = torch.softmax(scores.masked_fill(idx < 0, -torch.inf), dim=-1)
            raw_out = (weights.unsqueeze(-1) * v[rows, selected]).sum(dim=-2)

            # Causal per-token energy-matched projection
            psi_norm = torch.linalg.vector_norm(psi, dim=-1, keepdim=True)
            r_norm = torch.linalg.vector_norm(raw_out, dim=-1, keepdim=True)
            scale = torch.clamp(psi_norm / (r_norm + self.eps), max=1.0)
            return raw_out * scale

    class HybridInterleavedBlock(nn.Module):
        """Single convex-gated hybrid interleaved layer (Path B + Path A).

        因果契约：块间严格因果（``is_block_causal = True``，切口 ``m * block_size``
        反向泄密为 0）；块内 Path B 为 Woodbury Cayley 幺正混合，数学上下三角幺正阵必为
        对角阵，因此非对角幺正混合天然在块内双向（``is_intra_block_causal = False``）。
        """

        is_block_causal: bool = True
        is_intra_block_causal: bool = False

        def __init__(self, cfg: HybridInterleavedConfig) -> None:
            """Initialize Path B, relaxed Path A, and convex gate."""
            super().__init__()
            self.cfg = cfg
            self.path_b = BlockWoodburyCayleyLayer(
                embed_dim=cfg.embed_dim,
                block_size=cfg.block_size,
                woodbury_rank=cfg.woodbury_rank,
                alpha=cfg.alpha,
            )
            self.path_a = CausalBornSparseKVLayer(
                embed_dim=cfg.embed_dim,
                top_k=cfg.top_k,
                born_bias_scale=cfg.born_bias_scale,
                eps=cfg.eps,
            )
            self.gate_proj = nn.Linear(cfg.embed_dim * 2, cfg.embed_dim)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, cfg.init_gate_bias)

        def forward(self, x: torch.Tensor) -> HybridInterleavedOutput:
            with torch.autocast(x.device.type, enabled=False):
                original = x.dtype
                if original in (torch.float16, torch.bfloat16):
                    x = x.float()
                elif original == getattr(torch, "complex32", None):
                    x = x.to(torch.complex64)
                result = self._evolve(x)
                if original in (torch.float16, torch.bfloat16):
                    result = replace(result, output=result.output.to(original))
                return result

        def _evolve(self, x: torch.Tensor) -> HybridInterleavedOutput:
            """Run convex-gated hybrid interleaved evolution.

            Args:
                x: Complex tensor ``(Batch, L, D)`` when
                    ``cfg.interface == "complex"``, or real tensor
                    ``(Batch, L, D, 2)`` when ``cfg.interface == "real_imag"``.

            Returns:
                ``HybridInterleavedOutput`` preserving the input interface.

            """
            if self.cfg.interface == "real_imag":
                if x.shape[-1] != 2:
                    raise ValueError(
                        f"real_imag interface requires last dimension 2, got {x.shape[-1]}"
                    )
                psi = torch.complex(x[..., 0], x[..., 1])
            else:
                psi = x

            u_branch = self.path_b(psi, causal=self.cfg.causal_intra_block)
            r_branch = self.path_a(psi)
            ri = torch.cat([psi.real, psi.imag], dim=-1)
            gamma = torch.sigmoid(F.linear(ri, self.gate_proj.weight.to(ri.dtype), self.gate_proj.bias.to(ri.dtype)))
            out_c = (1.0 - gamma) * u_branch + gamma * r_branch
            # 逐块投影。尾块只补零，不把后续块的能量借给前面的块。
            batch, length, dim = psi.shape
            size = 1 if self.cfg.causal_intra_block else self.cfg.block_size
            pad = (-length) % size
            blocks = F.pad(out_c, (0, 0, 0, pad)).reshape(batch, -1, size, dim)
            inputs = F.pad(psi, (0, 0, 0, pad)).reshape_as(blocks)
            limit = torch.linalg.vector_norm(inputs, dim=(-2, -1), keepdim=True)
            actual = torch.linalg.vector_norm(blocks, dim=(-2, -1), keepdim=True)
            over = actual > limit
            scale = torch.where(over, limit / torch.where(over, actual, 1.0), 1.0)
            out_c = (blocks * scale).reshape(batch, -1, dim)[:, :length]

            in_e = (psi.real**2 + psi.imag**2).sum().detach()
            out_e = (out_c.real**2 + out_c.imag**2).sum().detach()
            ratio = out_e / torch.where(in_e > 0, in_e, 1.)

            if self.cfg.interface == "real_imag":
                out_final = torch.stack([out_c.real, out_c.imag], dim=-1)
            else:
                out_final = out_c

            return HybridInterleavedOutput(
                output=out_final,
                unitary_branch=u_branch,
                kv_branch=r_branch,
                gate=gamma,
                energy_ratio=ratio,
            )

    class HybridInterleavedStack(nn.Module):
        """Arbitrary-depth ``K``-layer stack of ``HybridInterleavedBlock``."""

        def __init__(self, num_layers: int, cfg: HybridInterleavedConfig) -> None:
            """Initialize ``num_layers`` stacked hybrid interleaved blocks."""
            super().__init__()
            if num_layers <= 0:
                raise ValueError("num_layers must be positive.")
            self.layers = nn.ModuleList(
                [HybridInterleavedBlock(cfg) for _ in range(num_layers)],
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Apply ``K`` stacked layers with guaranteed ``l^2`` bound."""
            h = x
            for layer in self.layers:
                h = layer(h).output
            return h
