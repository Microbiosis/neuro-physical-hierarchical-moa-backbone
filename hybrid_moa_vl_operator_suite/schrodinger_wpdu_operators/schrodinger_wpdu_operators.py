"""Schrödinger Wave-Particle Duality Unified (WPDU) Neural Operators.

Self-contained, torch-optional-importable operator module implementing:
  1. Unitary 1D/2D Schrödinger Operator (`UnitarySchrodingerOperator`) via
     Strang Split-Step Fourier Method (`norm="ortho"`) + Cayley unitary channel
     mixing (`U = (I - A)(I + A)^{-1}`), supporting both native `"complex"`
     (`[B, ..., D]`) and `"real_imag"` (`[B, ..., D, 2]`) tensor layouts.
  2. Unified Backbone Block (`SchrodingerWPDUBlock`) combining continuous wave
     evolution, Born-rule spike + VQ symbolic collapse, and bounded-logit
     Sinkhorn-Knopp Birkhoff `B_3` 3-stream mixing.
  3. Symplectic Harmonic Wave-Particle Operator (`WPDUOperator`).
  4. Coupled 2D Visual + 1D Text World Model (`MultimodalSchrodingerWorldModel`)
     with formally verified exact density-matrix complementarity loss
     (`0 <= V^2(rho) + D^2(rho) <= 1`).

Importable without PyTorch installed (`HAS_TORCH = False`); instantiating torch
modules without PyTorch raises a clear `ImportError`.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
    _MODULE_BASE: type = nn.Module
    _AUTOGRAD_BASE: type = torch.autograd.Function
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False
    _MODULE_BASE = object
    _AUTOGRAD_BASE = object

if TYPE_CHECKING:
    from torch import Tensor

ComplexFormat = Literal["complex", "real_imag"]
SpatialLayout = Literal["1d", "2d"]

__all__ = [
    "HAS_TORCH",
    "BornSpikeCollapseFn",
    "CayleyUnitaryLinear",
    "ComplexFormat",
    "EnergySpikeCollapseFn",
    "MultimodalSchrodingerLayer",
    "MultimodalSchrodingerWorldModel",
    "SchrodingerOutput",
    "SchrodingerWPDUBlock",
    "SchrodingerWPDUConfig",
    "SpatialLayout",
    "UnitarySchrodingerConfig",
    "UnitarySchrodingerOperator",
    "WPDUBlockOutput",
    "WPDUConfig",
    "WPDUOperator",
    "WaveParticleOutput",
    "WorldModelConfig",
    "WorldModelOutput",
    "pack_wave",
    "sinkhorn_doubly_stochastic",
    "split_wave",
    "wave_particle_duality_loss",
]


def _require_torch(symbol: str) -> None:
    if not HAS_TORCH:
        msg = f"{symbol} requires PyTorch >= 2.0 (torch is not installed)."
        raise ImportError(msg)


def validate_real_tensor(
    x: Tensor,
    *,
    name: str,
    expected_ndim: int,
    d_model: int,
    device: torch.device | None = None,
) -> None:
    """Validate rank, real dtype, channel size, and optional device of a tensor."""
    _require_torch("validate_real_tensor")
    if torch.is_complex(x):
        msg = f"{name} must be a real-valued tensor, got complex dtype {x.dtype}."
        raise ValueError(msg)
    if x.ndim != expected_ndim:
        msg = f"{name} must have {expected_ndim} dims, got shape {tuple(x.shape)}."
        raise ValueError(msg)
    if x.shape[-1] != d_model:
        msg = (
            f"{name} last dim must match d_model={d_model}, "
            f"got {x.shape[-1]} (shape={tuple(x.shape)})."
        )
        raise ValueError(msg)
    if device is not None and x.device != device:
        msg = f"{name} is on device {x.device}, expected {device}."
        raise ValueError(msg)


def validate_wave_tensor(
    psi: Tensor,
    *,
    name: str,
    complex_format: ComplexFormat,
    d_model: int,
    allowed_spatial_ranks: tuple[int, ...] = (1, 2),
    device: torch.device | None = None,
) -> SpatialLayout:
    """Validate a 1D or 2D wave tensor and return its spatial layout."""
    _require_torch("validate_wave_tensor")
    if device is not None and psi.device != device:
        msg = f"{name} is on device {psi.device}, expected {device}."
        raise ValueError(msg)

    if complex_format == "real_imag":
        if torch.is_complex(psi):
            msg = (
                f"{name} must be real-valued with trailing dim 2 when "
                f"complex_format='real_imag', got complex dtype {psi.dtype}."
            )
            raise ValueError(msg)
        if psi.ndim < 4 or psi.shape[-1] != 2:
            msg = (
                f"{name} must have shape [B, ..., D, 2] for "
                f"complex_format='real_imag', got {tuple(psi.shape)}."
            )
            raise ValueError(msg)
        spatial_rank = psi.ndim - 3
        actual_d = psi.shape[-2]
    else:
        spatial_rank = psi.ndim - 2
        actual_d = psi.shape[-1]

    if spatial_rank not in allowed_spatial_ranks:
        allowed_str = ", ".join(f"{r}D" for r in allowed_spatial_ranks)
        msg = (
            f"{name} spatial rank {spatial_rank}D is unsupported "
            f"(allowed: {allowed_str}); got shape {tuple(psi.shape)}."
        )
        raise ValueError(msg)
    if actual_d != d_model:
        msg = (
            f"{name} channel dim must match d_model={d_model}, "
            f"got {actual_d} (shape={tuple(psi.shape)})."
        )
        raise ValueError(msg)
    return "1d" if spatial_rank == 1 else "2d"


def pack_wave(
    re: Tensor,
    im: Tensor | None,
    complex_format: ComplexFormat,
) -> Tensor:
    """Pack real and optional imaginary parts into the configured complex format."""
    _require_torch("pack_wave")
    im_part = torch.zeros_like(re) if im is None else im
    if complex_format == "real_imag":
        return torch.stack([re, im_part], dim=-1)
    if re.dtype in (torch.float16, torch.bfloat16) or im_part.dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        re = re.float()
        im_part = im_part.float()
    return torch.complex(re, im_part)


def split_wave(psi: Tensor, complex_format: ComplexFormat) -> tuple[Tensor, Tensor]:
    """Split a wave tensor into (real, imag) tensors of shape [B, ..., D]."""
    _require_torch("split_wave")
    if complex_format == "real_imag":
        if torch.is_complex(psi):
            msg = (
                "psi must be real-valued with trailing dim 2 when "
                f"complex_format='real_imag', got complex dtype {psi.dtype}."
            )
            raise ValueError(msg)
        if psi.ndim < 1 or psi.shape[-1] != 2:
            msg = (
                "psi must have trailing dim 2 for complex_format='real_imag', "
                f"got shape {tuple(psi.shape)}."
            )
            raise ValueError(msg)
        return psi[..., 0], psi[..., 1]
    if torch.is_complex(psi):
        return psi.real, psi.imag
    return psi, torch.zeros_like(psi)


def _wave_real_dtype(psi: Tensor, complex_format: ComplexFormat) -> torch.dtype:
    if complex_format == "real_imag" or not torch.is_complex(psi):
        return psi.dtype
    return psi.real.dtype


def _wave_prob_density(psi: Tensor, complex_format: ComplexFormat) -> Tensor:
    re, im = split_wave(psi, complex_format)
    return re * re + im * im


def _wave_l2_norm(
    psi: Tensor, complex_format: ComplexFormat, spatial_layout: SpatialLayout
) -> Tensor:
    re, im = split_wave(psi, complex_format)
    orig_dtype = re.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        re = re.float()
        im = im.float()
    dims = (1, 2) if spatial_layout == "1d" else (1, 2, 3)
    sq = (re * re + im * im).sum(dim=dims)
    positive = sq > 0
    safe_sq = torch.where(positive, sq, torch.ones_like(sq))
    norm = torch.where(positive, torch.sqrt(safe_sq), torch.zeros_like(sq))
    return norm.to(orig_dtype) if norm.dtype != orig_dtype else norm


def _phase_rotate_wave(
    psi: Tensor, phase: Tensor, complex_format: ComplexFormat
) -> Tensor:
    if complex_format == "real_imag":
        cos_p = torch.cos(phase)
        sin_p = torch.sin(phase)
        re, im = psi[..., 0], psi[..., 1]
        return torch.stack([re * cos_p - im * sin_p, re * sin_p + im * cos_p], dim=-1)
    orig_dtype = psi.dtype
    complex_half = getattr(torch, "complex32", None)
    work_psi = psi.to(torch.complex64) if orig_dtype == complex_half else psi
    work_phase = (
        phase.float()
        if phase.dtype in (torch.float16, torch.bfloat16)
        or orig_dtype == complex_half
        else phase
    )
    rot = torch.complex(torch.cos(work_phase), torch.sin(work_phase))
    if work_psi.dtype != rot.dtype:
        work_psi = work_psi.to(rot.dtype)
    out = work_psi * rot
    return out.to(orig_dtype) if orig_dtype == complex_half else out


def _fft_ortho_wave(
    psi: Tensor, complex_format: ComplexFormat, spatial_layout: SpatialLayout
) -> Tensor:
    orig_dtype = psi.dtype
    complex_half = getattr(torch, "complex32", None)
    if complex_format == "real_imag" and orig_dtype in (torch.float16, torch.bfloat16):
        work_psi = psi.float()
    elif complex_format == "complex" and orig_dtype == complex_half:
        work_psi = psi.to(torch.complex64)
    else:
        work_psi = psi
    z = (
        torch.view_as_complex(work_psi.contiguous())
        if complex_format == "real_imag"
        else work_psi
    )
    zk = (
        torch.fft.fft(z, dim=1, norm="ortho")
        if spatial_layout == "1d"
        else torch.fft.fft2(z, dim=(1, 2), norm="ortho")
    )
    out = torch.view_as_real(zk) if complex_format == "real_imag" else zk
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def _ifft_ortho_wave(
    psi_k: Tensor, complex_format: ComplexFormat, spatial_layout: SpatialLayout
) -> Tensor:
    orig_dtype = psi_k.dtype
    complex_half = getattr(torch, "complex32", None)
    if complex_format == "real_imag" and orig_dtype in (torch.float16, torch.bfloat16):
        work_psi_k = psi_k.float()
    elif complex_format == "complex" and orig_dtype == complex_half:
        work_psi_k = psi_k.to(torch.complex64)
    else:
        work_psi_k = psi_k
    zk = (
        torch.view_as_complex(work_psi_k.contiguous())
        if complex_format == "real_imag"
        else work_psi_k
    )
    z = (
        torch.fft.ifft(zk, dim=1, norm="ortho")
        if spatial_layout == "1d"
        else torch.fft.ifft2(zk, dim=(1, 2), norm="ortho")
    )
    out = torch.view_as_real(z) if complex_format == "real_imag" else z
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


@dataclass
class SchrodingerOutput:
    """Structured output of UnitarySchrodingerOperator."""

    psi: Tensor
    born_prob: Tensor
    norm_drift: Tensor
    v_ext: Tensor
    layout: SpatialLayout
    complex_format: ComplexFormat

    def to_dict(self) -> dict[str, Tensor | str]:
        """Convert output fields into a plain dictionary."""
        return {field.name: getattr(self, field.name) for field in fields(self)}


@dataclass
class WPDUBlockOutput:
    """Structured output of SchrodingerWPDUBlock."""

    y: Tensor
    psi: Tensor
    vq_loss: Tensor
    spike_rate: Tensor
    born_prob: Tensor
    unitary_norm_drift: Tensor
    token_ids: Tensor
    mix_matrix: Tensor
    v_ext: Tensor
    layout: SpatialLayout
    complex_format: ComplexFormat

    def to_dict(self) -> dict[str, Tensor | str]:
        """Convert output fields into a plain dictionary."""
        return {field.name: getattr(self, field.name) for field in fields(self)}


@dataclass
class WaveParticleOutput:
    """Structured output of WPDUOperator."""

    y: Tensor
    state: tuple[Tensor, Tensor]
    vq_loss: Tensor
    spike_rate: Tensor
    mean_energy: Tensor
    token_ids: Tensor
    mix_matrix: Tensor

    def to_dict(self) -> dict[str, object]:
        """Convert output fields into a plain dictionary."""
        return {
            "y": self.y,
            "state": self.state,
            "vq_loss": self.vq_loss,
            "spike_rate": self.spike_rate,
            "mean_energy": self.mean_energy,
            "token_ids": self.token_ids,
            "mix_matrix": self.mix_matrix,
        }


@dataclass
class WorldModelOutput:
    """Structured output of MultimodalSchrodingerWorldModel."""

    next_img: Tensor
    logits: Tensor
    vq_loss: Tensor
    duality_loss: Tensor
    drift_2d: Tensor
    drift_1d: Tensor
    spike_rate: Tensor
    visibility: Tensor
    distinguishability: Tensor
    v2_plus_d2: Tensor

    def to_dict(self) -> dict[str, Tensor]:
        """Convert output fields into a plain dictionary."""
        return {
            "next_img": self.next_img,
            "logits": self.logits,
            "vq_loss": self.vq_loss,
            "duality_loss": self.duality_loss,
            "drift_2d": self.drift_2d,
            "drift_1d": self.drift_1d,
            "spike_rate": self.spike_rate,
            "V": self.visibility,
            "D": self.distinguishability,
            "V2_plus_D2": self.v2_plus_d2,
        }


@dataclass
class UnitarySchrodingerConfig:
    """Configuration for UnitarySchrodingerOperator."""

    d_model: int = 64
    n_steps: int = 2
    dt_max: float = 0.5
    enable_kerr_nonlinearity: bool = True
    enable_cayley_channel_mix: bool = True
    complex_format: ComplexFormat = "complex"
    eps: float = 1e-4

    def __post_init__(self) -> None:
        if (
            isinstance(self.n_steps, bool)
            or not isinstance(self.n_steps, int)
            or self.n_steps < 0
        ):
            raise ValueError(
                f"n_steps must be a non-negative integer, got {self.n_steps!r}."
            )


@dataclass
class SchrodingerWPDUConfig:
    """Configuration for SchrodingerWPDUBlock."""

    d_model: int = 128
    d_codebook: int = 64
    codebook_size: int = 256
    n_schrodinger_steps: int = 2
    dt_max: float = 0.5
    enable_kerr_nonlinearity: bool = True
    enable_cayley_channel_mix: bool = True
    complex_format: ComplexFormat = "complex"
    surrogate_slope: float = 4.0
    sinkhorn_iters: int = 20
    sinkhorn_logit_bound: float = 2.0
    eps: float = 1e-4


@dataclass
class WPDUConfig:
    """Configuration for WPDUOperator."""

    d_model: int = 128
    d_codebook: int = 64
    codebook_size: int = 256
    dt_max: float = 0.5
    surrogate_slope: float = 4.0
    sinkhorn_iters: int = 20
    sinkhorn_logit_bound: float = 2.0
    eps: float = 1e-4


@dataclass
class WorldModelConfig:
    """Configuration for MultimodalSchrodingerWorldModel."""

    vocab_size: int = 256
    img_channels: int = 3
    img_size: int = 32
    patch_size: int = 4
    d_model: int = 64
    d_codebook: int = 32
    codebook_size: int = 128
    n_layers: int = 2
    n_schrodinger_steps: int = 2
    dt_max: float = 0.4
    complex_format: ComplexFormat = "complex"
    surrogate_slope: float = 4.0
    sinkhorn_iters: int = 20
    sinkhorn_logit_bound: float = 2.0
    lambda_vq: float = 0.1
    lambda_duality: float = 0.05
    duality_target: float = 0.85
    eps: float = 1e-6


class BornSpikeCollapseFn(_AUTOGRAD_BASE):
    """Differentiable Heaviside spike collapse on Born density P = |Psi|^2."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        born_prob: Tensor,
        v_th: Tensor,
        slope: float,
    ) -> Tensor:
        """Emit binary spikes where Born probability density exceeds v_th."""
        _require_torch("BornSpikeCollapseFn")
        spike = (born_prob >= v_th).to(born_prob.dtype)
        ctx.save_for_backward(born_prob, v_th)
        ctx.slope = slope
        return spike

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: Tensor
    ) -> tuple[Tensor, Tensor, None]:
        """Backpropagate using the bounded FastSigmoid surrogate gradient."""
        born_prob, v_th = ctx.saved_tensors
        sg = 1.0 / (1.0 + ctx.slope * (born_prob - v_th).abs()).pow(2)
        grad_prob = grad_output * sg
        grad_vth = -(grad_output * sg)
        while grad_vth.ndim > v_th.ndim:
            grad_vth = grad_vth.sum(dim=0)
        for dim, size in enumerate(v_th.shape):
            if size == 1 and grad_vth.shape[dim] != 1:
                grad_vth = grad_vth.sum(dim=dim, keepdim=True)
        return grad_prob, grad_vth, None


class EnergySpikeCollapseFn(BornSpikeCollapseFn):
    """Differentiable Heaviside spike collapse on wave energy envelope."""


def sinkhorn_doubly_stochastic(
    logits: Tensor,
    n_iters: int = 20,
    logit_bound: float = 2.0,
    eps: float = 1e-6,
) -> Tensor:
    """Project ``[..., N, N]`` logits onto the Birkhoff polytope ``B_N``."""
    _require_torch("sinkhorn_doubly_stochastic")
    if not math.isfinite(logit_bound) or logit_bound <= 0.0:
        raise ValueError(f"logit_bound must be finite and positive, got {logit_bound}")
    if int(n_iters) < 1:
        raise ValueError(f"n_iters must be positive, got {n_iters}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    bounded = logit_bound * torch.tanh(logits / logit_bound)
    x = bounded - bounded.amax(dim=(-2, -1), keepdim=True)
    m = torch.exp(x).clamp_min(eps)
    for _ in range(n_iters):
        row_sum = m.sum(dim=-1, keepdim=True)
        m = m / torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
        col_sum = m.sum(dim=-2, keepdim=True)
        m = m / torch.where(col_sum > 0, col_sum, torch.ones_like(col_sum))
    return m


def wave_particle_duality_loss(
    psi: Tensor,
    complex_format: ComplexFormat = "complex",
    target_frontier: float = 0.85,
    eps: float = 1e-6,
) -> tuple[Tensor, dict[str, Tensor]]:
    """对每个非零通道归一化，等权混合有效通道，保持密度矩阵的迹为一。

    空态及单位置约定 V、D 均为零。保留 eps 参数兼容旧调用，不改变非零态的迹。
    """
    _require_torch("wave_particle_duality_loss")
    re, im = split_wave(psi, complex_format)
    if re.dtype in (torch.float16, torch.bfloat16):
        # 半精度下 256 通道的 count²=65536 会溢出 FP16 上限 65504，统一升至 FP32 累加。
        re = re.float()
        im = im.float()
    _, n_sites, _ = re.shape
    if not n_sites or not re.shape[-1]:
        raise ValueError("互补损失需要非空的位置维和通道维。")
    denom_n = float(max(n_sites - 1, 1))

    pairs = torch.stack((re, im), dim=-1)
    # 按通道先缩放，避免极小非零振幅在平方时下溢。
    peak = pairs.abs().amax(dim=(1, 3), keepdim=True)
    scaled = pairs / torch.where(peak > 0, peak, 1.0)
    norm = torch.linalg.vector_norm(scaled, dim=(1, 3), keepdim=True)
    re_n, im_n = (scaled / torch.where(norm > 0, norm, 1.0)).unbind(-1)
    count = (peak > 0).sum(dim=(1, 2, 3)).clamp_min(1).to(re.dtype)
    p_diag = (re_n.square() + im_n.square()).sum(dim=-1) / count[:, None]
    diag_sq_sum = p_diag.pow(2).sum(dim=-1)

    g_re = torch.matmul(re_n.transpose(1, 2), re_n) + torch.matmul(
        im_n.transpose(1, 2), im_n
    )
    g_im = torch.matmul(re_n.transpose(1, 2), im_n) - torch.matmul(
        im_n.transpose(1, 2), re_n
    )
    tr_rho2 = (g_re * g_re + g_im * g_im).sum(dim=(-2, -1)) / count.square()

    d_sq = ((n_sites * diag_sq_sum - 1.0) / denom_n).clamp(0.0, 1.0)
    v_sq = ((n_sites / denom_n) * (tr_rho2 - diag_sq_sum)).clamp(0.0, 1.0)
    v2_plus_d2 = v_sq + d_sq
    loss = (v2_plus_d2 - target_frontier).pow(2).mean()

    metrics = {
        "V": v_sq.detach().sqrt().mean(),
        "D": d_sq.detach().sqrt().mean(),
        "V2_plus_D2": v2_plus_d2.mean().detach(),
    }
    return loss, metrics


class CayleyUnitaryLinear(_MODULE_BASE):
    """Strictly unitary complex channel mixing via the Cayley transform."""

    def __init__(self, d_model: int, complex_format: ComplexFormat = "complex") -> None:
        """Initialize skew-Hermitian real and imaginary parameter matrices."""
        _require_torch("CayleyUnitaryLinear")
        super().__init__()
        self.d_model = d_model
        self.complex_format: ComplexFormat = complex_format
        scale = 0.1 / math.sqrt(d_model)
        self.w_re = nn.Parameter(torch.randn(d_model, d_model) * scale)
        self.w_im = nn.Parameter(torch.randn(d_model, d_model) * scale)

    def unitary_matrix(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        """Compute the exact complex unitary matrix ``U = (I - A)(I + A)^{-1}``."""
        complex_half = getattr(torch, "complex32", None)
        solve_dtype = torch.complex64 if dtype == complex_half else dtype
        half_dtypes = (torch.float16, torch.bfloat16)
        w_re = self.w_re.float() if self.w_re.dtype in half_dtypes else self.w_re
        w_im = self.w_im.float() if self.w_im.dtype in half_dtypes else self.w_im
        w = torch.complex(w_re, w_im).to(device=device, dtype=solve_dtype)
        a = 0.5 * (w - w.conj().transpose(-2, -1))
        eye = torch.eye(a.shape[-1], device=device, dtype=solve_dtype)
        u = torch.linalg.solve(eye + a, eye - a)
        return u.to(dtype) if u.dtype != dtype else u

    def unitary_real_imag(
        self, real_dtype: torch.dtype, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """Compute ``(U_re, U_im)`` via a real ``2D x 2D`` Cayley linear solve."""
        solve_dtype = (
            torch.float32
            if real_dtype in (torch.float16, torch.bfloat16)
            else real_dtype
        )
        w_re = self.w_re.to(device=device, dtype=solve_dtype)
        w_im = self.w_im.to(device=device, dtype=solve_dtype)
        a_re = 0.5 * (w_re - w_re.transpose(-2, -1))
        a_im = 0.5 * (w_im + w_im.transpose(-2, -1))
        eye = torch.eye(self.d_model, device=device, dtype=solve_dtype)

        lhs = torch.cat(
            [
                torch.cat([eye + a_re, -a_im], dim=-1),
                torch.cat([a_im, eye + a_re], dim=-1),
            ],
            dim=-2,
        )
        rhs = torch.cat(
            [
                torch.cat([eye - a_re, a_im], dim=-1),
                torch.cat([-a_im, eye - a_re], dim=-1),
            ],
            dim=-2,
        )
        u_block = torch.linalg.solve(lhs, rhs)
        return (
            u_block[: self.d_model, : self.d_model].to(real_dtype),
            u_block[self.d_model :, : self.d_model].to(real_dtype),
        )

    def forward(self, psi: Tensor) -> Tensor:
        """Apply unitary channel mixing preserving the configured complex format."""
        if self.complex_format == "real_imag":
            u_re, u_im = self.unitary_real_imag(real_dtype=psi.dtype, device=psi.device)
            re, im = psi[..., 0], psi[..., 1]
            out_re = torch.matmul(re, u_re.transpose(-2, -1)) - torch.matmul(
                im, u_im.transpose(-2, -1)
            )
            out_im = torch.matmul(re, u_im.transpose(-2, -1)) + torch.matmul(
                im, u_re.transpose(-2, -1)
            )
            return torch.stack([out_re, out_im], dim=-1)

        complex_half = getattr(torch, "complex32", None)
        if psi.dtype == complex_half:
            u = self.unitary_matrix(dtype=torch.complex64, device=psi.device)
            return torch.matmul(psi.to(torch.complex64), u.transpose(-2, -1)).to(psi.dtype)
        u = self.unitary_matrix(dtype=psi.dtype, device=psi.device)
        return torch.matmul(psi, u.transpose(-2, -1))


class UnitarySchrodingerOperator(_MODULE_BASE):
    """Strictly unitary 1D/2D complex Schrödinger neural operator."""

    def __init__(self, cfg: UnitarySchrodingerConfig) -> None:
        """Initialize physical parameters, potential net, and Cayley mixer."""
        _require_torch("UnitarySchrodingerOperator")
        super().__init__()
        self.cfg = cfg
        d_model = cfg.d_model

        self.raw_mass_x = nn.Parameter(torch.zeros(d_model))
        self.raw_mass_y = nn.Parameter(torch.zeros(d_model))
        self.raw_dt = nn.Parameter(torch.zeros(d_model))
        self.raw_kerr = nn.Parameter(torch.zeros(d_model))

        self.potential_net = nn.Sequential(
            nn.RMSNorm(d_model),
            nn.Linear(d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )
        self.v_static = nn.Parameter(torch.zeros(d_model))
        self.channel_mix = (
            CayleyUnitaryLinear(d_model, complex_format=cfg.complex_format)
            if cfg.enable_cayley_channel_mix
            else None
        )

    def _safe_physics_params(
        self, real_dtype: torch.dtype, layout: SpatialLayout
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        shape = (
            (1, 1, self.cfg.d_model) if layout == "1d" else (1, 1, 1, self.cfg.d_model)
        )
        mass_x = (
            (nn.functional.softplus(self.raw_mass_x) + self.cfg.eps)
            .to(real_dtype)
            .view(*shape)
        )
        mass_y = (
            (nn.functional.softplus(self.raw_mass_y) + self.cfg.eps)
            .to(real_dtype)
            .view(*shape)
        )
        dt = (torch.sigmoid(self.raw_dt) * self.cfg.dt_max).to(real_dtype).view(*shape)
        kerr_g = torch.tanh(self.raw_kerr).to(real_dtype).view(*shape)
        return mass_x, mass_y, dt, kerr_g

    def _kinetic_dispersion(
        self,
        psi: Tensor,
        layout: SpatialLayout,
        real_dtype: torch.dtype,
        mass_x: Tensor,
        mass_y: Tensor,
    ) -> Tensor:
        if layout == "1d":
            seq_len = psi.shape[1]
            freqs = torch.fft.fftfreq(seq_len, device=psi.device, dtype=real_dtype)
            return (2.0 * math.pi * freqs).pow(2).view(1, seq_len, 1) / (2.0 * mass_x)

        height, width = psi.shape[1], psi.shape[2]
        ky = (
            (
                2.0
                * math.pi
                * torch.fft.fftfreq(height, device=psi.device, dtype=real_dtype)
            )
            .pow(2)
            .view(1, height, 1, 1)
        )
        kx = (
            (
                2.0
                * math.pi
                * torch.fft.fftfreq(width, device=psi.device, dtype=real_dtype)
            )
            .pow(2)
            .view(1, 1, width, 1)
        )
        return ky / (2.0 * mass_y) + kx / (2.0 * mass_x)

    def _strang_split_step(
        self,
        psi: Tensor,
        v_ext: Tensor,
        kinetic_disp: Tensor,
        dt: Tensor,
        kerr_g: Tensor,
        layout: SpatialLayout,
    ) -> Tensor:
        fmt = self.cfg.complex_format
        v1 = (
            v_ext + kerr_g * _wave_prob_density(psi, fmt)
            if self.cfg.enable_kerr_nonlinearity
            else v_ext
        )
        psi = _phase_rotate_wave(psi, -0.5 * dt * v1, fmt)

        psi_k = _fft_ortho_wave(psi, fmt, layout)
        psi_k = _phase_rotate_wave(psi_k, -dt * kinetic_disp, fmt)
        psi = _ifft_ortho_wave(psi_k, fmt, layout)

        v2 = (
            v_ext + kerr_g * _wave_prob_density(psi, fmt)
            if self.cfg.enable_kerr_nonlinearity
            else v_ext
        )
        psi = _phase_rotate_wave(psi, -0.5 * dt * v2, fmt)

        if self.channel_mix is not None:
            psi = self.channel_mix(psi)
        return psi

    def forward(
        self, psi: Tensor, potential_ctx: Tensor | None = None
    ) -> SchrodingerOutput:
        """Evolve a 1D or 2D wave field unitarily and return SchrodingerOutput."""
        fmt = self.cfg.complex_format
        orig_dtype = psi.dtype
        low_prec_real = orig_dtype in (torch.float16, torch.bfloat16)
        low_prec_complex = hasattr(torch, "complex32") and orig_dtype == torch.complex32
        needs_fp32_guard = low_prec_real or low_prec_complex
        if low_prec_real:
            psi = psi.float()
        elif low_prec_complex:
            psi = psi.to(torch.complex64)
        if fmt == "complex" and not torch.is_complex(psi):
            psi = pack_wave(psi, None, "complex")

        layout = validate_wave_tensor(
            psi,
            name="psi",
            complex_format=fmt,
            d_model=self.cfg.d_model,
            allowed_spatial_ranks=(1, 2),
        )
        real_dtype = _wave_real_dtype(psi, fmt)
        mass_x, mass_y, dt, kerr_g = self._safe_physics_params(real_dtype, layout)

        spatial_shape = psi.shape[:-1] if fmt == "real_imag" else psi.shape
        v_base_shape = (
            (1, 1, self.cfg.d_model) if layout == "1d" else (1, 1, 1, self.cfg.d_model)
        )
        v_base = self.v_static.to(real_dtype).view(*v_base_shape)

        if potential_ctx is not None:
            validate_real_tensor(
                potential_ctx,
                name="potential_ctx",
                expected_ndim=len(spatial_shape),
                d_model=self.cfg.d_model,
                device=psi.device,
            )
            if tuple(potential_ctx.shape) != tuple(spatial_shape):
                msg = (
                    f"potential_ctx shape {tuple(potential_ctx.shape)} does not "
                    f"match wave spatial shape {tuple(spatial_shape)}."
                )
                raise ValueError(msg)
            net_dtype = self.potential_net[1].weight.dtype
            v_ext = v_base + self.potential_net(potential_ctx.to(net_dtype)).to(
                real_dtype
            )
        else:
            v_ext = v_base.expand(*spatial_shape)

        kinetic_disp = self._kinetic_dispersion(psi, layout, real_dtype, mass_x, mass_y)
        norm_in = _wave_l2_norm(psi, fmt, layout)

        n_steps = self.cfg.n_steps
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
            raise ValueError(
                f"n_steps must be a non-negative integer, got {n_steps!r}."
            )
        autocast_ctx = (
            torch.autocast(device_type=psi.device.type, enabled=False)
            if (needs_fp32_guard and hasattr(torch, "autocast") and psi.device.type in ("cpu", "cuda"))
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            psi_cur = psi
            for _ in range(n_steps):
                psi_cur = self._strang_split_step(
                    psi_cur, v_ext, kinetic_disp, dt, kerr_g, layout
                )

        norm_out = _wave_l2_norm(psi_cur, fmt, layout)
        out_psi = psi_cur.to(orig_dtype) if (needs_fp32_guard and fmt == "real_imag") else psi_cur
        return SchrodingerOutput(
            psi=out_psi,
            born_prob=_wave_prob_density(psi_cur, fmt),
            norm_drift=(norm_out - norm_in).abs().max(),
            v_ext=v_ext,
            layout=layout,
            complex_format=fmt,
        )


class SchrodingerWPDUBlock(_MODULE_BASE):
    """Unified 1D/2D multimodal world-model backbone block."""

    def __init__(self, cfg: SchrodingerWPDUConfig) -> None:
        """Initialize wave encoder, Schrodinger core, collapse heads, and mHC."""
        _require_torch("SchrodingerWPDUBlock")
        super().__init__()
        self.cfg = cfg
        d_model = cfg.d_model

        self.in_norm = nn.RMSNorm(d_model)
        self.to_wave_re = nn.Linear(d_model, d_model, bias=False)
        self.to_wave_im = nn.Linear(d_model, d_model, bias=False)
        self.state_carry_gate = nn.Parameter(torch.tensor(0.0))

        self.schrodinger = UnitarySchrodingerOperator(
            UnitarySchrodingerConfig(
                d_model=cfg.d_model,
                n_steps=cfg.n_schrodinger_steps,
                dt_max=cfg.dt_max,
                enable_kerr_nonlinearity=cfg.enable_kerr_nonlinearity,
                enable_cayley_channel_mix=cfg.enable_cayley_channel_mix,
                complex_format=cfg.complex_format,
                eps=cfg.eps,
            )
        )
        self.wave_readout = nn.Linear(2 * d_model, d_model, bias=False)
        self.raw_vth = nn.Parameter(torch.full((1, 1, d_model), 0.2))
        self.to_code = nn.Linear(d_model, cfg.d_codebook, bias=False)
        self.codebook = nn.Parameter(
            torch.randn(cfg.codebook_size, cfg.d_codebook) / math.sqrt(cfg.d_codebook)
        )
        self.from_code = nn.Linear(cfg.d_codebook, d_model, bias=False)

        self.n_streams = 3
        self.m_static = nn.Parameter(torch.eye(self.n_streams) * 1.2)
        self.m_dyn_proj = nn.Linear(
            d_model, self.n_streams * self.n_streams, bias=False
        )
        nn.init.zeros_(self.m_dyn_proj.weight)
        # 打破均匀读出落入双随机列和零空间的对称锁死，避免首步混合矩阵梯度归零。
        self.stream_readout_logits = nn.Parameter(
            torch.linspace(0.5, -0.5, self.n_streams)
        )

    def _vq_symbol_collapse(self, h_wave_flat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_e = self.to_code(h_wave_flat)
        z_sq = (z_e**2).sum(dim=-1, keepdim=True)
        c_sq = (self.codebook**2).sum(dim=-1).view(1, 1, -1)
        dists = z_sq + c_sq - 2.0 * torch.matmul(z_e, self.codebook.t())
        token_ids = dists.argmin(dim=-1)
        z_q = nn.functional.embedding(token_ids, self.codebook)
        vq_loss = 0.25 * nn.functional.mse_loss(
            z_q.detach(), z_e
        ) + nn.functional.mse_loss(z_q, z_e.detach())
        return self.from_code(z_e + (z_q - z_e).detach()), vq_loss, token_ids

    def forward(self, x: Tensor, psi_prev: Tensor | None = None) -> WPDUBlockOutput:
        """Run wave evolution, Born collapse, and mHC fusion on 1D or 2D input x."""
        if x.ndim not in (3, 4):
            msg = f"x must have shape [B, L, D] or [B, H, W, D], got {tuple(x.shape)}."
            raise ValueError(msg)
        validate_real_tensor(
            x, name="x", expected_ndim=x.ndim, d_model=self.cfg.d_model
        )
        layout: SpatialLayout = "1d" if x.ndim == 3 else "2d"
        fmt = self.cfg.complex_format

        x_norm = self.in_norm(x)
        psi_0 = pack_wave(self.to_wave_re(x_norm), self.to_wave_im(x_norm), fmt)
        if psi_prev is not None:
            prev_layout = validate_wave_tensor(
                psi_prev,
                name="psi_prev",
                complex_format=fmt,
                d_model=self.cfg.d_model,
                allowed_spatial_ranks=(1 if layout == "1d" else 2,),
                device=x.device,
            )
            if prev_layout != layout or psi_prev.shape != psi_0.shape:
                msg = (
                    f"psi_prev shape {tuple(psi_prev.shape)} must match encoded "
                    f"wave shape {tuple(psi_0.shape)}."
                )
                raise ValueError(msg)
            gamma_carry = torch.sigmoid(self.state_carry_gate)
            psi_0 = (1.0 - gamma_carry) * psi_0 + gamma_carry * psi_prev

        sch_out = self.schrodinger(psi_0, potential_ctx=x_norm)
        batch_size = x.shape[0]
        d_model = self.cfg.d_model
        spatial_dims = x.shape[1:-1]
        n_sites = math.prod(spatial_dims)

        re_out, im_out = split_wave(sch_out.psi, fmt)
        h_wave_flat = self.wave_readout(
            torch.cat([re_out, im_out], dim=-1)
            .to(x.dtype)
            .reshape(batch_size, n_sites, 2 * d_model)
        )
        x_flat = x.reshape(batch_size, n_sites, d_model)
        x_norm_flat = x_norm.reshape(batch_size, n_sites, d_model)
        born_flat = sch_out.born_prob.reshape(batch_size, n_sites, d_model)

        v_th = nn.functional.softplus(self.raw_vth).to(born_flat.dtype) + self.cfg.eps
        spike = BornSpikeCollapseFn.apply(born_flat, v_th, self.cfg.surrogate_slope)
        h_part_raw, vq_loss, token_ids_flat = self._vq_symbol_collapse(h_wave_flat)
        h_part_flat = (spike * h_part_raw).to(x.dtype)

        streams = torch.stack([x_flat, h_wave_flat, h_part_flat], dim=2)
        m_dyn = self.m_dyn_proj(x_norm_flat).view(
            batch_size, n_sites, self.n_streams, self.n_streams
        )
        m_ds = sinkhorn_doubly_stochastic(
            self.m_static.view(1, 1, self.n_streams, self.n_streams) + m_dyn,
            n_iters=self.cfg.sinkhorn_iters,
            logit_bound=self.cfg.sinkhorn_logit_bound,
        )
        mixed_streams = torch.einsum("bnij,bnjd->bnid", m_ds.to(streams.dtype), streams)
        readout_w = nn.functional.softmax(self.stream_readout_logits, dim=0).to(
            mixed_streams.dtype
        )
        y_flat = torch.einsum("i,bnid->bnd", readout_w, mixed_streams)

        return WPDUBlockOutput(
            y=y_flat.reshape(batch_size, *spatial_dims, d_model),
            psi=sch_out.psi,
            vq_loss=vq_loss,
            spike_rate=spike.mean(),
            born_prob=sch_out.born_prob,
            unitary_norm_drift=sch_out.norm_drift,
            token_ids=token_ids_flat.reshape(batch_size, *spatial_dims),
            mix_matrix=m_ds.reshape(
                batch_size, *spatial_dims, self.n_streams, self.n_streams
            ),
            v_ext=sch_out.v_ext,
            layout=layout,
            complex_format=fmt,
        )


class WPDUOperator(_MODULE_BASE):
    """Wave-Particle Duality Unified Operator for 1D multimodal sequences."""

    def __init__(self, cfg: WPDUConfig) -> None:
        """Initialize wave ODE parameters, VQ codebook, and mHC projections."""
        _require_torch("WPDUOperator")
        super().__init__()
        self.cfg = cfg
        d_model = cfg.d_model

        self.in_norm = nn.RMSNorm(d_model)
        self.drive_proj = nn.Linear(d_model, d_model, bias=False)
        self.raw_omega = nn.Parameter(torch.full((1, d_model), 0.5))
        self.raw_gamma = nn.Parameter(torch.full((1, d_model), -0.5))
        self.raw_dt = nn.Parameter(torch.full((1, d_model), 0.0))
        self.raw_vth = nn.Parameter(torch.full((1, d_model), 0.2))
        self.raw_reset = nn.Parameter(torch.full((1, d_model), 0.0))

        self.wave_out_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.to_code = nn.Linear(d_model, cfg.d_codebook, bias=False)
        self.codebook = nn.Parameter(
            torch.randn(cfg.codebook_size, cfg.d_codebook) / math.sqrt(cfg.d_codebook)
        )
        self.from_code = nn.Linear(cfg.d_codebook, d_model, bias=False)

        self.n_streams = 3
        self.m_static = nn.Parameter(torch.eye(self.n_streams) * 1.2)
        self.m_dyn_proj = nn.Linear(
            d_model, self.n_streams * self.n_streams, bias=False
        )
        nn.init.zeros_(self.m_dyn_proj.weight)
        # 打破均匀读出落入双随机列和零空间的对称锁死，避免首步混合矩阵梯度归零。
        self.stream_readout_logits = nn.Parameter(
            torch.linspace(0.5, -0.5, self.n_streams)
        )

    def _safe_wave_params(
        self, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        eps = self.cfg.eps
        return (
            (nn.functional.softplus(self.raw_omega) + eps).to(dtype),
            (nn.functional.softplus(self.raw_gamma) + eps).to(dtype),
            (torch.sigmoid(self.raw_dt) * self.cfg.dt_max).to(dtype),
            (nn.functional.softplus(self.raw_vth) + eps).to(dtype),
            torch.sigmoid(self.raw_reset).to(dtype),
        )

    def _discrete_codebook_collapse(
        self, h_wave: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_e = self.to_code(h_wave)
        z_sq = (z_e**2).sum(dim=-1, keepdim=True)
        c_sq = (self.codebook**2).sum(dim=-1).view(1, 1, -1)
        dists = z_sq + c_sq - 2.0 * torch.matmul(z_e, self.codebook.t())
        indices = dists.argmin(dim=-1)
        z_q = nn.functional.embedding(indices, self.codebook)
        vq_loss = nn.functional.mse_loss(
            z_q.detach(), z_e
        ) * 0.25 + nn.functional.mse_loss(z_q, z_e.detach())
        return self.from_code(z_e + (z_q - z_e).detach()), vq_loss, indices

    def forward(
        self, x: Tensor, state: tuple[Tensor, Tensor] | None = None
    ) -> WaveParticleOutput:
        """Run continuous wave evolution, discrete collapse, and mHC fusion."""
        validate_real_tensor(x, name="x", expected_ndim=3, d_model=self.cfg.d_model)
        batch_size, seq_len, d_model = x.shape
        if seq_len == 0:
            raise ValueError("WPDU 序列不能为空。")

        x_norm = self.in_norm(x)
        drive = self.drive_proj(x_norm)
        omega, gamma, dt, v_th, reset_ratio = self._safe_wave_params(x.dtype)
        omega_sq = omega * omega
        denom = 1.0 + dt * gamma

        if state is None:
            u = torch.zeros(batch_size, d_model, device=x.device, dtype=x.dtype)
            v = torch.zeros(batch_size, d_model, device=x.device, dtype=x.dtype)
        else:
            u, v = state
            validate_real_tensor(
                u, name="state[0]", expected_ndim=2, d_model=d_model, device=x.device
            )
            validate_real_tensor(
                v, name="state[1]", expected_ndim=2, d_model=d_model, device=x.device
            )

            if u.shape[0] != batch_size or v.shape[0] != batch_size:
                raise ValueError("状态与输入的批次大小必须一致。")

        u_seq: list[Tensor] = []
        v_seq: list[Tensor] = []
        s_seq: list[Tensor] = []
        e_seq: list[Tensor] = []
        for t in range(seq_len):
            v = (v + dt * (-omega_sq * u + drive[:, t, :])) / denom
            u = u + dt * v
            energy = torch.sqrt(u * u + (v / omega) ** 2 + self.cfg.eps)
            spike = EnergySpikeCollapseFn.apply(energy, v_th, self.cfg.surrogate_slope)
            u = u - reset_ratio * spike * (u / (energy + self.cfg.eps)) * v_th
            u_seq.append(u)
            v_seq.append(v)
            s_seq.append(spike)
            e_seq.append(energy)

        u_all = torch.stack(u_seq, dim=1)
        v_all = torch.stack(v_seq, dim=1)
        s_all = torch.stack(s_seq, dim=1)
        e_all = torch.stack(e_seq, dim=1)

        h_wave = self.wave_out_proj(torch.cat([u_all, v_all], dim=-1))
        h_part_raw, vq_loss, token_ids = self._discrete_codebook_collapse(h_wave)
        h_part = s_all * h_part_raw

        streams = torch.stack([x, h_wave, h_part], dim=2)
        m_dyn = self.m_dyn_proj(x_norm).view(
            batch_size, seq_len, self.n_streams, self.n_streams
        )
        m_ds = sinkhorn_doubly_stochastic(
            self.m_static.view(1, 1, self.n_streams, self.n_streams) + m_dyn,
            n_iters=self.cfg.sinkhorn_iters,
            logit_bound=self.cfg.sinkhorn_logit_bound,
        )
        mixed_streams = torch.einsum("blij,bljd->blid", m_ds, streams)
        readout_w = nn.functional.softmax(self.stream_readout_logits, dim=0)
        y = torch.einsum("i,blid->bld", readout_w, mixed_streams)

        return WaveParticleOutput(
            y=y,
            state=(u, v),
            vq_loss=vq_loss,
            spike_rate=s_all.mean(),
            mean_energy=e_all.mean(),
            token_ids=token_ids,
            mix_matrix=m_ds,
        )


class MultimodalSchrodingerLayer(_MODULE_BASE):
    """Coupled 2D visual and 1D text Schrödinger-WPDU layer."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        """Initialize cross-modal conditioning projections and WPDU blocks."""
        _require_torch("MultimodalSchrodingerLayer")
        super().__init__()
        self.cfg = cfg
        self.txt_to_vis = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.vis_to_txt = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        block_cfg = SchrodingerWPDUConfig(
            d_model=cfg.d_model,
            d_codebook=cfg.d_codebook,
            codebook_size=cfg.codebook_size,
            n_schrodinger_steps=cfg.n_schrodinger_steps,
            dt_max=cfg.dt_max,
            complex_format=cfg.complex_format,
            surrogate_slope=cfg.surrogate_slope,
            sinkhorn_iters=cfg.sinkhorn_iters,
            sinkhorn_logit_bound=cfg.sinkhorn_logit_bound,
            eps=cfg.eps,
        )
        self.vis_block = SchrodingerWPDUBlock(block_cfg)
        self.txt_block = SchrodingerWPDUBlock(block_cfg)

    def forward(
        self,
        vis: Tensor,
        txt: Tensor,
        psi_vis_prev: Tensor | None = None,
        psi_txt_prev: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Run one cross-conditioned 2D visual + 1D text WPDU layer."""
        validate_real_tensor(vis, name="vis", expected_ndim=4, d_model=self.cfg.d_model)
        validate_real_tensor(
            txt,
            name="txt",
            expected_ndim=3,
            d_model=self.cfg.d_model,
            device=vis.device,
        )
        batch_size, height, width, d_model = vis.shape

        txt_cond = self.txt_to_vis(txt.mean(dim=1)).view(batch_size, 1, 1, d_model)
        vis_cond = self.vis_to_txt(vis.mean(dim=(1, 2))).view(batch_size, 1, d_model)

        vis_out = self.vis_block(vis + txt_cond, psi_prev=psi_vis_prev)
        txt_out = self.txt_block(txt + vis_cond, psi_prev=psi_txt_prev)

        psi_v_flat = (
            vis_out.psi.reshape(batch_size, height * width, d_model, 2)
            if self.cfg.complex_format == "real_imag"
            else vis_out.psi.reshape(batch_size, height * width, d_model)
        )
        dual_v, met_v = wave_particle_duality_loss(
            psi_v_flat,
            complex_format=self.cfg.complex_format,
            target_frontier=self.cfg.duality_target,
            eps=self.cfg.eps,
        )
        dual_t, met_t = wave_particle_duality_loss(
            txt_out.psi,
            complex_format=self.cfg.complex_format,
            target_frontier=self.cfg.duality_target,
            eps=self.cfg.eps,
        )
        aux = {
            "vq_loss": vis_out.vq_loss + txt_out.vq_loss,
            "duality_loss": 0.5 * (dual_v + dual_t),
            "drift_2d": vis_out.unitary_norm_drift,
            "drift_1d": txt_out.unitary_norm_drift,
            "spike_rate": 0.5 * (vis_out.spike_rate + txt_out.spike_rate),
            "V": 0.5 * (met_v["V"] + met_t["V"]),
            "D": 0.5 * (met_v["D"] + met_t["D"]),
            "V2_plus_D2": 0.5 * (met_v["V2_plus_D2"] + met_t["V2_plus_D2"]),
        }
        return vis_out.y, txt_out.y, vis_out.psi, txt_out.psi, aux


class MultimodalSchrodingerWorldModel(_MODULE_BASE):
    """End-to-end multimodal Schrödinger wave-particle world model."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        """Initialize patch/token embeddings, stacked layers, and heads."""
        _require_torch("MultimodalSchrodingerWorldModel")
        super().__init__()
        self.cfg = cfg
        if cfg.patch_size < 1 or cfg.n_layers < 1:
            raise ValueError("图像分块边长和网络层数必须为正。")
        p = cfg.patch_size
        self.patch_embed = nn.Conv2d(
            cfg.img_channels, cfg.d_model, kernel_size=p, stride=p
        )
        self.patch_unembed = nn.ConvTranspose2d(
            cfg.d_model, cfg.img_channels, kernel_size=p, stride=p
        )
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [MultimodalSchrodingerLayer(cfg) for _ in range(cfg.n_layers)]
        )
        self.out_norm_txt = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, img: Tensor, text_ids: Tensor) -> WorldModelOutput:
        """Predict next visual frame, text logits, and structured physics metrics."""
        if img.ndim != 4 or img.shape[1] != self.cfg.img_channels:
            msg = (
                f"img must have shape [B, {self.cfg.img_channels}, H, W], "
                f"got {tuple(img.shape)}."
            )
            raise ValueError(msg)
        if text_ids.ndim != 2 or text_ids.shape[0] != img.shape[0]:
            msg = (
                f"text_ids must have shape [{img.shape[0]}, L], "
                f"got {tuple(text_ids.shape)}."
            )
            raise ValueError(msg)

        if any(n == 0 or n % self.cfg.patch_size for n in img.shape[-2:]):
            raise ValueError("图像高宽必须为分块边长的正整数倍，避免丢失边缘。")
        if text_ids.shape[1] == 0:
            raise ValueError("文本序列不能为空。")
        vis = self.patch_embed(img).permute(0, 2, 3, 1).contiguous()
        txt = self.tok_embed(text_ids)

        psi_v: Tensor | None = None
        psi_t: Tensor | None = None
        total_vq = torch.tensor(0.0, device=img.device, dtype=img.dtype)
        total_dual = torch.tensor(0.0, device=img.device, dtype=img.dtype)
        max_drift_2d = torch.tensor(0.0, device=img.device, dtype=img.dtype)
        max_drift_1d = torch.tensor(0.0, device=img.device, dtype=img.dtype)
        last_aux: dict[str, Tensor] = {}

        for layer in self.layers:
            vis, txt, psi_v, psi_t, aux = layer(vis, txt, psi_v, psi_t)
            total_vq = total_vq + aux["vq_loss"]
            total_dual = total_dual + aux["duality_loss"]
            max_drift_2d = torch.maximum(max_drift_2d, aux["drift_2d"])
            max_drift_1d = torch.maximum(max_drift_1d, aux["drift_1d"])
            last_aux = aux

        next_img = self.patch_unembed(vis.permute(0, 3, 1, 2).contiguous())
        logits = self.lm_head(self.out_norm_txt(txt))
        n_layers = float(len(self.layers))

        return WorldModelOutput(
            next_img=next_img,
            logits=logits,
            vq_loss=total_vq / n_layers,
            duality_loss=total_dual / n_layers,
            drift_2d=max_drift_2d,
            drift_1d=max_drift_1d,
            spike_rate=last_aux["spike_rate"],
            visibility=last_aux["V"],
            distinguishability=last_aux["D"],
            v2_plus_d2=last_aux["V2_plus_D2"],
        )
