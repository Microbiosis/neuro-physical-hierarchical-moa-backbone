#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""SpinChiralityOperator —— 物理忠实的旋量手性算子（复旋量 / 真 SU(2) / 精确 Dirac 演化）

本文件仅保留旋量手性算子本体（NumPy 参考、PyTorch 模块、Triton 融合序列核、
SU(2)/四元数/Dirac/规范链接与 ABJ 记账原语）。
P1–P45 物理自检与 14 个扩展格点/QFT 验证模块已剥离至
`tests/physics_checks/spin_chirality/`（算子本体不依赖也不包含测试代码）。
"""

from __future__ import annotations

import numpy as np

try:
    import os as _os_triton; _os_triton.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1"); import triton
    import triton.language as tl

    HAS_TRITON = True
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name not in ("torch", "triton"):
        raise
    HAS_TRITON = False
    triton = None
    tl = None

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name != "torch":
        raise
    HAS_TORCH = False
    torch = None  # type: ignore
    nn = None  # type: ignore


# ==============================================================================
# 1. Dirac 代数（Weyl 表象）
# ==============================================================================
I2 = np.eye(2, dtype=complex)
S1 = np.array([[0, 1], [1, 0]], dtype=complex)
S2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
S3 = np.array([[1, 0], [0, -1]], dtype=complex)
Z2 = np.zeros((2, 2), dtype=complex)
SIG = (S1, S2, S3)

GAMMA0 = np.block([[Z2, I2], [I2, Z2]])
GAMMA = (
    GAMMA0,
    np.block([[Z2, S1], [-S1, Z2]]),
    np.block([[Z2, S2], [-S2, Z2]]),
    np.block([[Z2, S3], [-S3, Z2]]),
)
GAMMA5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]   # 由代数定义导出，本基下 = diag(-1,-1,1,1)
BETA = GAMMA0
ETA = np.diag([1.0, -1.0, -1.0, -1.0])
ID4 = np.eye(4, dtype=complex)
PL = 0.5 * (ID4 - GAMMA5)
PR = 0.5 * (ID4 + GAMMA5)


def su2(axis: np.ndarray, theta: float) -> np.ndarray:
    """U = cos(θ/2) I − i sin(θ/2) n̂·σ ∈ SU(2)。"""
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n == 0.0:
        return I2.copy()
    n_hat = axis / n
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * (
        n_hat[0] * S1 + n_hat[1] * S2 + n_hat[2] * S3
    )


def apply_su2_spinor(u1, u2, axis, theta):
    """对二分量旋量作用 U(axis, θ)；支持 numpy 与 torch（复数）。"""
    if HAS_TORCH and isinstance(axis, torch.Tensor):
        real_dtype = torch.float64 if u1.real.dtype == torch.float64 else torch.float32
        axis_t = axis.to(dtype=real_dtype)
        norm2 = (axis_t * axis_t).sum()
        is_zero = norm2 <= 0.0
        norm = torch.sqrt(torch.where(is_zero, torch.ones_like(norm2), norm2))
        n = torch.where(is_zero, torch.zeros_like(axis_t), axis_t / norm)
        theta_t = theta if isinstance(theta, torch.Tensor) else torch.as_tensor(
            theta, dtype=real_dtype, device=axis_t.device
        )
        c = torch.where(is_zero, torch.ones_like(norm2), torch.cos(theta_t / 2.0))
        s = torch.where(is_zero, torch.zeros_like(norm2), torch.sin(theta_t / 2.0))
        a1 = n[2] * u1 + (n[0] - 1j * n[1]) * u2
        a2 = (n[0] + 1j * n[1]) * u1 - n[2] * u2
        return c * u1 - 1j * s * a1, c * u2 - 1j * s * a2

    axis = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(axis))
    if n == 0.0:
        return u1, u2
    n = axis / n
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    # (n·σ)ψ = (n3 u1 + (n1 − i n2) u2, (n1 + i n2) u1 − n3 u2)
    a1 = n[2] * u1 + (n[0] - 1j * n[1]) * u2
    a2 = (n[0] + 1j * n[1]) * u1 - n[2] * u2
    return c * u1 - 1j * s * a1, c * u2 - 1j * s * a2


def su2_exp(omega: np.ndarray) -> np.ndarray:
    """光滑 SU(2) 指数映射：U(ω) = exp(-i ω·σ/2)，在 ω=0 处无奇点。"""
    w = np.asarray(omega, dtype=float)
    phi2 = float(np.dot(w, w))
    if phi2 < 1e-8:
        x2 = 0.25 * phi2
        c = 1.0 - 0.5 * x2 + (x2 * x2) / 24.0
        half_sinc = 0.5 * (1.0 - x2 / 6.0 + (x2 * x2) / 120.0)
    else:
        phi = float(np.sqrt(phi2))
        c = float(np.cos(0.5 * phi))
        half_sinc = float(np.sin(0.5 * phi) / phi)
    return c * I2 - 1j * half_sinc * (w[0] * S1 + w[1] * S2 + w[2] * S3)


def _apply_su2_omega_numpy(u1, u2, omega):
    """用李代数旋转矢量 ω = θ n̂ 作用在二分量旋量上，ω=0 处使用 Taylor 展开无奇点。"""
    w = np.asarray(omega, dtype=float)
    phi2 = float(np.dot(w, w))
    if phi2 < 1e-8:
        x2 = 0.25 * phi2
        c = 1.0 - 0.5 * x2 + (x2 * x2) / 24.0
        half_sinc = 0.5 * (1.0 - x2 / 6.0 + (x2 * x2) / 120.0)
    else:
        phi = float(np.sqrt(phi2))
        c = float(np.cos(0.5 * phi))
        half_sinc = float(np.sin(0.5 * phi) / phi)
    a1 = w[2] * u1 + (w[0] - 1j * w[1]) * u2
    a2 = (w[0] + 1j * w[1]) * u1 - w[2] * u2
    return c * u1 - 1j * half_sinc * a1, c * u2 - 1j * half_sinc * a2


class SpinChiralityConfig:
    """配置：dim 必须为 4 的倍数（G 个 Dirac 旋量），dt 为演化步长。"""

    def __init__(self, dim: int = 16, dt: float = 0.1, absorption: bool = True,
                 quaternion: bool = True, gauge_mode: str = "protocol",
                 splitting_order: int | None = None) -> None:
        if dim <= 0 or dim % 4 != 0:
            raise ValueError(f"dim 必须为 4 的正整数倍（Dirac 旋量），当前 {dim}")
        if dt <= 0:
            raise ValueError(f"dt 必须为正，当前 {dt}")
        if gauge_mode not in ("protocol", "generator"):
            raise ValueError(f"gauge_mode 必须为 'protocol' 或 'generator'，当前 {gauge_mode!r}")
        order = (2 if gauge_mode == "generator" else 1) if splitting_order is None else int(splitting_order)
        if order not in (1, 2):
            raise ValueError(f"splitting_order 必须为 1 或 2，当前 {splitting_order!r}")
        self.dim = dim
        self.dt = float(dt)
        self.absorption = bool(absorption)
        self.quaternion = bool(quaternion)
        self.gauge_mode = gauge_mode
        self.splitting_order = order

    @property
    def n_groups(self) -> int:
        return self.dim // 4

    def __repr__(self) -> str:
        return (f"SpinChiralityConfig(dim={self.dim}, dt={self.dt:g}, absorption={self.absorption}, "
                f"gauge_mode={self.gauge_mode!r}, splitting_order={self.splitting_order})")


class _RealSpinChiralityConfig(SpinChiralityConfig):
    """实数等变包装器的配置视图：保留外部真实特征维 ``dim``，并将 ``n_groups`` 对齐内部旋量组数。"""

    def __init__(self, base: SpinChiralityConfig, n_groups: int, representation: str) -> None:
        super().__init__(
            dim=base.dim,
            dt=base.dt,
            absorption=base.absorption,
            quaternion=base.quaternion,
            gauge_mode=base.gauge_mode,
            splitting_order=base.splitting_order,
        )
        self._n_groups = int(n_groups)
        self._representation = representation

    @property
    def n_groups(self) -> int:
        return self._n_groups

    def __repr__(self) -> str:
        return (
            f"_RealSpinChiralityConfig(dim={self.dim}, n_groups={self._n_groups}, "
            f"representation={self._representation!r}, dt={self.dt:g}, "
            f"absorption={self.absorption}, gauge_mode={self.gauge_mode!r}, "
            f"splitting_order={self.splitting_order})"
        )


# ==============================================================================
# 2. 参考实现（NumPy，复数）
# ==============================================================================
def _split(x):
    """(…,4G) → ψ_L=(…,2G), ψ_R=(…,2G)，保持每组内部顺序。"""
    shape = x.shape
    g = shape[-1] // 4
    xg = x.reshape(*shape[:-1], g, 4)
    return xg[..., 0:2], xg[..., 2:4]


def _join(pl, pr):
    g = pl.shape[-2]
    out = np.concatenate([pl, pr], axis=-1)          # (...,G,4)
    return out.reshape(*out.shape[:-2], 4 * g)


def spin_chirality_numpy_forward(x, params, dt: float, absorption: bool = True,
                                 gauge_mode: str = "protocol",
                                 splitting_order: int | None = None):
    """物理忠实前向（NumPy）。

    Args:
        x: 复数数组 (B, L, 4G)。
        params: dict，键为
            theta_L, axis_L(3,G), theta_R, axis_R(3,G),
            B(3,G), mu(G), mass(G), gamma(G)
        dt: 演化步长。
        absorption: 是否包含吸收项 e^{-Γdt}。
        gauge_mode: "protocol"（瞬时转角 θ_{L/R}）或 "generator"（连续规范势，ω=A·dt）。
        splitting_order: 1 或 2（"generator" 默认 2 阶对称 Strang 分裂）。
    Returns:
        y: 复数数组 (B, L, 4G)。
    """
    if gauge_mode not in ("protocol", "generator"):
        raise ValueError(f"gauge_mode 必须为 'protocol' 或 'generator'，当前 {gauge_mode!r}")
    order = (2 if gauge_mode == "generator" else 1) if splitting_order is None else int(splitting_order)
    if order not in (1, 2):
        raise ValueError(f"splitting_order 必须为 1 或 2，当前 {splitting_order!r}")

    x = np.asarray(x, dtype=np.complex128)
    pl, pr = _split(x)                      # (B,L,G,2)
    G = x.shape[-1] // 4
    theta_L = np.asarray(params["theta_L"], dtype=float).reshape(G)
    theta_R = np.asarray(params["theta_R"], dtype=float).reshape(G)
    axis_L = np.asarray(params["axis_L"], dtype=float).reshape(3, G)
    axis_R = np.asarray(params["axis_R"], dtype=float).reshape(3, G)
    B = np.asarray(params["B"], dtype=float).reshape(3, G)
    mu = np.asarray(params["mu"], dtype=float).reshape(G)
    mass = np.asarray(params["mass"], dtype=float).reshape(G)
    gamma = np.asarray(params["gamma"], dtype=float).reshape(G) if absorption else np.zeros(G)

    scale_g = float(dt) if gauge_mode == "generator" else 1.0
    frac_g = (0.5 * scale_g) if order == 2 else scale_g

    pl_out = np.empty_like(pl)
    pr_out = np.empty_like(pr)
    for g in range(G):
        c2, s2 = np.cos(mass[g] * dt / 2), np.sin(mass[g] * dt / 2)
        l1 = c2 * pl[..., g, 0] - 1j * s2 * pr[..., g, 0]
        l2 = c2 * pl[..., g, 1] - 1j * s2 * pr[..., g, 1]
        r1 = c2 * pr[..., g, 0] - 1j * s2 * pl[..., g, 0]
        r2 = c2 * pr[..., g, 1] - 1j * s2 * pl[..., g, 1]

        thL = theta_L[g] * frac_g
        thR = theta_R[g] * frac_g
        l1, l2 = apply_su2_spinor(l1, l2, axis_L[:, g], thL)
        r1, r2 = apply_su2_spinor(r1, r2, axis_R[:, g], -thR)  # R†

        omega_B = -mu[g] * float(dt) * B[:, g]                  # H = -mu B·Sigma
        l1, l2 = _apply_su2_omega_numpy(l1, l2, omega_B)
        r1, r2 = _apply_su2_omega_numpy(r1, r2, omega_B)

        if order == 2:
            l1, l2 = apply_su2_spinor(l1, l2, axis_L[:, g], thL)
            r1, r2 = apply_su2_spinor(r1, r2, axis_R[:, g], -thR)

        nl1 = c2 * l1 - 1j * s2 * r1
        nl2 = c2 * l2 - 1j * s2 * r2
        nr1 = c2 * r1 - 1j * s2 * l1
        nr2 = c2 * r2 - 1j * s2 * l2
        att = np.exp(-gamma[g] * dt)
        pl_out[..., g, 0] = nl1 * att
        pl_out[..., g, 1] = nl2 * att
        pr_out[..., g, 0] = nr1 * att
        pr_out[..., g, 1] = nr2 * att
    return _join(pl_out, pr_out)


_VALID_REAL_REPS = ("dirac8", "chiral4", "su2_quat4")
_SCALE_CLIP_MIN = 1e-15


def _inv_softplus_np(rate: np.ndarray) -> np.ndarray:
    """数值稳定地求 softplus(gamma) = rate (> 0) 的逆映射。"""
    r = np.asarray(rate, dtype=np.float64)
    out = np.empty_like(r)
    tiny = r <= 1e-12
    mid = (~tiny) & (r < 30.0)
    big = ~(tiny | mid)
    out[tiny] = -30.0
    out[mid] = np.log(np.expm1(r[mid]))
    out[big] = r[big]
    return out


def _pack_real_spinor_np(x: np.ndarray, representation: str) -> tuple[np.ndarray, int]:
    """将实数特征 x ∈ ℝ^{...×D} 等距/保结构打包为复数 Dirac 旋量 ∈ ℂ^{...×4G}。"""
    if representation not in _VALID_REAL_REPS:
        raise ValueError(
            f"representation 必须为 'dirac8'、'chiral4' 或 'su2_quat4'，当前 {representation!r}"
        )
    if np.iscomplexobj(x):
        raise TypeError("real_spin_chirality_numpy_forward 仅接受实数数组；复数旋量请用 spin_chirality_numpy_forward")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"输入至少需 1 维，当前 shape={arr.shape}")
    D = arr.shape[-1]
    batch = arr.shape[:-1]
    if representation == "dirac8":
        if D == 0 or D % 8 != 0:
            raise ValueError(f"representation='dirac8' 要求最后一维为 8 的正整数倍，当前 {D}")
        G = D // 8
        v = arr.reshape(*batch, G, 2, 4)
        xc = (v[..., 0, :] + 1j * v[..., 1, :]).reshape(*batch, 4 * G)
        return xc.astype(np.complex128), G
    if D == 0 or D % 4 != 0:
        raise ValueError(f"representation={representation!r} 要求最后一维为 4 的正整数倍，当前 {D}")
    G = D // 4
    xg = arr.reshape(*batch, G, 4)
    xc = np.zeros((*batch, G, 4), dtype=np.complex128)
    if representation == "chiral4":
        xc[..., 0] = xg[..., 0] + 1j * xg[..., 1]   # ψ_L0 = L
        xc[..., 2] = xg[..., 2] + 1j * xg[..., 3]   # ψ_R0 = R
    else:  # "su2_quat4"
        xc[..., 0] = xg[..., 0] + 1j * xg[..., 1]
        xc[..., 1] = xg[..., 2] + 1j * xg[..., 3]
    return xc.reshape(*batch, 4 * G), G


def _unpack_real_spinor_np(yc: np.ndarray, representation: str, G: int) -> np.ndarray:
    """将复数 Dirac 旋量 yc ∈ ℂ^{...×4G} 解包回对应实数表示。"""
    batch = yc.shape[:-1]
    yg = yc.reshape(*batch, G, 4)
    if representation == "dirac8":
        return np.stack([yg.real, yg.imag], axis=-2).reshape(*batch, 8 * G)
    if representation == "chiral4":
        return np.stack(
            [yg[..., 0].real, yg[..., 0].imag, yg[..., 2].real, yg[..., 2].imag], axis=-1
        ).reshape(*batch, 4 * G)
    return np.stack(
        [yg[..., 0].real, yg[..., 0].imag, yg[..., 1].real, yg[..., 1].imag], axis=-1
    ).reshape(*batch, 4 * G)


def real_spin_chirality_numpy_forward(
    x,
    params: dict,
    dt: float,
    representation: str = "dirac8",
    absorption: bool = True,
    gauge_mode: str = "protocol",
    splitting_order: int | None = None,
) -> np.ndarray:
    """实数等变包装前向（NumPy），将主流实值张量严格按同构打包进复数 Dirac 旋量演化。

    三种表示：
    - ``"dirac8"`` (D=8G)：ℂ^{4G} ≅ ℝ^{8G} 的等距全息双射 (Re Ψ, Im Ψ)，保留全部 13G 参数。
    - ``"chiral4"`` (D=4G)：Cartan S_z=+1/2 手性子空间 (L, 0, R, 0)，钉死 axis=e_z、B=0，无漏失保范。
    - ``"su2_quat4"`` (D=4G)：ℂ^2 ≅ ℝ^4 四元数表示 (z0, z1, 0, 0)，钉死 mass=0、θ_R=0，精确实现 SU(2)⊂SO(4)。
    """
    arr = np.asarray(x)
    out_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    xc, G = _pack_real_spinor_np(arr, representation)
    p_eff = dict(params)
    if representation == "chiral4":
        ez = np.zeros((3, G), dtype=float)
        ez[2, :] = 1.0
        p_eff["axis_L"] = ez
        p_eff["axis_R"] = ez
        B_in = np.asarray(params["B"], dtype=float).reshape(3, G).copy()
        B_in.fill(0.0)
        p_eff["B"] = B_in
    elif representation == "su2_quat4":
        p_eff["mass"] = np.zeros(G, dtype=float)
        p_eff["theta_R"] = np.zeros(G, dtype=float)
    yc = spin_chirality_numpy_forward(
        xc, p_eff, dt, absorption=absorption, gauge_mode=gauge_mode, splitting_order=splitting_order
    )
    return _unpack_real_spinor_np(yc, representation, G).astype(out_dtype, copy=False)


def _to_real_numpy(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    if np.iscomplexobj(arr):
        raise TypeError("Procrustes 求解器仅接受实数输入矩阵")
    return np.asarray(arr, dtype=np.float64)


def fit_chiral_procrustes(x, y, dt: float = 1.0) -> dict:
    """二维手性相位 Procrustes 闭式最优解（零迭代，纯 NumPy）。

    对实数对 ``(x, y) ∈ ℝ^{...×4G}``（按 ``(Re L, Im L, Re R, Im R)`` 配对），在每组上直接求
    ``min Σ ‖y - a · R(α_L, α_R) x‖²`` 与耦合轴矢估计 ``max Re(e^{iψ}⟨L_x,L_y⟩ + e^{-iψ}⟨R_x,R_y⟩)``：
    返回 ``alpha_L, alpha_R``（逆时针 2D 相位角），以及按 ``"chiral4"`` 约定对齐的
    ``theta_L = -2 α_L, theta_R = +2 α_R``、衰减系数 ``scale``、吸收率 ``gamma``
    与耦合轴向旋转估计 ``axial_angle = angle(⟨L_x,L_y⟩^* + ⟨R_x,R_y⟩)``、``common_angle``。
    """
    if dt <= 0:
        raise ValueError(f"dt 必须为正，当前 {dt}")
    xa = _to_real_numpy(x)
    ya = _to_real_numpy(y)
    if xa.shape != ya.shape:
        raise ValueError(f"x 与 y 形状必须一致，当前 {xa.shape} vs {ya.shape}")
    if xa.ndim < 1 or xa.shape[-1] == 0 or xa.shape[-1] % 4 != 0:
        raise ValueError(f"最后一维必须为 4 的正整数倍，当前 {xa.shape}")
    G = xa.shape[-1] // 4
    xg = xa.reshape(-1, G, 4)
    yg = ya.reshape(-1, G, 4)

    Lx = xg[:, :, 0] + 1j * xg[:, :, 1]
    Rx = xg[:, :, 2] + 1j * xg[:, :, 3]
    Ly = yg[:, :, 0] + 1j * yg[:, :, 1]
    Ry = yg[:, :, 2] + 1j * yg[:, :, 3]

    zL = np.sum(Lx.conj() * Ly, axis=0)
    zR = np.sum(Rx.conj() * Ry, axis=0)
    nL2 = np.sum(Lx.real ** 2 + Lx.imag ** 2, axis=0)
    nR2 = np.sum(Rx.real ** 2 + Rx.imag ** 2, axis=0)

    alpha_L = np.angle(zL)
    alpha_R = np.angle(zR)
    theta_L = -2.0 * alpha_L
    theta_R = 2.0 * alpha_R

    eps = 1e-30
    scale_L = np.abs(zL) / np.maximum(nL2, eps)
    scale_R = np.abs(zR) / np.maximum(nR2, eps)
    scale = (np.abs(zL) + np.abs(zR)) / np.maximum(nL2 + nR2, eps)
    gamma = np.maximum(0.0, -np.log(np.clip(scale, _SCALE_CLIP_MIN, 1.0)) / float(dt))

    z_axial = zL.conj() + zR
    axial_angle = np.angle(z_axial)
    axial_scale = np.abs(z_axial) / np.maximum(nL2 + nR2, eps)
    common_angle = np.angle(zL + zR)

    return {
        "alpha_L": alpha_L,
        "alpha_R": alpha_R,
        "theta_L": theta_L,
        "theta_R": theta_R,
        "scale_L": scale_L,
        "scale_R": scale_R,
        "scale": scale,
        "gamma": gamma,
        "axial_angle": axial_angle,
        "axial_scale": axial_scale,
        "common_angle": common_angle,
    }


def _su2_quat_to_omega(q: np.ndarray) -> np.ndarray:
    """将单位四元数 q=(q0, q1, q2, q3)（对应 q0 I - i q·σ）精确映为轴角向量 ω。"""
    q0 = float(q[0])
    v = np.asarray(q[1:4], dtype=np.float64)
    vn2 = float(np.dot(v, v))
    if vn2 < 1e-24:
        if q0 >= 0.0:
            # 2 * atan2(vn, q0) / vn ≈ 2 / q0
            return (2.0 / max(q0, 1e-30)) * v
        return np.array([0.0, 0.0, 2.0 * np.pi], dtype=np.float64)
    vn = float(np.sqrt(vn2))
    theta = 2.0 * float(np.arctan2(vn, q0))
    return (theta / vn) * v


def fit_su2_procrustes(x, y) -> tuple[np.ndarray, float | np.ndarray, np.ndarray]:
    """ℂ^2 ≅ ℝ^4 群上的 SU(2) 闭式 Procrustes 求解（零迭代，无需 SVD）。

    Args:
        x, y: 实数 ``(..., 4)`` / ``(..., 4G)`` 或复数 ``(..., 2)`` / ``(..., 2G)`` 成对样本。
    Returns:
        ``(omega, scale, U)``：单组（D=4 实或 D=2 复）时形状为 ``((3,), float, (2, 2))``，
        多组（G > 1）时形状为 ``((G, 3), (G,), (G, 2, 2))``，均满足 ``U ≈ su2_exp(omega)`` 且
        ``min Σ ‖y - scale · U x‖²``。
    """
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    xa = np.asarray(x)
    ya = np.asarray(y)
    if xa.shape != ya.shape:
        raise ValueError(f"x 与 y 形状必须一致，当前 {xa.shape} vs {ya.shape}")
    if xa.ndim < 1:
        raise ValueError(f"输入至少需 1 维，当前 {xa.shape}")
    is_cplx = np.iscomplexobj(xa) or np.iscomplexobj(ya)
    if is_cplx:
        if xa.shape[-1] == 0 or xa.shape[-1] % 2 != 0:
            raise ValueError(f"复数输入最后一维必须为 2 的正整数倍，当前 {xa.shape}")
        G = xa.shape[-1] // 2
        px = np.asarray(xa, dtype=np.complex128).reshape(-1, G, 2)
        py = np.asarray(ya, dtype=np.complex128).reshape(-1, G, 2)
    else:
        if xa.shape[-1] == 0 or xa.shape[-1] % 4 != 0:
            raise ValueError(f"实数输入最后一维必须为 4 的正整数倍，当前 {xa.shape}")
        G = xa.shape[-1] // 4
        xr = np.asarray(xa, dtype=np.float64).reshape(-1, G, 2, 2)
        yr = np.asarray(ya, dtype=np.float64).reshape(-1, G, 2, 2)
        px = xr[..., 0] + 1j * xr[..., 1]
        py = yr[..., 0] + 1j * yr[..., 1]

    omegas = np.zeros((G, 3), dtype=np.float64)
    scales = np.zeros(G, dtype=np.float64)
    Us = np.zeros((G, 2, 2), dtype=np.complex128)
    for g in range(G):
        Xg = px[:, g, :]
        Yg = py[:, g, :]
        # C = Σ y_m x_m†；tr(U† C) = q0 Re tr(C) - Σ_{k=1}^3 q_k Im tr(σ_k C)
        C = Yg.T @ Xg.conj()
        b = np.array(
            [
                float(np.real(np.trace(C))),
                float(-np.imag(np.trace(S1 @ C))),
                float(-np.imag(np.trace(S2 @ C))),
                float(-np.imag(np.trace(S3 @ C))),
            ],
            dtype=np.float64,
        )
        bn = float(np.linalg.norm(b))
        den = float(np.sum(Xg.real ** 2 + Xg.imag ** 2))
        if bn < 1e-30 or den < 1e-30:
            omegas[g] = 0.0
            scales[g] = 0.0
            Us[g] = I2.copy()
        else:
            q = b / bn
            omegas[g] = _su2_quat_to_omega(q)
            scales[g] = bn / den
            Us[g] = su2_exp(omegas[g])
    if G == 1:
        return omegas[0], float(scales[0]), Us[0]
    return omegas, scales, Us


def _dirac_coefficients(cross):
    """将质量半步夹心矩阵的互相关分解为三个实四元数系数。"""
    def coeff(block):
        return np.array([np.trace(block).real,
                         *(-np.trace(sigma @ block).imag for sigma in (S1, S2, S3))])

    diagonal = coeff((cross[:2, :2] + cross[2:, 2:]) / 2)
    coupling = coeff(0.5j * (cross[:2, 2:] + cross[2:, :2]))
    difference = coeff((cross[:2, :2] - cross[2:, 2:]) / 2)
    return diagonal, coupling, difference


def _fit_dirac_group(cross, polar):
    """在完整物理传播子族内最大化 Re tr(U† C)，无需猜测不可辨识的磁场。"""
    # 实际分裂为 K diag(L,R) K，K = exp(-i t σ_x/2) ⊗ I，t = m dt。
    # 对固定 t，左右 SU(2) 单位四元数分别沿 v ± d，其中 v = e cos(t)+f sin(t)。
    # 无噪声时极分解的两个系数列平行，主右奇异向量直接给出质量角（模 π）。
    pe, pf, _ = _dirac_coefficients(polar)
    _, _, vh = np.linalg.svd(np.stack([pe, pf], axis=1), full_matrices=False)
    t0 = np.arctan2(vh[0, 1], vh[0, 0])
    e, f, d = _dirac_coefficients(cross)
    candidates = [t0, 0., np.pi / 2]

    # 含噪样本下直接拟合原始互相关。消去两侧旋转后的目标平方为
    # 2(a + sqrt(a²-4p))，a = |d|²+|v|²，p = (d·v)²。
    # 令 z=tan(t)，则 a=A/Q，p=P/Q。驻点满足 p'²-a a'p'+p a'²=0。
    # 同时纳入各自极值及不可导点，覆盖正交、共线和常数目标的退化情况。
    poly = np.polynomial.Polynomial
    q = poly([1., 0., 1.])
    a = (d @ d) * q + poly([e @ e, 2 * (e @ f), f @ f])
    p = poly([d @ e, d @ f]) ** 2
    da = a.deriv() * q - a * q.deriv()
    dp = p.deriv() * q - p * q.deriv()
    for equation in (dp * dp * q - a * da * dp + p * da * da, da, dp, a * a - 4 * p * q):
        candidates.extend(np.arctan(z.real) for z in equation.roots() if abs(z.imag) < 1e-6)

    def pair(t):
        v = np.cos(t) * e + np.sin(t) * f
        return v + d, v - d

    def score(t):
        return sum(np.linalg.norm(b) for b in pair(t))

    t = max(candidates, key=score)
    # 完全可实现的目标优先采用极分解精确解，避免近多重根引入的微小角度偏差。
    if abs(score(t0) - score(t)) <= 1e-14 * score(t):
        t = t0
    wl, wr = (_su2_quat_to_omega(b / np.linalg.norm(b)) if np.any(b) else np.zeros(3)
              for b in pair(t))
    return t, wl, -wr, score(t)


def fit_dirac_procrustes(x, y, dt: float = 1.0, gauge_mode: str = "protocol",
                         *, absorption: bool = True, splitting_order: int | None = None) -> dict:
    """分组求解实数 dirac8 样本的质量、手性旋转和非负衰减率。

    单次观测无法分离 μ、B 与独立的左右 SU(2) 旋转。取等价规范 μ=1、B=0，
    将磁旋转并入两侧手性旋转。两种分裂阶数在此规范下对应同一传播子。
    返回的轴和 B 按 NumPy 传播子约定为 (3,G)，unitary_target 为无约束极因子。
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt 必须为有限正数")
    xa, ya = _to_real_numpy(x), _to_real_numpy(y)
    if xa.shape != ya.shape or not xa.size:
        raise ValueError("x 与 y 必须非空且形状一致")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        raise ValueError("x 与 y 必须为有限实数")
    xc, groups = _pack_real_spinor_np(xa, "dirac8")
    yc, _ = _pack_real_spinor_np(ya, "dirac8")
    cfg = SpinChiralityConfig(4 * groups, dt, absorption, gauge_mode=gauge_mode,
                              splitting_order=splitting_order)
    xg, yg = xc.reshape(-1, groups, 4), yc.reshape(-1, groups, 4)
    cross = np.einsum("ngi,ngj->gij", yg, xg.conj())
    u, singular, vh = np.linalg.svd(cross)
    polar = u @ vh
    energy = np.sum(np.abs(xg) ** 2, axis=(0, 2))
    if np.any(energy == 0):
        raise ValueError("每组 x 至少需要一个非零样本")
    params = dict(mu=np.ones(groups), B=np.zeros((3, groups)), mass=np.empty(groups))
    rotations = np.empty((2, groups, 3))
    scales = np.empty(groups)
    for g in range(groups):
        t, rotations[0, g], rotations[1, g], score = _fit_dirac_group(cross[g], polar[g])
        params["mass"][g] = t / dt
        scales[g] = np.clip(score / energy[g], _SCALE_CLIP_MIN, 1.) if absorption else 1.
    params["gamma"] = -np.log(scales) / dt
    for name, w in zip(("L", "R"), rotations):
        norm = np.linalg.norm(w, axis=1)
        axis = np.zeros_like(w)
        axis[:, 2] = 1.
        np.divide(w, norm[:, None], out=axis, where=norm[:, None] > 0)
        params["axis_" + name] = axis.T
        params["theta_" + name] = norm / (dt if gauge_mode == "generator" else 1.)
    fitted = propagator_numpy(params, dt, absorption, groups, gauge_mode, cfg.splitting_order)
    residual = yg - np.einsum("gij,ngj->ngi", fitted, xg)
    return dict(params, scale=scales, unitary_target=polar,
                unconstrained_scale=np.maximum(singular.sum(axis=1) / energy, _SCALE_CLIP_MIN),
                residual_fro=np.linalg.norm(residual, axis=(0, 2)))


# ==============================================================================
# 3. PyTorch 模块（复数张量，可微）
# ==============================================================================
if HAS_TORCH:


    def _axis_to_unit_torch(axis):
        """安全单位化 (G,3)：零轴返回零向量，避免 0/0 NaN 与 ~1e30 梯度爆炸。"""
        nrm2 = (axis * axis).sum(dim=-1, keepdim=True)
        is_zero = nrm2 <= 0.0
        nrm = torch.sqrt(torch.where(is_zero, torch.ones_like(nrm2), nrm2))
        return torch.where(is_zero, torch.zeros_like(axis), axis / nrm)

    def _sinc_half_cos_torch(omega):
        """光滑计算 cos(|ω|/2) 与 sin(|ω|/2)/|ω|（ω=0 处用偶次 Taylor 展开，无 √0/÷0 奇点）。"""
        phi2 = (omega * omega).sum(dim=-1)
        x2 = 0.25 * phi2
        small = x2 < 1e-8
        x2_safe = torch.where(small, torch.ones_like(x2), x2)
        phi_safe = torch.sqrt(4.0 * x2_safe)
        c = torch.where(small, 1.0 - 0.5 * x2 + (x2 * x2) / 24.0, torch.cos(0.5 * phi_safe))
        half_sinc = torch.where(
            small,
            0.5 * (1.0 - x2 / 6.0 + (x2 * x2) / 120.0),
            torch.sin(0.5 * phi_safe) / phi_safe,
        )
        return c, half_sinc

    def _quat_exp_torch(omega):
        """光滑 SU(2) 指数映射四元数：exp(-i ω·σ/2) 的单位四元数 (G,4)。"""
        c, half_sinc = _sinc_half_cos_torch(omega)
        return torch.cat([c[:, None], -half_sinc[:, None] * omega], dim=-1)

    def _su2_exp_torch(omega):
        """光滑 SU(2) 指数映射矩阵：exp(-i ω·σ/2) 的批量 (G,2,2) 复矩阵。"""
        c, half_sinc = _sinc_half_cos_torch(omega)
        cdtype = torch.complex128 if omega.dtype == torch.float64 else torch.complex64
        eye = torch.eye(2, dtype=cdtype, device=omega.device).expand(omega.shape[0], 2, 2)
        wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
        w_sig = torch.stack([
            torch.stack([wz, wx - 1j * wy], dim=-1),
            torch.stack([wx + 1j * wy, -wz], dim=-1),
        ], dim=-2).to(cdtype)
        return c[:, None, None].to(cdtype) * eye - 1j * half_sinc[:, None, None].to(cdtype) * w_sig

    def _quat_torch(axis, theta):
        """U = cos(θ/2) I − i sin(θ/2)(n̂·σ) 的四元数 (G,4)（零轴返回单位四元数）。"""
        return _quat_exp_torch(theta[:, None] * _axis_to_unit_torch(axis))

    def _quat_apply_torch(q, z):
        """四元数作用在复 2-旋量 (…,G,2) 上。"""
        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        z1, z2 = z[..., 0], z[..., 1]
        return torch.stack([(q0 + 1j * q3) * z1 + (q2 + 1j * q1) * z2,
                            (-q2 + 1j * q1) * z1 + (q0 - 1j * q3) * z2], dim=-1)

    def _quat_conj_torch(q):
        return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

    def _su2_torch(axis, theta):
        """axis: (G,3) real tensor，theta: (G,) → 2×2 复数矩阵的批量 (G,2,2)（零轴返回 I₂）。"""
        return _su2_exp_torch(theta[:, None] * _axis_to_unit_torch(axis))

    def _apply_gauge_torch(pl, pr, omega_L, omega_R, quaternion: bool, dtype):
        """对 (pl, pr) 施加手征规范转动 U_L(ω_L) ⊕ U_R†(ω_R)。"""
        if quaternion:
            qL = _quat_exp_torch(omega_L)
            qR = _quat_exp_torch(omega_R)
            return _quat_apply_torch(qL, pl), _quat_apply_torch(_quat_conj_torch(qR), pr)
        U_L = _su2_exp_torch(omega_L).to(dtype)
        U_R = _su2_exp_torch(omega_R).to(dtype)
        return (
            torch.einsum("...gi,gji->...gj", pl, U_L),
            torch.einsum("...gi,gij->...gj", pr, U_R.conj()),
        )

    class SpinChiralityOperator(nn.Module):
        """Dirac/Weyl 演化算子：手性规范 × Larmor × 质量 × 吸收。

        参数（每组 G 个，均可学习）：
            theta_L, axis_L(3)   SU(2)_L 转角/率与转轴
            theta_R, axis_R(3)   SU(2)_R
            B(3), mu             Larmor 磁场与磁矩
            mass                 质量
            gamma                吸收系数（softplus 保证 ≥ 0）
        """

        def __init__(self, config: SpinChiralityConfig, dtype=torch.complex128, device=None) -> None:
            super().__init__()
            if dtype not in (torch.complex64, torch.complex128):
                raise TypeError(f"dtype 必须为 torch.complex64 或 torch.complex128，当前 {dtype!r}")
            self.config = config
            G = config.n_groups
            real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
            self.dtype = dtype

            def param(*shape, value=0.0):
                return nn.Parameter(torch.full(shape, value, dtype=real_dtype, device=device))

            self.theta_L = param(G, value=0.3)
            self.axis_L = param(G, 3, value=0.0)
            with torch.no_grad():
                self.axis_L[:, 2] = 1.0
            self.theta_R = param(G, value=-0.2)
            self.axis_R = param(G, 3, value=0.0)
            with torch.no_grad():
                self.axis_R[:, 2] = 1.0
            self.B = param(G, 3, value=0.0)
            with torch.no_grad():
                self.B[:, 2] = 1.0
            self.mu = param(G, value=1.0)
            self.mass = param(G, value=0.1)
            self.gamma = param(G, value=-6.0)  # softplus(-6) ≈ 2.5e-3
            self.gamma.requires_grad_(config.absorption)

        def _gamma_eff(self):
            return torch.nn.functional.softplus(self.gamma)

        def forward(self, x: torch.Tensor, overrides: dict | None = None) -> torch.Tensor:
            if not x.is_complex():
                raise TypeError("输入必须是复数张量（ℂ^{B×L×4G}）")
            if x.dtype not in (torch.complex64, torch.complex128):
                raise TypeError(f"仅支持 complex64 / complex128，当前 {x.dtype}")
            G = self.config.n_groups
            if x.shape[-1] != 4 * G:
                raise ValueError(f"输入最后一维应为 4G={4 * G}，当前 {x.shape[-1]}")
            dtype = x.dtype
            real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
            xg = x.reshape(*x.shape[:-1], G, 4)
            pl, pr = xg[..., 0:2], xg[..., 2:4]          # (...,G,2)
            p = {} if overrides is None else overrides
            theta_L = p.get("theta_L", self.theta_L).to(real_dtype)
            theta_R = p.get("theta_R", self.theta_R).to(real_dtype)
            axis_L = p.get("axis_L", self.axis_L).to(real_dtype)
            axis_R = p.get("axis_R", self.axis_R).to(real_dtype)
            B = p.get("B", self.B).to(real_dtype)
            mu = p.get("mu", self.mu).to(real_dtype)
            mass = p.get("mass", self.mass).to(real_dtype)
            gamma = self.gamma if "gamma" not in p else p["gamma"]

            mdt2 = mass * self.config.dt / 2
            c2 = torch.cos(mdt2).to(dtype)[:, None]
            s2 = torch.sin(mdt2).to(dtype)[:, None]
            pl, pr = c2 * pl - 1j * s2 * pr, c2 * pr - 1j * s2 * pl   # 半质量 kick

            scale_g = self.config.dt if self.config.gauge_mode == "generator" else 1.0
            frac_g = (0.5 * scale_g) if self.config.splitting_order == 2 else scale_g
            omega_L = (theta_L * frac_g)[:, None] * _axis_to_unit_torch(axis_L)
            omega_R = (theta_R * frac_g)[:, None] * _axis_to_unit_torch(axis_R)

            pl, pr = _apply_gauge_torch(pl, pr, omega_L, omega_R, self.config.quaternion, dtype)

            omega_B = (-mu * self.config.dt)[:, None] * B
            if self.config.quaternion:
                qB = _quat_exp_torch(omega_B)
                pl = _quat_apply_torch(qB, pl)
                pr = _quat_apply_torch(qB, pr)
            else:
                U_B = _su2_exp_torch(omega_B).to(dtype)
                pl = torch.einsum("...gi,gji->...gj", pl, U_B)
                pr = torch.einsum("...gi,gji->...gj", pr, U_B)

            if self.config.splitting_order == 2:
                pl, pr = _apply_gauge_torch(pl, pr, omega_L, omega_R, self.config.quaternion, dtype)

            nl = c2 * pl - 1j * s2 * pr   # 后半步质量 kick
            nr = c2 * pr - 1j * s2 * pl

            if self.config.absorption:
                att = torch.exp(-torch.nn.functional.softplus(gamma).to(real_dtype) * self.config.dt).to(dtype)[:, None]
                nl, nr = nl * att, nr * att

            y = torch.cat([nl, nr], dim=-1).reshape(*x.shape[:-1], 4 * G)
            return y

        def forward_sequence(self, u: torch.Tensor, coupling: float = 1.0,
                             M_seq: torch.Tensor | None = None,
                             analytic: bool = False,
                             overrides: dict | None = None) -> torch.Tensor:
            """沿 L 做线性递推演化 s_{n+1} = M s_n + c u_n（支持静态 M 与时变 M_seq）。"""
            if not u.is_complex():
                raise TypeError("输入必须是复数张量（ℂ^{B×L×4G}）")
            if u.dtype not in (torch.complex64, torch.complex128):
                raise TypeError(f"仅支持 complex64 / complex128，当前 {u.dtype}")
            real_dtype = torch.float64 if u.dtype == torch.complex128 else torch.float32
            M = propagator_torch(self, dtype=u.dtype, overrides=overrides) if M_seq is None else M_seq.to(dtype=u.dtype, device=u.device)
            c_t = _prepare_coupling_tensor(coupling, real_dtype, u.device)
            fn = AnalyticSequenceFunction if analytic else SequenceFunction
            return fn.apply(u, M, c_t)

        # ----- 物理量接口 -----------------------------------------------------
        def axial_charge(self, x: torch.Tensor) -> torch.Tensor:
            """Q5 = ∫ ψ†γ⁵ψ（逐样本）。"""
            xg = x.reshape(*x.shape[:-1], -1, 4)
            return (xg.conj() * (xg @ torch.diag(torch.tensor(
                [-1, -1, 1, 1], dtype=x.dtype, device=x.device)))).sum(dim=(-1, -2)).real

        def spin_expectation(self, x: torch.Tensor) -> torch.Tensor:
            """⟨Σ⟩ = ψ† diag(σ/2, σ/2) ψ（逐样本，3 分量）。"""
            xg = x.reshape(*x.shape[:-1], -1, 4)
            pl, pr = xg[..., 0:2], xg[..., 2:4]
            out = []
            sig = [
                torch.tensor([[0, 1], [1, 0]], dtype=x.dtype, device=x.device),
                torch.tensor([[0, -1j], [1j, 0]], dtype=x.dtype, device=x.device),
                torch.tensor([[1, 0], [0, -1]], dtype=x.dtype, device=x.device),
            ]
            for S in sig:
                v = (pl.conj() @ S * pl).sum(dim=(-1, -2)) + (pr.conj() @ S * pr).sum(dim=(-1, -2))
                out.append(0.5 * v.real)
            return torch.stack(out, dim=-1)

    class RealSpinChiralityOperator(nn.Module):
        """实数等变包装算子：将 ℝ^{...×D} 同构映入复数 Dirac 旋量并调用 ``SpinChiralityOperator``。

        设计目的：保持底层 ``SpinChiralityOperator`` 严格复数输入门禁，同时为主流实值网络提供
        零投影损失、保持梯度的实数接口，并在 ``"chiral4"`` / ``"su2_quat4"`` 上支持闭式 Procrustes 拟合。

        三种表示（由 ``representation`` 指定）：
        - ``"dirac8"`` (D=8G)：ℂ^{4G} ≅ ℝ^{8G} 等距全息双射 (Re Ψ, Im Ψ)，保留全部 13G 参数。
        - ``"chiral4"`` (D=4G)：Cartan S_z=+1/2 手性子空间 (L, 0, R, 0)，冻结 axis=e_z、B=0、μ；
          初始 ``mass=0`` 位于无质量对角相位子流形（仍保留梯度可微，可学得 L↔R 质量混合；
          ``fit_procrustes`` 则直接求 m=0 闭式最优解）。
        - ``"su2_quat4"`` (D=4G)：ℂ^2 ≅ ℝ^4 四元数表示 (z0, z1, 0, 0)，冻结 mass=0、θ_R=0。
        """

        def __init__(
            self,
            config: SpinChiralityConfig,
            representation: str = "dirac8",
            dtype=torch.float32,
            device=None,
        ) -> None:
            super().__init__()
            if representation not in _VALID_REAL_REPS:
                raise ValueError(
                    f"representation 必须为 'dirac8'、'chiral4' 或 'su2_quat4'，当前 {representation!r}"
                )
            if dtype not in (torch.float32, torch.float64):
                raise TypeError(f"dtype 必须为 torch.float32 或 torch.float64，当前 {dtype!r}")
            if representation == "dirac8":
                if config.dim % 8 != 0:
                    raise ValueError(
                        f"representation='dirac8' 要求 config.dim 为 8 的倍数，当前 {config.dim}"
                    )
                complex_dim = config.dim // 2
            else:
                complex_dim = config.dim

            inner_cfg = SpinChiralityConfig(
                dim=complex_dim,
                dt=config.dt,
                absorption=config.absorption,
                quaternion=config.quaternion,
                gauge_mode=config.gauge_mode,
                splitting_order=config.splitting_order,
            )
            complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
            self.representation = representation
            self.config = _RealSpinChiralityConfig(config, inner_cfg.n_groups, representation)
            self.inner = SpinChiralityOperator(inner_cfg, dtype=complex_dtype, device=device)

            if representation == "chiral4":
                with torch.no_grad():
                    self.inner.axis_L.zero_()
                    self.inner.axis_L[:, 2] = 1.0
                    self.inner.axis_R.zero_()
                    self.inner.axis_R[:, 2] = 1.0
                    self.inner.B.zero_()
                    self.inner.mass.zero_()
                self.inner.axis_L.requires_grad_(False)
                self.inner.axis_R.requires_grad_(False)
                self.inner.B.requires_grad_(False)
                self.inner.mu.requires_grad_(False)
            elif representation == "su2_quat4":
                with torch.no_grad():
                    self.inner.theta_R.zero_()
                    self.inner.axis_R.zero_()
                    self.inner.axis_R[:, 2] = 1.0
                    self.inner.mass.zero_()
                self.inner.theta_R.requires_grad_(False)
                self.inner.axis_R.requires_grad_(False)
                self.inner.mass.requires_grad_(False)

        @property
        def dtype(self):
            return self.inner.theta_L.dtype

        @property
        def complex_dtype(self):
            return torch.complex128 if self.inner.theta_L.dtype == torch.float64 else torch.complex64

        @property
        def n_groups(self) -> int:
            return self.inner.config.n_groups

        @property
        def theta_L(self):
            return self.inner.theta_L

        @property
        def axis_L(self):
            return self.inner.axis_L

        @property
        def theta_R(self):
            return self.inner.theta_R

        @property
        def axis_R(self):
            return self.inner.axis_R

        @property
        def B(self):
            return self.inner.B

        @property
        def mu(self):
            return self.inner.mu

        @property
        def mass(self):
            return self.inner.mass

        @property
        def gamma(self):
            return self.inner.gamma

        def _pack(self, x: torch.Tensor) -> torch.Tensor:
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"输入必须为 torch.Tensor，当前 {type(x).__name__}")
            if x.is_complex():
                raise TypeError(
                    "RealSpinChiralityOperator 仅接受实数张量；复数旋量请直接使用 SpinChiralityOperator"
                )
            if x.dtype not in (torch.float32, torch.float64):
                raise TypeError(f"仅支持 float32 / float64 实数张量，当前 {x.dtype}")
            if x.ndim < 1 or x.shape[-1] != self.config.dim:
                raise ValueError(f"输入最后一维应为 {self.config.dim}，当前 {tuple(x.shape)}")
            G = self.n_groups
            batch = x.shape[:-1]
            if self.representation == "dirac8":
                v = x.reshape(*batch, G, 2, 4)
                return torch.complex(v[..., 0, :], v[..., 1, :]).reshape(*batch, 4 * G)
            xg = x.reshape(*batch, G, 4)
            z0 = torch.zeros_like(xg[..., 0])
            if self.representation == "chiral4":
                re = torch.stack([xg[..., 0], z0, xg[..., 2], z0], dim=-1)
                im = torch.stack([xg[..., 1], z0, xg[..., 3], z0], dim=-1)
            else:  # "su2_quat4"
                re = torch.stack([xg[..., 0], xg[..., 2], z0, z0], dim=-1)
                im = torch.stack([xg[..., 1], xg[..., 3], z0, z0], dim=-1)
            return torch.complex(re, im).reshape(*batch, 4 * G)

        def _unpack(self, yc: torch.Tensor) -> torch.Tensor:
            G = self.n_groups
            batch = yc.shape[:-1]
            yg = yc.reshape(*batch, G, 4)
            if self.representation == "dirac8":
                return torch.stack([yg.real, yg.imag], dim=-2).reshape(*batch, 8 * G)
            if self.representation == "chiral4":
                return torch.stack(
                    [yg[..., 0].real, yg[..., 0].imag, yg[..., 2].real, yg[..., 2].imag], dim=-1
                ).reshape(*batch, 4 * G)
            return torch.stack(
                [yg[..., 0].real, yg[..., 0].imag, yg[..., 1].real, yg[..., 1].imag], dim=-1
            ).reshape(*batch, 4 * G)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._unpack(self.inner(self._pack(x), overrides=self._effective_params()))

        def forward_sequence(
            self,
            u: torch.Tensor,
            coupling: float = 1.0,
            M_seq: torch.Tensor | None = None,
            analytic: bool = False,
        ) -> torch.Tensor:
            """实数张量沿 L 维线性递推演化（复用底层复数扫描与解析伴随）。"""
            uc = self._pack(u)
            yc = self.inner.forward_sequence(
                uc, coupling=coupling, M_seq=M_seq, analytic=analytic, overrides=self._effective_params()
            )
            return self._unpack(yc)

        def _effective_params(self) -> dict | None:
            if self.representation == "chiral4":
                axis = torch.zeros_like(self.inner.axis_L)
                axis[:, 2] = 1.0
                return {"axis_L": axis, "axis_R": axis, "B": torch.zeros_like(self.inner.B)}
            if self.representation == "su2_quat4":
                return {
                    "mass": torch.zeros_like(self.inner.mass),
                    "theta_R": torch.zeros_like(self.inner.theta_R),
                }
            return None

        def fit_procrustes(self, x: torch.Tensor, y: torch.Tensor, update: bool = True) -> dict:
            """拟合当前实数表示并可选写回参数。"""
            if self.representation == "dirac8":
                report = fit_dirac_procrustes(
                    x, y, self.config.dt, self.config.gauge_mode,
                    absorption=self.config.absorption, splitting_order=self.config.splitting_order,
                )
                if len(report["scale"]) != self.n_groups:
                    raise ValueError("dirac8 样本组数与算子不匹配")
                if update:
                    with torch.no_grad():
                        for key in ("theta_L", "axis_L", "theta_R", "axis_R", "mass", "B", "mu", "gamma"):
                            dest = getattr(self.inner, key)
                            value = report[key]
                            if key in ("axis_L", "axis_R", "B"):
                                value = value.T
                            if key == "gamma":
                                value = _inv_softplus_np(value)
                            dest.copy_(torch.as_tensor(value, device=dest.device, dtype=dest.dtype))
                return report
            G = self.n_groups
            dt = self.config.dt
            factor = dt if self.config.gauge_mode == "generator" else 1.0
            param_dtype = self.inner.theta_L.dtype
            dev = self.inner.theta_L.device

            if self.representation == "chiral4":
                res = fit_chiral_procrustes(x, y, dt=dt)
                report = dict(res)
                report["theta_L"] = res["theta_L"] / factor
                report["theta_R"] = res["theta_R"] / factor
                if update:
                    with torch.no_grad():
                        self.inner.theta_L.copy_(torch.as_tensor(report["theta_L"], dtype=param_dtype, device=dev))
                        self.inner.theta_R.copy_(torch.as_tensor(report["theta_R"], dtype=param_dtype, device=dev))
                        self.inner.mass.zero_()
                        self.inner.B.zero_()
                        if self.config.absorption:
                            g_eff = np.maximum(0.0, -np.log(np.clip(res["scale"], _SCALE_CLIP_MIN, 1.0)) / dt)
                            g_raw = _inv_softplus_np(g_eff)
                            self.inner.gamma.copy_(torch.as_tensor(g_raw, dtype=param_dtype, device=dev))
                return report

            omega, scale, U = fit_su2_procrustes(x, y)
            omega_g = np.asarray(omega, dtype=np.float64).reshape(G, 3)
            scale_g = np.asarray(scale, dtype=np.float64).reshape(G)
            if update:
                norms = np.linalg.norm(omega_g, axis=-1)
                axes = np.where(
                    norms[:, None] > 1e-15,
                    omega_g / np.maximum(norms[:, None], 1e-30),
                    np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
                )
                with torch.no_grad():
                    self.inner.theta_L.copy_(torch.as_tensor(norms / factor, dtype=param_dtype, device=dev))
                    self.inner.axis_L.copy_(torch.as_tensor(axes, dtype=param_dtype, device=dev))
                    self.inner.B.zero_()
                    self.inner.mass.zero_()
                    self.inner.theta_R.zero_()
                    if self.config.absorption:
                        g_eff = np.maximum(0.0, -np.log(np.clip(scale_g, _SCALE_CLIP_MIN, 1.0)) / dt)
                        g_raw = _inv_softplus_np(g_eff)
                        self.inner.gamma.copy_(torch.as_tensor(g_raw, dtype=param_dtype, device=dev))
            return {"omega": omega, "scale": scale, "U": U}

else:  # pragma: no cover
    class SpinChiralityOperator:
        def __init__(self, *args, **kwargs):
            raise ImportError("实例化 SpinChiralityOperator 需要 PyTorch")

    class RealSpinChiralityOperator:
        def __init__(self, *args, **kwargs):
            raise ImportError("实例化 RealSpinChiralityOperator 需要 PyTorch")



# ==============================================================================
# 2. 单粒子 QFT 代数辅助原语
# ==============================================================================
ALPHA = [GAMMA[0] @ GAMMA[i] for i in range(1, 4)]        # α_i = γ⁰γⁱ（β = γ⁰ 见上）


def su2_generator(n_hat: np.ndarray) -> np.ndarray:
    """(i/2) n·σ —— 反厄米无迹 SU(2) 生成元：exp(−θ·su2_generator(n̂)) = su2(n̂, θ)。"""
    n = np.asarray(n_hat, dtype=float)
    return 0.5j * sum(n[i] * SIG[i] for i in range(3))


def larmor_unitary(B: np.ndarray, mu: float, t: float) -> np.ndarray:
    """U(t) = exp(−i H t)，H = −μ B·σ/2 ⇒ U(t) = su2_exp(−μ t B)（B=0 光滑返回 I₂）。"""
    return su2_exp(-float(mu) * float(t) * np.asarray(B, dtype=float))


def spin_expectation_numpy(psi: np.ndarray) -> np.ndarray:
    """⟨σ⟩（未除 2）：三分量实向量；torch 版 SpinChiralityOperator.spin_expectation 是 ⟨Σ⟩=⟨σ⟩/2。"""
    return np.array([float(np.real(psi.conj() @ SIG[i] @ psi)) for i in range(3)])


def dirac_hamiltonian(p: np.ndarray, m: float) -> np.ndarray:
    """H = α·p + βm（Weyl 表象）的 4×4 单粒子 Dirac 哈密顿量。"""
    return sum(ALPHA[i] * p[i] for i in range(3)) + BETA * m



# ==============================================================================
# 3. 序列传播：沿 L 的旋量递推 s_{n+1} = M s_n + c u_n
# ==============================================================================
def _basis_columns(n: int):
    return np.eye(n, dtype=complex)


def propagator_numpy(params, dt: float, absorption: bool = True, n_groups: int = 1,
                     gauge_mode: str = "protocol", splitting_order: int | None = None):
    """用基矢探测从一步物理中提取 4×4 传播子 M（块对角，跨组为零）。"""
    D = 4 * n_groups
    M = np.zeros((n_groups, 4, 4), dtype=complex)
    for g in range(n_groups):
        for k in range(4):
            x = np.zeros((1, 1, D), dtype=complex)
            x[0, 0, 4 * g + k] = 1.0
            y = spin_chirality_numpy_forward(
                x, params, dt, absorption=absorption,
                gauge_mode=gauge_mode, splitting_order=splitting_order,
            ).reshape(D)
            M[g][:, k] = y[4 * g:4 * g + 4]
    return M


def propagator_sequence_numpy(params_seq, dt: float, absorption: bool = True, n_groups: int = 1,
                              gauge_mode: str = "generator", splitting_order: int | None = None):
    """构造含时外场下的每步 4×4 传播子序列 M_seq，形状 (L, G, 4, 4)。

    params_seq 可为长度为 L 的参数字典列表，或含前置时间维 L 的参数字典
    （theta_L/R 形状 (L,G) 或 (L,)，axis_L/R/B 在 G>1 时为 (L,3,G)、G=1 时可为 (L,3)）。
    """
    if isinstance(params_seq, dict):
        parsed: Dict[str, Tuple[np.ndarray, bool]] = {}
        time_lengths: List[int] = []
        for key, value in params_seq.items():
            arr = np.asarray(value, dtype=float)
            if key in ("theta_L", "theta_R", "mu", "mass", "gamma"):
                if arr.ndim == 0:
                    is_time_varying = False
                elif n_groups == 1:
                    is_time_varying = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)
                else:
                    is_time_varying = arr.ndim == 2 and arr.shape[1] == n_groups
                    if arr.ndim == 1 and arr.shape[0] != n_groups:
                        raise ValueError(
                            f"{key} has ambiguous shape {arr.shape} for n_groups={n_groups}; "
                            "use (L, G) for time-varying values or (G,) for static values"
                        )
            elif key in ("axis_L", "axis_R", "B"):
                if n_groups == 1:
                    is_time_varying = (
                        (arr.ndim == 2 and arr.shape[1] == 3)
                        or (arr.ndim == 3 and arr.shape[1:] == (3, 1))
                    )
                else:
                    is_time_varying = arr.ndim == 3 and arr.shape[1:] == (3, n_groups)
            else:
                is_time_varying = False
            parsed[key] = (arr, is_time_varying)
            if is_time_varying:
                time_lengths.append(int(arr.shape[0]))

        if not time_lengths:
            raise ValueError(
                "params_seq dict must contain at least one time-varying parameter; "
                "use a list of per-step dicts for an explicit sequence"
            )
        L = time_lengths[0]
        if any(length != L for length in time_lengths):
            raise ValueError(f"Time-varying parameter lengths must match, got {time_lengths}")
        step_dicts = [
            {key: (arr[n] if is_tv else arr) for key, (arr, is_tv) in parsed.items()}
            for n in range(L)
        ]
    else:
        step_dicts = list(params_seq)
        L = len(step_dicts)
    M_seq = np.empty((L, n_groups, 4, 4), dtype=complex)
    for n, p_n in enumerate(step_dicts):
        M_seq[n] = propagator_numpy(
            p_n, dt, absorption=absorption, n_groups=n_groups,
            gauge_mode=gauge_mode, splitting_order=splitting_order,
        )
    return M_seq


def sequence_numpy_forward(u, M, coupling: float):
    """黄金对照：序贯递推 s_{n+1} = M_n s_n + c u_n，支持静态 M(G,4,4) 与时变 M(L,G,4,4)。"""
    B, L, D = u.shape
    G = D // 4
    s = np.zeros((B, G, 4), dtype=complex)
    out = np.empty((B, L, D), dtype=complex)
    tv = M.ndim == 4
    for n in range(L):
        Mn = M[n] if tv else M
        s = np.einsum("gij,bgj->bgi", Mn, s) + coupling * u[:, n].reshape(B, G, 4)
        out[:, n] = s.reshape(B, D)
    return out


def sequence_scan_numpy(u, M, coupling: float):
    """结合律前缀扫描（Hillis–Steele），O(log L) 深度；同时支持静态与时变 M。"""
    B, L, D = u.shape
    G = D // 4
    if M.ndim == 3:
        Ms = np.tile(M[None, None], (B, L, 1, 1, 1)).astype(complex)
    elif M.ndim == 4:
        Ms = np.tile(M[None], (B, 1, 1, 1, 1)).astype(complex)
    else:
        raise ValueError(f"M 维度必须为 3 (G,4,4) 或 4 (L,G,4,4)，当前 {M.ndim}")
    bs = (coupling * u).reshape(B, L, G, 4).astype(complex)
    step = 1
    while step < L:
        idx = np.arange(step, L)
        prev = idx - step
        b_new = bs.copy()
        M_new = Ms.copy()
        b_new[:, idx] = np.einsum("blgij,blgj->blgi", Ms[:, idx], bs[:, prev]) + bs[:, idx]
        M_new[:, idx] = np.einsum("blgij,blgjk->blgik", Ms[:, idx], Ms[:, prev])
        bs, Ms = b_new, M_new
        step *= 2
    return bs.reshape(B, L, D)


if HAS_TORCH:

    def _prepare_coupling_tensor(
        coupling,
        real_dtype: torch.dtype,
        device: torch.device,
        *,
        allow_complex: bool = True,
    ) -> torch.Tensor:
        if isinstance(coupling, torch.Tensor):
            if coupling.dtype == torch.bool:
                raise TypeError("coupling tensor must be numeric, not bool")
            if coupling.numel() != 1:
                raise ValueError(
                    f"coupling must be a scalar tensor (numel == 1), got shape {tuple(coupling.shape)}"
                )
            if coupling.is_complex() and not allow_complex:
                raise TypeError("AnalyticSequenceFunction only supports real coupling tensors")
            if coupling.is_floating_point() or coupling.is_complex():
                return coupling if coupling.device == device else coupling.to(device=device)
            return coupling.to(dtype=real_dtype, device=device)
        if isinstance(coupling, bool):
            raise TypeError("coupling must be a real scalar or tensor, not bool")
        return torch.full((), float(coupling), dtype=real_dtype, device=device)

    def _validate_sequence_shapes(u: torch.Tensor, M: torch.Tensor) -> None:
        if u.ndim != 3:
            raise ValueError(f"u must have shape (B, L, 4G), got {tuple(u.shape)}")
        B, L, D = u.shape
        if L <= 0:
            raise ValueError(f"Sequence length must be positive, got {L}")
        if D <= 0 or D % 4 != 0:
            raise ValueError(f"u feature dimension must be a positive multiple of 4, got {D}")
        G = D // 4
        if M.ndim == 3:
            if tuple(M.shape) != (G, 4, 4):
                raise ValueError(f"Static M must have shape {(G, 4, 4)}, got {tuple(M.shape)}")
        elif M.ndim == 4:
            if tuple(M.shape) != (L, G, 4, 4):
                raise ValueError(
                    f"Time-varying M must have shape {(L, G, 4, 4)}, got {tuple(M.shape)}"
                )
        else:
            raise ValueError(f"M must have 3 or 4 dimensions, got {M.ndim}")

    def propagator_torch(op: "SpinChiralityOperator", dtype=None, overrides: dict | None = None):
        """从 torch 算子提取传播子 M（可微，(G,4,4) 满足 y = M @ x）。"""
        G = op.config.n_groups
        dt = dtype or (torch.complex128 if op.theta_L.dtype == torch.float64 else torch.complex64)
        eye4 = torch.eye(4, dtype=dt, device=op.theta_L.device)
        # 仅用 4 个批次并行探测所有 G 组的标准基矢：显存 O(G) 而非 O(G^2)
        x = eye4.unsqueeze(1).repeat(1, 1, G)
        y = op(x, overrides=overrides)
        # y[col, 0, 4g+row] = M[g][row, col]，重排对齐 M[g, row, col]
        return y.squeeze(1).reshape(4, G, 4).permute(1, 2, 0).contiguous()

    def sequence_scan_torch(u, M, coupling):
        """结合律前缀扫描（torch，可微），支持静态 M(G,4,4) 与时变 M(L,G,4,4)。"""
        _validate_sequence_shapes(u, M)
        B, L, D = u.shape
        G = D // 4
        if M.ndim == 3:
            Ms = M[None, None].expand(B, L, G, 4, 4).clone()
        elif M.ndim == 4:
            Ms = M[None].expand(B, L, G, 4, 4).clone()
        else:
            raise ValueError(f"M 维度必须为 3 或 4，当前 {M.ndim}")
        bs = (coupling * u).reshape(B, L, G, 4)
        step = 1
        while step < L:
            idx = torch.arange(step, L, device=u.device)
            prev = idx - step
            b_new = bs.clone()
            M_new = Ms.clone()
            b_new[:, idx] = torch.einsum("blgij,blgj->blgi", Ms[:, idx], bs[:, prev]) + bs[:, idx]
            M_new[:, idx] = torch.einsum("blgij,blgjk->blgik", Ms[:, idx], Ms[:, prev])
            bs, Ms = b_new, M_new
            step *= 2
        return bs.reshape(B, L, D)

    def sequence_sequential_torch(u, M, coupling):
        """序贯递推（torch，可微），支持静态与时变 M。"""
        _validate_sequence_shapes(u, M)
        B, L, D = u.shape
        G = D // 4
        tv = M.ndim == 4
        s = torch.zeros(B, G, 4, dtype=u.dtype, device=u.device)
        out = []
        for n in range(L):
            Mn = M[n] if tv else M
            s = torch.einsum("gij,bgj->bgi", Mn, s) + coupling * u[:, n].reshape(B, G, 4)
            out.append(s.reshape(B, D))
        return torch.stack(out, dim=1)


    class SequenceFunction(torch.autograd.Function):
        """序列传播的自定义反向：前向不保留 O(L·D) 激活，反向按序贯重计算求梯度。"""

        @staticmethod
        def forward(ctx, u, M, coupling):
            real_dtype = torch.float64 if u.dtype == torch.complex128 else torch.float32
            c_t = _prepare_coupling_tensor(coupling, real_dtype, u.device)
            with torch.no_grad():
                y = sequence_scan_torch(u, M, c_t)
            ctx.save_for_backward(u, M, c_t)
            return y

        @staticmethod
        def backward(ctx, grad_out):
            u, M, coupling = ctx.saved_tensors
            if not any(ctx.needs_input_grad):
                return None, None, None
            need_u, need_M, need_c = ctx.needs_input_grad
            if need_c and not (coupling.is_floating_point() or coupling.is_complex()):
                need_c = False
            with torch.enable_grad():
                u_ = u.detach().requires_grad_(need_u)
                M_ = M.detach().requires_grad_(need_M)
                c_ = coupling.detach().requires_grad_(need_c)
                y = sequence_sequential_torch(u_, M_, c_)
                loss = (grad_out.conj() * y).real.sum()
                targets = []
                if need_u:
                    targets.append(u_)
                if need_M:
                    targets.append(M_)
                if need_c:
                    targets.append(c_)
                grads = torch.autograd.grad(loss, targets)
            it = iter(grads)
            gu = next(it) if need_u else None
            gM = next(it) if need_M else None
            gc = next(it) if need_c else None
            return gu, gM, gc




# ==============================================================================
# 4. Triton 融合序列核与解析伴随
# ==============================================================================
if HAS_TORCH:

    def _c2r_mat(M):
        A, B = M.real, M.imag  # dtype 跟随 M
        return torch.cat([torch.cat([A, -B], dim=-1), torch.cat([B, A], dim=-1)], dim=-2)

    def _c2r_vec(u):
        B, L, D = u.shape
        G = D // 4
        v = u.reshape(B, L, G, 4)
        return torch.cat([v.real, v.imag], dim=-1).reshape(B, L, 8 * G).contiguous()

    def _r2c_vec(r):
        B, L, D = r.shape
        G = D // 8
        v = r.reshape(B, L, G, 8)
        return torch.complex(v[..., :4].contiguous(), v[..., 4:].contiguous()).reshape(B, L, 4 * G)



if HAS_TORCH and HAS_TRITON:
    @triton.jit
    def _seq_bwd_kernel(GO, U, Y, M, C, DU, DM, DC, L, G, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK)
        m = tl.load(M + g * BLOCK * BLOCK + offs[:, None] * BLOCK + offs[None, :])
        c = tl.load(C)
        base = (b * L) * (BLOCK * G) + g * BLOCK
        lam = tl.zeros((BLOCK,), dtype=GO.dtype.element_ty)
        dm_acc = tl.zeros((BLOCK, BLOCK), dtype=M.dtype.element_ty)
        dc_acc = tl.zeros((BLOCK,), dtype=GO.dtype.element_ty)
        for n in range(L - 1, -1, -1):
            gt = tl.load(GO + base + n * (BLOCK * G) + offs)
            lam = gt + tl.sum(m * lam[:, None], axis=0)
            s_prev = tl.zeros((BLOCK,), dtype=Y.dtype.element_ty)
            if n > 0:
                s_prev = tl.load(Y + base + (n - 1) * (BLOCK * G) + offs)
            dm_acc += lam[:, None] * s_prev[None, :]
            u = tl.load(U + base + n * (BLOCK * G) + offs)
            dc_acc += lam * u
            tl.store(DU + base + n * (BLOCK * G) + offs, c * lam)
        tl.store(DM + pid * BLOCK * BLOCK + offs[:, None] * BLOCK + offs[None, :], dm_acc)
        tl.store(DC + pid, tl.sum(dc_acc))


    @triton.jit
    def _seq_fwd_wide(U, Y, M, C, L, G, BLOCK: tl.constexpr, BIG: tl.constexpr):
        """宽加载前向：一个程序处理一个 b 的全部 G 组，每步一次连续 8G 加载。"""
        b = tl.program_id(0)
        gi = tl.arange(0, BIG)
        gm = gi < G
        offs = tl.arange(0, BLOCK)
        m = tl.load(M + gi[:, None, None] * (BLOCK * BLOCK)
                    + offs[None, :, None] * BLOCK + offs[None, None, :],
                    mask=gm[:, None, None], other=0.0)
        c = tl.load(C)
        s = tl.zeros((BIG, BLOCK), dtype=U.dtype.element_ty)
        base = b * L * (BLOCK * G)
        for n in range(0, L):
            u = tl.load(U + base + n * (BLOCK * G) + gi[:, None] * BLOCK + offs[None, :],
                        mask=gm[:, None], other=0.0)
            s = tl.sum(m * s[:, None, :], axis=2) + c * u
            tl.store(Y + base + n * (BLOCK * G) + gi[:, None] * BLOCK + offs[None, :],
                     s, mask=gm[:, None])


    @triton.jit
    def _seq_fwd_wide_tv(U, Y, M, C, L, G, BLOCK: tl.constexpr, BIG: tl.constexpr):
        """宽加载前向（时变 M(L,G,8,8)）。"""
        b = tl.program_id(0)
        gi = tl.arange(0, BIG)
        gm = gi < G
        offs = tl.arange(0, BLOCK)
        c = tl.load(C)
        s = tl.zeros((BIG, BLOCK), dtype=U.dtype.element_ty)
        base = b * L * (BLOCK * G)
        m_stride = G * BLOCK * BLOCK
        for n in range(0, L):
            m = tl.load(M + n * m_stride + gi[:, None, None] * (BLOCK * BLOCK)
                        + offs[None, :, None] * BLOCK + offs[None, None, :],
                        mask=gm[:, None, None], other=0.0)
            u = tl.load(U + base + n * (BLOCK * G) + gi[:, None] * BLOCK + offs[None, :],
                        mask=gm[:, None], other=0.0)
            s = tl.sum(m * s[:, None, :], axis=2) + c * u
            tl.store(Y + base + n * (BLOCK * G) + gi[:, None] * BLOCK + offs[None, :],
                     s, mask=gm[:, None])

    @triton.jit
    def _seq_bwd_tv_kernel(GO, U, Y, M, C, DU, DM, DC, L, G, BLOCK: tl.constexpr):
        """时变传播子 M(L,G,8,8) 融合反向：λ_n = g_n + M_{n+1}ᵀ λ_{n+1}。"""
        pid = tl.program_id(0)
        b = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK)
        c = tl.load(C)
        base = (b * L) * (BLOCK * G) + g * BLOCK
        m_stride = G * BLOCK * BLOCK
        lam = tl.zeros((BLOCK,), dtype=GO.dtype.element_ty)
        dc_acc = tl.zeros((BLOCK,), dtype=GO.dtype.element_ty)
        for n in range(L - 1, -1, -1):
            gt = tl.load(GO + base + n * (BLOCK * G) + offs)
            if n < L - 1:
                m_next = tl.load(M + (n + 1) * m_stride + g * BLOCK * BLOCK
                                 + offs[:, None] * BLOCK + offs[None, :])
                lam = gt + tl.sum(m_next * lam[:, None], axis=0)
            else:
                lam = gt
            s_prev = tl.zeros((BLOCK,), dtype=Y.dtype.element_ty)
            if n > 0:
                s_prev = tl.load(Y + base + (n - 1) * (BLOCK * G) + offs)
            dm_n = lam[:, None] * s_prev[None, :]
            tl.store(DM + (b * L + n) * m_stride + g * BLOCK * BLOCK
                          + offs[:, None] * BLOCK + offs[None, :], dm_n)
            u = tl.load(U + base + n * (BLOCK * G) + offs)
            dc_acc += lam * u
            tl.store(DU + base + n * (BLOCK * G) + offs, c * lam)
        tl.store(DC + pid, tl.sum(dc_acc))

    def sequence_triton_forward(u, M, coupling):
        """Triton 融合前向（fp64，CUDA），支持静态 M(G,4,4) 与时变 M(L,G,4,4)。"""
        _validate_sequence_shapes(u, M)
        Mr = _c2r_mat(M).contiguous()
        ur = _c2r_vec(u)
        B, L, _ = ur.shape
        if M.ndim == 3:
            G, tv = M.shape[0], False
        elif M.ndim == 4:
            G, tv = M.shape[1], True
        else:
            raise ValueError(f"M 维度必须为 3 或 4，当前 {M.ndim}")
        yr = torch.empty_like(ur)
        c_t = _prepare_coupling_tensor(coupling, ur.dtype, u.device, allow_complex=False).to(ur.dtype)
        big = 1
        while big < G:
            big *= 2
        if tv:
            _seq_fwd_wide_tv[(B,)](ur, yr, Mr, c_t, L, G, BLOCK=8, BIG=big)
        else:
            _seq_fwd_wide[(B,)](ur, yr, Mr, c_t, L, G, BLOCK=8, BIG=big)
        return _r2c_vec(yr)

    def sequence_triton_backward(go, u, y, M, coupling):
        """Triton 融合反向（fp64，CUDA）：支持静态/时变 M，返回 (dUr, dMr, dC)。"""
        _validate_sequence_shapes(u, M)
        if tuple(go.shape) != tuple(u.shape) or tuple(y.shape) != tuple(u.shape):
            raise ValueError(
                f"go and y must match u shape {tuple(u.shape)}, got go={tuple(go.shape)}, y={tuple(y.shape)}"
            )
        Mr = _c2r_mat(M).contiguous()
        ur = _c2r_vec(u)
        g_ur = _c2r_vec(go)
        yr = _c2r_vec(y)
        B, L, _ = ur.shape
        if M.ndim == 3:
            G, tv = M.shape[0], False
        elif M.ndim == 4:
            G, tv = M.shape[1], True
        else:
            raise ValueError(f"M 维度必须为 3 或 4，当前 {M.ndim}")
        dur = torch.empty_like(ur)
        dMr = Mr.new_empty((B, *Mr.shape))
        dC = ur.new_empty(B * G)
        c_t = _prepare_coupling_tensor(coupling, ur.dtype, u.device, allow_complex=False).to(ur.dtype)
        if tv:
            _seq_bwd_tv_kernel[(B * G,)](g_ur, ur, yr, Mr, c_t, dur, dMr, dC, L, G, BLOCK=8)
        else:
            _seq_bwd_kernel[(B * G,)](g_ur, ur, yr, Mr, c_t, dur, dMr, dC, L, G, BLOCK=8)
        return dur, dMr.sum(dim=0), dC.sum(dim=0, keepdim=True)


if HAS_TORCH:
    def sequence_adjoint_real(go, u, y, M, c):
        """离散伴随（实表示）：λ_n = g_n + M_{n+1}ᵀ λ_{n+1}，支持静态/时变 M。"""
        if u.ndim != 3:
            raise ValueError(f"u must have shape (B, L, 8G), got {tuple(u.shape)}")
        if tuple(go.shape) != tuple(u.shape) or tuple(y.shape) != tuple(u.shape):
            raise ValueError(
                f"go and y must match u shape {tuple(u.shape)}, got go={tuple(go.shape)}, y={tuple(y.shape)}"
            )
        B, L, D8 = u.shape
        if L <= 0:
            raise ValueError(f"Sequence length must be positive, got {L}")
        if D8 <= 0 or D8 % 8 != 0:
            raise ValueError(f"u feature dimension must be a positive multiple of 8, got {D8}")
        G = D8 // 8
        tv = M.ndim == 4
        if M.ndim == 3:
            if tuple(M.shape) != (G, 8, 8):
                raise ValueError(f"Static real M must have shape {(G, 8, 8)}, got {tuple(M.shape)}")
        elif tv:
            if tuple(M.shape) != (L, G, 8, 8):
                raise ValueError(f"Time-varying real M must have shape {(L, G, 8, 8)}, got {tuple(M.shape)}")
        else:
            raise ValueError(f"M must have 3 or 4 dimensions, got {M.ndim}")
        lam = torch.zeros(B, G, 8, dtype=u.dtype, device=u.device)
        dM = torch.zeros_like(M)
        dc = torch.zeros((), dtype=u.dtype, device=u.device)
        dU = torch.empty_like(u)
        zero = torch.zeros(B, G, 8, dtype=u.dtype, device=u.device)
        Mt = M.transpose(-1, -2)
        for n in range(L - 1, -1, -1):
            gn = go[:, n].view(B, G, 8)
            if tv:
                lam = gn + (torch.einsum("gij,bgj->bgi", Mt[n + 1], lam) if n < L - 1 else 0)
            else:
                lam = gn + torch.einsum("gij,bgj->bgi", Mt, lam)
            s_prev = y[:, n - 1].view(B, G, 8) if n > 0 else zero
            dm_n = torch.einsum("bgi,bgj->gij", lam, s_prev)
            if tv:
                dM[n] = dm_n
            else:
                dM = dM + dm_n
            dc = dc + (lam * u[:, n].view(B, G, 8)).sum()
            dU[:, n] = (c * lam).reshape(B, D8)
        return dU, dM, dc

    class AnalyticSequenceFunction(torch.autograd.Function):
        """解析伴随版序列算子：反向为手写 λ 递推，支持静态/时变 M。"""

        @staticmethod
        def forward(ctx, u, M, coupling):
            real_dtype = torch.float64 if u.dtype == torch.complex128 else torch.float32
            c_t = _prepare_coupling_tensor(coupling, real_dtype, u.device, allow_complex=False)
            with torch.no_grad():
                y = sequence_scan_torch(u, M, c_t)
            ctx.save_for_backward(u, M, c_t, y)
            return y

        @staticmethod
        def backward(ctx, grad_out):
            u, M, coupling, y = ctx.saved_tensors
            ur, gur, Mr, yr = _c2r_vec(u), _c2r_vec(grad_out), _c2r_mat(M), _c2r_vec(y)
            c_scalar = coupling.detach().reshape(())
            dUr, dMr, dC = sequence_adjoint_real(gur, ur, yr, Mr, c_scalar)
            dU = _r2c_vec(dUr)
            A = dMr[..., :4, :4] + dMr[..., 4:, 4:]
            Bm = -dMr[..., :4, 4:] + dMr[..., 4:, :4]
            dM = torch.complex(A, Bm).to(M.dtype)
            grad_c = (
                dC.reshape(coupling.shape).to(coupling.dtype)
                if ctx.needs_input_grad[2] and coupling.is_floating_point()
                else None
            )
            return dU.to(u.dtype), dM, grad_c


    def sequence_axial_charge(y):
        """Q5[n] = ‖ψ_R‖² − ‖ψ_L‖²（逐 (b,n)），即 γ⁵ 期望对应的手性荷。"""
        B, L, D = y.shape
        G = D // 4
        v = y.reshape(B, L, G, 4)
        ql = (v[..., 0].abs() ** 2 + v[..., 1].abs() ** 2).sum(dim=-1)
        qr = (v[..., 2].abs() ** 2 + v[..., 3].abs() ** 2).sum(dim=-1)
        return (qr - ql)



# ==============================================================================
# 5. 四元数 SU(2) 与连续规范链接原语
# ==============================================================================
def su2_quat(axis, theta):
    """由 (转轴, 角) 构造单位四元数 q = (cos(θ/2), −sin(θ/2)·n̂)；零轴返回单位元 (1,0,0,0)。"""
    n = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    n = n / norm
    return np.concatenate([[np.cos(theta / 2.0)], -np.sin(theta / 2.0) * n])


def quat_conj(q):
    """四元数共轭 = SU(2) 的厄米共轭 R†。"""
    return np.concatenate([[q[0]], -np.asarray(q[1:])])


def quat_apply(q, z):
    """U z，z 为二分量复旋量 (…,2)。"""
    q = np.asarray(q, dtype=float)
    z = np.asarray(z, dtype=complex)
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    z1, z2 = z[..., 0], z[..., 1]
    return np.stack([(q0 + 1j * q3) * z1 + (q2 + 1j * q1) * z2,
                     (-q2 + 1j * q1) * z1 + (q0 - 1j * q3) * z2], axis=-1)


def quat_mul(qb, qa):
    """四元数乘 qb * qa，对应矩阵 U_a U_b（作用顺序：先 a 后 b）。"""
    qb = np.asarray(qb, dtype=float); qa = np.asarray(qa, dtype=float)
    b0, bv = qb[..., 0], qb[..., 1:]
    a0, av = qa[..., 0], qa[..., 1:]
    return np.concatenate([(b0 * a0 - np.sum(bv * av, axis=-1))[..., None],
                           b0[..., None] * av + a0[..., None] * bv + np.cross(bv, av)], axis=-1)


def gauge_link(field, t: float, dt: float, midpoint: bool = True):
    """由连续场 A(t) 构造一步的手征规范转动，返回 (θ, 单位轴)。

    这是本模块**唯一**与 dt 阶相关的近似：每步用一个 SU(2) 转动代替连续场。
      · 端点法则（midpoint=False）：θ = |A(t)|·dt      ⇒ 全局误差 O(dt)
      · 中点法则（midpoint=True，默认）：θ = |A(t+dt/2)|·dt ⇒ 全局误差 O(dt²)
    实测（转动的场、T=2、dt=0.05）：3.6e-2 → 2.1e-3，改善约 17 倍，见 P24。

    注意：基础静态序列接口假设传播子不随时间变化；含时外场下的序列传播请用
    `propagator_sequence_numpy` 构造 `(L,G,4,4)` 的 `M_seq`，并喂给 `sequence_*`
    或 `SpinChiralityOperator.forward_sequence(..., M_seq=M_seq)`（见 P44）。
    """
    tau = t + 0.5 * dt if midpoint else t
    A = np.asarray(field(tau), dtype=float)
    if A.shape != (3,):
        raise ValueError("field(t) 必须返回长度 3 的实向量")
    nrm = float(np.linalg.norm(A))
    if nrm == 0.0:
        return 0.0, np.array([0.0, 0.0, 1.0])
    return nrm * dt, A / nrm


def gauge_links(field, t0: float, dt: float, n_steps: int, midpoint: bool = True):
    """连续 n_steps 步的链接：返回 (θ 数组, 轴数组 (n_steps,3))，默认中点法则。"""
    thetas = np.empty(n_steps)
    axes = np.empty((n_steps, 3))
    for k in range(n_steps):
        thetas[k], axes[k] = gauge_link(field, t0 + k * dt, dt, midpoint)
    return thetas, axes



# ==============================================================================
# 6. ABJ 记账接口（反常积分形式）
# ==============================================================================
def ff_from_eb(E, B):
    """场强缩并 F^a_{μν}F̃^{aμν}（约定 ε^{0123}=+1，F_{0i}=E_i，F_{ij}=−ε_{ijk}B_k）。

    在该约定下 F_{μν}F̃^{μν} = +4 E·B。
    """
    E = np.asarray(E, dtype=float)
    B = np.asarray(B, dtype=float)
    return 4.0 * float(np.dot(E, B))


def anomaly_axial_charge_step(q5: float, ff: float, g: float, dt: float) -> float:
    """轴向荷的反常变化：ΔQ5 = (g²/16π²)·F^a_{μν}F̃^{aμν}·dt（单味 SU(2)）。

    以 ε^{0123}=+1、F F̃ = +4E·B 计，等价于 ΔQ5 = (g²/4π²)·E·B·dt。
    系数由 P18 的热核（Fujikawa）推导并数值校验（tr[γ5X²]=εFF ⇒ A=εFF/(32π²)=F F̃/(16π²)）；
    单圈三角图的直接数值化尝试见根目录 anomaly_pv_wip.py（该路线走不通，理由见其文件头）。
    """
    return q5 + (g * g / (16.0 * np.pi ** 2)) * ff * dt

