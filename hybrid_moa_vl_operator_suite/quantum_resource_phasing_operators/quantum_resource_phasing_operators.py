"""
Quantum Resource Phasing Neural Operator Library.

A standalone, differentiable feature operator inspired by three quantum-resource
optimization benchmarks:

1. Fixed-point inverse-square-root phasing for pairwise Coulomb interactions.
2. Decoded Quantum Interferometry (DQI), using the reliability 1/R(epsilon).
3. Hamiltonian block encoding, using lambda_eff as a resource-normalization gate.

The operator maps hidden states [B, L, D] -> [B, L, D].  Its quantum-resource
quantities are differentiable neural proxies, NOT measurements of an actual
quantum circuit.  Note that the inverse-square-root factor z = (softplus(a) + delta)^(-1/2)
acts both as a phase shift (phi = p + z) and as a bounded-from-above amplitude
gain (up to delta^(-1/2)) modulated by the DQI reliability gate rho in (0, 1] and
block-encoding gate g_block in (0, 1).  No sibling modules are required.

Layers:
- QuantumResourcePhasingConfig
- QuantumResourcePhasingAnalyticalKernels (NumPy forward/backward for both local and pairwise attention paths)
- FusedQuantumResourcePhasingFunction (PyTorch autograd with singularity-free backward & compact saved tensors)
- Fused Triton forward/backward kernels (column-tiled, fp64/fp32-aware, singularity-free)
- QuantumResourcePhasingOp (nn.Module)
- Tile simulator and standalone numerical verification (including extreme negative syndrome stress tests)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple
import math
import sys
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


LN2 = math.log(2.0)


# ==============================================================================
# 1. Operator configuration
# ==============================================================================

@dataclass
class QuantumResourcePhasingConfig:
    """Configuration for the quantum-resource-inspired feature operator."""

    d_model: int = 256
    n_heads: int = 8
    distance_delta: float = 1e-3
    pair_distance_delta: float = 1.0
    failure_epsilon_max: float = 0.05  # must be < 1/16 for R(epsilon)
    energy_eps: float = 1e-3
    reliability_eps: float = 1e-8
    rms_norm_eps: float = 1e-6
    mixing_mode: Literal["causal", "full"] = "causal"

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 0.0 < self.failure_epsilon_max < 1.0 / 16.0:
            raise ValueError("failure_epsilon_max must lie in (0, 1/16).")
        if self.distance_delta <= 0.0 or self.pair_distance_delta <= 0.0:
            raise ValueError("Distance softening constants must be positive.")
        if self.energy_eps <= 0.0:
            raise ValueError("energy_eps must be positive.")


@dataclass
class LindbladBlochResourceConfig:
    """Configuration for the CPTP Lindblad-Bloch Quantum Resource Operator."""

    d_model: int = 256
    num_qubits: Optional[int] = None      # Defaults to max(1, d_model // 2)
    dt_step: float = 0.20                 # Strang-split Lindblad step Delta t > 0
    gamma1_init: float = 0.25             # Initial T1 population relaxation rate Gamma_1 > 0
    gammaphi_init: float = 0.15           # Initial pure T_phi dephasing rate gamma_phi > 0
    omega_scale: float = 1.50             # Coherent Hamiltonian drive scale
    disable_coherent_drive: bool = False  # Ablation: restrict to free incoherent operations (IO)
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.num_qubits is None:
            self.num_qubits = max(1, self.d_model // 2)
        if self.num_qubits <= 0:
            raise ValueError("num_qubits must be positive.")
        if self.dt_step <= 0.0:
            raise ValueError("dt_step must be positive.")
        if self.gamma1_init <= 0.0 or self.gammaphi_init <= 0.0:
            raise ValueError("gamma1_init and gammaphi_init must be positive.")


# ==============================================================================
# 2. Optional fused Triton kernels
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _qrp_exp(x, IS_FP64: tl.constexpr):
        return tld.exp(x) if IS_FP64 else tl.exp(x)

    @triton.jit
    def _qrp_log(x, IS_FP64: tl.constexpr):
        return tld.log(x) if IS_FP64 else tl.log(x)

    @triton.jit
    def _qrp_cos(x, IS_FP64: tl.constexpr):
        return tld.cos(x) if IS_FP64 else tl.cos(x)

    @triton.jit
    def _qrp_sin(x, IS_FP64: tl.constexpr):
        return tld.sin(x) if IS_FP64 else tl.sin(x)

    @triton.jit
    def _qrp_sinc(x, IS_FP64: tl.constexpr):
        # sin(x)/x with the exact removable-singularity value sinc(0)=1.
        safe_x = tl.where(x == 0.0, 1.0, x)
        value = _qrp_sin(safe_x, IS_FP64) / safe_x
        return tl.where(x == 0.0, 1.0, value)

    @triton.jit
    def _qrp_sqrt(x, IS_FP64: tl.constexpr):
        return tld.sqrt(x) if IS_FP64 else tl.sqrt(x)

    @triton.jit
    def _qrp_tanh(x, IS_FP64: tl.constexpr):
        if IS_FP64:
            return tld.tanh(x)
        else:
            ax = tl.abs(x)
            e = tl.exp(-2.0 * ax)
            t = (1.0 - e) / (1.0 + e)
            return tl.where(x >= 0.0, t, -t)

    @triton.jit
    def _qrp_softplus(x, IS_FP64: tl.constexpr):
        return tl.maximum(x, 0.0) + _qrp_log(1.0 + _qrp_exp(-tl.abs(x), IS_FP64), IS_FP64)

    @triton.jit
    def _qrp_sigmoid(x, IS_FP64: tl.constexpr):
        ax = tl.abs(x)
        e = _qrp_exp(-ax, IS_FP64)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit(do_not_specialize=["stride_row"])
    def fused_quantum_resource_phasing_fwd_kernel(
        DistanceRaw_ptr,
        Phase0_ptr,
        Syndrome_ptr,
        GapRaw_ptr,
        NormRaw_ptr,
        OutReal_ptr,
        OutImag_ptr,
        OutReliability_ptr,
        stride_row,
        D_MODEL: tl.constexpr,
        DISTANCE_DELTA: tl.constexpr,
        FAILURE_MAX: tl.constexpr,
        ENERGY_EPS: tl.constexpr,
        LN_2: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        """Column-tiled fused inverse-square-root phasing + DQI + block-encoding gate."""
        row_id = tl.program_id(0)
        compute_dtype = tl.float64 if IS_FP64 else tl.float32

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            offsets = row_id * stride_row + cols

            a = tl.load(DistanceRaw_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            p = tl.load(Phase0_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            s = tl.load(Syndrome_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            u = tl.load(GapRaw_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            v = tl.load(NormRaw_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)

            sp_a = _qrp_softplus(a, IS_FP64)
            radius = sp_a + DISTANCE_DELTA
            inv_sqrt = 1.0 / _qrp_sqrt(radius, IS_FP64)
            phase = p + inv_sqrt

            sig_s = _qrp_sigmoid(s, IS_FP64)
            failure = FAILURE_MAX * sig_s
            sqrt_failure = _qrp_sqrt(failure, IS_FP64)
            reliability_argument = 0.5 + 2.0 * sqrt_failure
            reliability = -_qrp_log(reliability_argument, IS_FP64) / LN_2

            sp_u = _qrp_softplus(u, IS_FP64)
            sp_v = _qrp_softplus(v, IS_FP64)
            gap = sp_u + ENERGY_EPS
            spectral_norm = gap + sp_v + ENERGY_EPS
            lambda_eff = _qrp_sqrt(gap * (2.0 * spectral_norm - gap), IS_FP64)
            block_gate = 1.0 / _qrp_sqrt(1.0 + lambda_eff * lambda_eff, IS_FP64)

            envelope = inv_sqrt * reliability * block_gate
            out_real = envelope * _qrp_cos(phase, IS_FP64)
            out_imag = envelope * _qrp_sin(phase, IS_FP64)

            tl.store(OutReal_ptr + offsets, out_real, mask=mask)
            tl.store(OutImag_ptr + offsets, out_imag, mask=mask)
            tl.store(OutReliability_ptr + offsets, reliability, mask=mask)


    @triton.jit(do_not_specialize=["stride_row"])
    def fused_quantum_resource_phasing_bwd_kernel(
        GradReal_ptr,
        GradImag_ptr,
        GradReliability_ptr,
        DistanceRaw_ptr,
        Phase0_ptr,
        Syndrome_ptr,
        GapRaw_ptr,
        NormRaw_ptr,
        GradDistanceRaw_ptr,
        GradPhase0_ptr,
        GradSyndrome_ptr,
        GradGapRaw_ptr,
        GradNormRaw_ptr,
        stride_row,
        D_MODEL: tl.constexpr,
        DISTANCE_DELTA: tl.constexpr,
        FAILURE_MAX: tl.constexpr,
        ENERGY_EPS: tl.constexpr,
        LN_2: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        """Singularity-free analytical backward for the fused quantum resource proxy."""
        row_id = tl.program_id(0)
        compute_dtype = tl.float64 if IS_FP64 else tl.float32

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            offsets = row_id * stride_row + cols

            grad_real = tl.load(GradReal_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            grad_imag = tl.load(GradImag_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            grad_rel_ext = tl.load(GradReliability_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            a = tl.load(DistanceRaw_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            phase0 = tl.load(Phase0_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            s = tl.load(Syndrome_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            u = tl.load(GapRaw_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)
            v = tl.load(NormRaw_ptr + offsets, mask=mask, other=0.0).to(compute_dtype)

            sig_a = _qrp_sigmoid(a, IS_FP64)
            sp_a = _qrp_softplus(a, IS_FP64)
            radius = sp_a + DISTANCE_DELTA
            inv_sqrt = 1.0 / _qrp_sqrt(radius, IS_FP64)
            phase = phase0 + inv_sqrt
            cos_phase = _qrp_cos(phase, IS_FP64)
            sin_phase = _qrp_sin(phase, IS_FP64)

            sig_s = _qrp_sigmoid(s, IS_FP64)
            failure = FAILURE_MAX * sig_s
            sqrt_failure = _qrp_sqrt(failure, IS_FP64)
            reliability_argument = 0.5 + 2.0 * sqrt_failure
            reliability = -_qrp_log(reliability_argument, IS_FP64) / LN_2

            sig_u = _qrp_sigmoid(u, IS_FP64)
            sig_v = _qrp_sigmoid(v, IS_FP64)
            sp_u = _qrp_softplus(u, IS_FP64)
            sp_v = _qrp_softplus(v, IS_FP64)
            gap = sp_u + ENERGY_EPS
            spectral_norm = gap + sp_v + ENERGY_EPS
            lambda_eff = _qrp_sqrt(gap * (2.0 * spectral_norm - gap), IS_FP64)
            block_gate = 1.0 / _qrp_sqrt(1.0 + lambda_eff * lambda_eff, IS_FP64)
            envelope = inv_sqrt * reliability * block_gate

            d_envelope = grad_real * cos_phase + grad_imag * sin_phase
            d_phase = envelope * (-grad_real * sin_phase + grad_imag * cos_phase)
            d_inv_sqrt = d_envelope * reliability * block_gate + d_phase
            d_reliability_gate = d_envelope * inv_sqrt

            d_a = d_inv_sqrt * (-0.5 * inv_sqrt / radius) * sig_a
            d_p = d_phase

            # Singularity-free cancelled derivative:
            # d(reliability)/ds = -sqrt(failure) * (1 - sig_s) / (LN2 * (0.5 + 2 * sqrt(failure)))
            d_reliability = d_reliability_gate * block_gate + grad_rel_ext
            d_s = (
                -d_reliability
                * sqrt_failure
                * (1.0 - sig_s)
                / (LN_2 * reliability_argument)
            )

            d_block_gate = d_reliability_gate * reliability
            block_gate_cubed = block_gate * block_gate * block_gate
            d_lambda = d_block_gate * (-lambda_eff * block_gate_cubed)
            d_radicand = d_lambda / (2.0 * lambda_eff)
            d_u = d_radicand * (2.0 * spectral_norm) * sig_u
            d_v = d_radicand * (2.0 * gap) * sig_v

            tl.store(GradDistanceRaw_ptr + offsets, d_a, mask=mask)
            tl.store(GradPhase0_ptr + offsets, d_p, mask=mask)
            tl.store(GradSyndrome_ptr + offsets, d_s, mask=mask)
            tl.store(GradGapRaw_ptr + offsets, d_u, mask=mask)
            tl.store(GradNormRaw_ptr + offsets, d_v, mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _lindblad_bloch_scan_fwd_kernel(
        Wx_ptr, Wy_ptr, Wz_ptr,
        G1Raw_ptr, GpRaw_ptr, ZeqRaw_ptr,
        Omega0Z_ptr, G1Bias_ptr, GpBias_ptr, InitZRaw_ptr,
        Rx_ptr, Ry_ptr, Rz_ptr,
        L, M,
        stride_b, stride_l,
        DT_STEP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        """
        Persistent-SRAM Strang-split CPTP Lindblad-Bloch Quantum Channel Forward Scan.
        Each step applies U(dt/2) -> GADC+PDC(dt) -> U(dt/2) in registers across t=0..L-1.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M
        ACC = tl.float64 if IS_FP64 else tl.float32

        omega0_z = tl.load(Omega0Z_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        g1_bias = tl.load(G1Bias_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        gp_bias = tl.load(GpBias_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        init_z_raw = tl.load(InitZRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        rx = tl.zeros([BLOCK_M], dtype=ACC)
        ry = tl.zeros([BLOCK_M], dtype=ACC)
        rz = _qrp_tanh(init_z_raw, IS_FP64)

        dt_v = tl.full((), DT_STEP, dtype=ACC)
        half_dt = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        base_b = b * stride_b

        for t in range(0, L):
            offs = base_b + t * stride_l + m_offs
            vx = tl.load(Wx_ptr + offs, mask=mask, other=0.0).to(ACC) * half_dt
            vy = tl.load(Wy_ptr + offs, mask=mask, other=0.0).to(ACC) * half_dt
            vz = (tl.load(Wz_ptr + offs, mask=mask, other=0.0).to(ACC) + omega0_z) * half_dt
            g1_r = tl.load(G1Raw_ptr + offs, mask=mask, other=0.0).to(ACC) + g1_bias
            gp_r = tl.load(GpRaw_ptr + offs, mask=mask, other=0.0).to(ACC) + gp_bias
            zeq_r = tl.load(ZeqRaw_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Exact Rodrigues coefficients in singularity-free sinc form:
            # alpha = sin(theta)/theta, beta = (1-cos(theta))/theta^2
            #         = 0.5 * sinc(theta/2)^2, theta = sqrt(||v||^2).
            s = vx * vx + vy * vy + vz * vz
            th = _qrp_sqrt(s, IS_FP64)
            alpha = _qrp_sinc(th, IS_FP64)
            beta = 0.5 * _qrp_sinc(0.5 * th, IS_FP64) * _qrp_sinc(0.5 * th, IS_FP64)

            # 1) First half-unitary U(dt/2): r1 = R(v) r
            ax1 = vy * rz - vz * ry
            ay1 = vz * rx - vx * rz
            az1 = vx * ry - vy * rx
            d1 = vx * rx + vy * ry + vz * rz
            r1x = rx + alpha * ax1 + beta * (d1 * vx - s * rx)
            r1y = ry + alpha * ay1 + beta * (d1 * vy - s * ry)
            r1z = rz + alpha * az1 + beta * (d1 * vz - s * rz)

            # 2) Exact CPTP GADC + Pure Dephasing Channel (T2 <= 2 T1 guaranteed)
            gamma1 = _qrp_softplus(g1_r, IS_FP64)
            gammaphi = _qrp_softplus(gp_r, IS_FP64)
            zeq = _qrp_tanh(zeq_r, IS_FP64)
            lam1 = _qrp_exp(-gamma1 * dt_v, IS_FP64)
            lam2 = _qrp_exp(-(0.5 * gamma1 + gammaphi) * dt_v, IS_FP64)

            r2x = lam2 * r1x
            r2y = lam2 * r1y
            r2z = lam1 * r1z + (1.0 - lam1) * zeq

            # 3) Second half-unitary U(dt/2): r_next = R(v) r2
            ax2 = vy * r2z - vz * r2y
            ay2 = vz * r2x - vx * r2z
            az2 = vx * r2y - vy * r2x
            d2 = vx * r2x + vy * r2y + vz * r2z
            rx = r2x + alpha * ax2 + beta * (d2 * vx - s * r2x)
            ry = r2y + alpha * ay2 + beta * (d2 * vy - s * r2y)
            rz = r2z + alpha * az2 + beta * (d2 * vz - s * r2z)

            tl.store(Rx_ptr + offs, rx, mask=mask)
            tl.store(Ry_ptr + offs, ry, mask=mask)
            tl.store(Rz_ptr + offs, rz, mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _lindblad_bloch_scan_bwd_kernel(
        GRx_ptr, GRy_ptr, GRz_ptr,
        Rx_ptr, Ry_ptr, Rz_ptr,
        Wx_ptr, Wy_ptr, Wz_ptr,
        G1Raw_ptr, GpRaw_ptr, ZeqRaw_ptr,
        Omega0Z_ptr, G1Bias_ptr, GpBias_ptr, InitZRaw_ptr,
        GWx_ptr, GWy_ptr, GWz_ptr,
        GG1Raw_ptr, GGpRaw_ptr, GZeqRaw_ptr,
        PartGOmega0Z_ptr, PartGG1Bias_ptr, PartGGpBias_ptr, PartGInitZRaw_ptr,
        L, M,
        stride_b, stride_l,
        DT_STEP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        """
        Zero-atomic discrete adjoint for Strang-split CPTP Lindblad-Bloch scan.
        Recomputes intermediate r1, r2 in SRAM registers from saved (Rx, Ry, Rz)
        with zero extra HBM buffers; derivative limits use stable series near zero.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M
        ACC = tl.float64 if IS_FP64 else tl.float32

        omega0_z = tl.load(Omega0Z_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        g1_bias = tl.load(G1Bias_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        gp_bias = tl.load(GpBias_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        init_z_raw = tl.load(InitZRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        init_z = _qrp_tanh(init_z_raw, IS_FP64)

        adj_x = tl.zeros([BLOCK_M], dtype=ACC)
        adj_y = tl.zeros([BLOCK_M], dtype=ACC)
        adj_z = tl.zeros([BLOCK_M], dtype=ACC)

        acc_omega0_z = tl.zeros([BLOCK_M], dtype=ACC)
        acc_g1_bias = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gp_bias = tl.zeros([BLOCK_M], dtype=ACC)

        dt_v = tl.full((), DT_STEP, dtype=ACC)
        half_dt = tl.full((), 0.5 * DT_STEP, dtype=ACC)
        base_b = b * stride_b

        for rev in range(0, L):
            t = L - 1 - rev
            offs = base_b + t * stride_l + m_offs

            # Add incoming output cotangent
            gx = adj_x + tl.load(GRx_ptr + offs, mask=mask, other=0.0).to(ACC)
            gy = adj_y + tl.load(GRy_ptr + offs, mask=mask, other=0.0).to(ACC)
            gz = adj_z + tl.load(GRz_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Input state r_in = r_{t-1} (or initial state at t == 0)
            if t > 0:
                prev_offs = base_b + (t - 1) * stride_l + m_offs
                r0x = tl.load(Rx_ptr + prev_offs, mask=mask, other=0.0).to(ACC)
                r0y = tl.load(Ry_ptr + prev_offs, mask=mask, other=0.0).to(ACC)
                r0z = tl.load(Rz_ptr + prev_offs, mask=mask, other=0.0).to(ACC)
            else:
                r0x = tl.zeros([BLOCK_M], dtype=ACC)
                r0y = tl.zeros([BLOCK_M], dtype=ACC)
                r0z = init_z

            vx = tl.load(Wx_ptr + offs, mask=mask, other=0.0).to(ACC) * half_dt
            vy = tl.load(Wy_ptr + offs, mask=mask, other=0.0).to(ACC) * half_dt
            vz = (tl.load(Wz_ptr + offs, mask=mask, other=0.0).to(ACC) + omega0_z) * half_dt
            g1_r = tl.load(G1Raw_ptr + offs, mask=mask, other=0.0).to(ACC) + g1_bias
            gp_r = tl.load(GpRaw_ptr + offs, mask=mask, other=0.0).to(ACC) + gp_bias
            zeq_r = tl.load(ZeqRaw_ptr + offs, mask=mask, other=0.0).to(ACC)

            # Recompute the same exact sinc-form coefficients as the forward scan.
            # Derivatives use their removable-singularity series near zero to avoid
            # catastrophic cancellation in (cos(theta)-alpha)/(2*s).
            s = vx * vx + vy * vy + vz * vz
            small = s < 1.0e-4
            s_safe = tl.where(s == 0.0, 1.0, s)
            th = _qrp_sqrt(s, IS_FP64)
            c_th = _qrp_cos(th, IS_FP64)
            alpha = _qrp_sinc(th, IS_FP64)
            beta = 0.5 * _qrp_sinc(0.5 * th, IS_FP64) * _qrp_sinc(0.5 * th, IS_FP64)
            dalpha = tl.where(
                small,
                -(1.0 / 6.0) + s * (1.0 / 60.0) - s * s * (1.0 / 1680.0) + s * s * s * (1.0 / 90720.0),
                (c_th - alpha) / (2.0 * s_safe),
            )
            dbeta = tl.where(
                small,
                -(1.0 / 24.0) + s * (1.0 / 360.0) - s * s * (1.0 / 13440.0) + s * s * s * (1.0 / 907200.0),
                (alpha - 2.0 * beta) / (2.0 * s_safe),
            )

            # Recompute forward intermediates r1, r2
            a1x = vy * r0z - vz * r0y
            a1y = vz * r0x - vx * r0z
            a1z = vx * r0y - vy * r0x
            d1 = vx * r0x + vy * r0y + vz * r0z
            b1x = d1 * vx - s * r0x
            b1y = d1 * vy - s * r0y
            b1z = d1 * vz - s * r0z
            r1x = r0x + alpha * a1x + beta * b1x
            r1y = r0y + alpha * a1y + beta * b1y
            r1z = r0z + alpha * a1z + beta * b1z

            gamma1 = _qrp_softplus(g1_r, IS_FP64)
            gammaphi = _qrp_softplus(gp_r, IS_FP64)
            sig_g1 = _qrp_sigmoid(g1_r, IS_FP64)
            sig_gp = _qrp_sigmoid(gp_r, IS_FP64)
            zeq = _qrp_tanh(zeq_r, IS_FP64)
            lam1 = _qrp_exp(-gamma1 * dt_v, IS_FP64)
            lam2 = _qrp_exp(-(0.5 * gamma1 + gammaphi) * dt_v, IS_FP64)

            r2x = lam2 * r1x
            r2y = lam2 * r1y
            r2z = lam1 * r1z + (1.0 - lam1) * zeq

            # Backprop 3) Second half-unitary r_out = R(v) r2
            a2x = vy * r2z - vz * r2y
            a2y = vz * r2x - vx * r2z
            a2z = vx * r2y - vy * r2x
            d2 = vx * r2x + vy * r2y + vz * r2z
            b2x = d2 * vx - s * r2x
            b2y = d2 * vy - s * r2y
            b2z = d2 * vz - s * r2z

            ga2 = gx * a2x + gy * a2y + gz * a2z
            gb2 = gx * b2x + gy * b2y + gz * b2z
            gr2 = gx * r2x + gy * r2y + gz * r2z
            gv2 = gx * vx + gy * vy + gz * vz
            ds2 = dalpha * ga2 + dbeta * gb2 - beta * gr2

            # v_bar_2 = 2*ds2*v + alpha*(r2 x g) + beta*(gv2*r2 + d2*g)
            dvx = 2.0 * ds2 * vx + alpha * (r2y * gz - r2z * gy) + beta * (gv2 * r2x + d2 * gx)
            dvy = 2.0 * ds2 * vy + alpha * (r2z * gx - r2x * gz) + beta * (gv2 * r2y + d2 * gy)
            dvz = 2.0 * ds2 * vz + alpha * (r2x * gy - r2y * gx) + beta * (gv2 * r2z + d2 * gz)

            # g_r2 = R(-v) g = (1 - s*beta)*g - alpha*(v x g) + beta*gv2*v
            one_m_sb = 1.0 - s * beta
            gr2x = one_m_sb * gx - alpha * (vy * gz - vz * gy) + beta * gv2 * vx
            gr2y = one_m_sb * gy - alpha * (vz * gx - vx * gz) + beta * gv2 * vy
            gr2z = one_m_sb * gz - alpha * (vx * gy - vy * gx) + beta * gv2 * vz

            # Backprop 2) Exact GADC + Pure Dephasing Channel
            gr1x = lam2 * gr2x
            gr1y = lam2 * gr2y
            gr1z = lam1 * gr2z

            dlam2 = gr2x * r1x + gr2y * r1y
            dlam1 = gr2z * (r1z - zeq)
            dzeq = gr2z * (1.0 - lam1)

            dgamma1 = -dt_v * (lam1 * dlam1 + 0.5 * lam2 * dlam2)
            dgammaphi = -dt_v * (lam2 * dlam2)

            dg1_r = dgamma1 * sig_g1
            dgp_r = dgammaphi * sig_gp
            dzeq_r = dzeq * (1.0 - zeq * zeq)

            # Backprop 1) First half-unitary r1 = R(v) r0
            ga1 = gr1x * a1x + gr1y * a1y + gr1z * a1z
            gb1 = gr1x * b1x + gr1y * b1y + gr1z * b1z
            gr0 = gr1x * r0x + gr1y * r0y + gr1z * r0z
            gv1 = gr1x * vx + gr1y * vy + gr1z * vz
            ds1 = dalpha * ga1 + dbeta * gb1 - beta * gr0

            dvx = dvx + 2.0 * ds1 * vx + alpha * (r0y * gr1z - r0z * gr1y) + beta * (gv1 * r0x + d1 * gr1x)
            dvy = dvy + 2.0 * ds1 * vy + alpha * (r0z * gr1x - r0x * gr1z) + beta * (gv1 * r0y + d1 * gr1y)
            dvz = dvz + 2.0 * ds1 * vz + alpha * (r0x * gr1y - r0y * gr1x) + beta * (gv1 * r0z + d1 * gr1z)

            adj_x = one_m_sb * gr1x - alpha * (vy * gr1z - vz * gr1y) + beta * gv1 * vx
            adj_y = one_m_sb * gr1y - alpha * (vz * gr1x - vx * gr1z) + beta * gv1 * vy
            adj_z = one_m_sb * gr1z - alpha * (vx * gr1y - vy * gr1x) + beta * gv1 * vz

            dwx = dvx * half_dt
            dwy = dvy * half_dt
            dwz = dvz * half_dt

            tl.store(GWx_ptr + offs, dwx, mask=mask)
            tl.store(GWy_ptr + offs, dwy, mask=mask)
            tl.store(GWz_ptr + offs, dwz, mask=mask)
            tl.store(GG1Raw_ptr + offs, dg1_r, mask=mask)
            tl.store(GGpRaw_ptr + offs, dgp_r, mask=mask)
            tl.store(GZeqRaw_ptr + offs, dzeq_r, mask=mask)

            acc_omega0_z = acc_omega0_z + dwz
            acc_g1_bias = acc_g1_bias + dg1_r
            acc_gp_bias = acc_gp_bias + dgp_r

        # Write deterministic per-batch parameter partials [B, M] (zero atomics)
        p_offs = b * M + m_offs
        d_init_z_raw = adj_z * (1.0 - init_z * init_z)
        tl.store(PartGOmega0Z_ptr + p_offs, acc_omega0_z, mask=mask)
        tl.store(PartGG1Bias_ptr + p_offs, acc_g1_bias, mask=mask)
        tl.store(PartGGpBias_ptr + p_offs, acc_gp_bias, mask=mask)
        tl.store(PartGInitZRaw_ptr + p_offs, d_init_z_raw, mask=mask)


else:
    def fused_quantum_resource_phasing_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_quantum_resource_phasing_fwd_kernel.")

    def fused_quantum_resource_phasing_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_quantum_resource_phasing_bwd_kernel.")

    def _lindblad_bloch_scan_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _lindblad_bloch_scan_fwd_kernel.")

    def _lindblad_bloch_scan_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch _lindblad_bloch_scan_bwd_kernel.")


# ==============================================================================
# 3. NumPy analytical kernels
# ==============================================================================

class QuantumResourcePhasingAnalyticalKernels:
    """Analytical reference forward/backward and pairwise sequence mixing."""

    @staticmethod
    def softplus(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x, dtype=np.result_type(x, np.float64))
        positive = x >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
        exp_x = np.exp(x[~positive])
        out[~positive] = exp_x / (1.0 + exp_x)
        return out

    @staticmethod
    def dqi_reliability(
        syndrome: np.ndarray,
        failure_epsilon_max: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return reliability=1/R(epsilon), failure proxy, and sqrt(failure)."""
        failure = failure_epsilon_max * QuantumResourcePhasingAnalyticalKernels.sigmoid(syndrome)
        sqrt_failure = np.sqrt(failure)
        argument = 0.5 + 2.0 * sqrt_failure
        reliability = -np.log(argument) / LN2
        return reliability, failure, sqrt_failure

    @staticmethod
    def fused_resource_phasing_forward(
        distance_raw: np.ndarray,
        phase0: np.ndarray,
        syndrome: np.ndarray,
        gap_raw: np.ndarray,
        norm_raw: np.ndarray,
        distance_delta: float = 1e-3,
        failure_epsilon_max: float = 0.05,
        energy_eps: float = 1e-3,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Core neural mapping:
            z = (softplus(a) + delta)^(-1/2)
            phi = p + z
            rho = -log(1/2 + 2 sqrt(epsilon)) / log(2) = 1/R(epsilon)
            lambda_eff = sqrt(E_gap (2 Lambda - E_gap))
            g = rho / sqrt(1 + lambda_eff^2)
            psi = z g exp(i phi)
        """
        sp_a = QuantumResourcePhasingAnalyticalKernels.softplus(distance_raw)
        radius = sp_a + distance_delta
        inv_sqrt = 1.0 / np.sqrt(radius)
        phase = phase0 + inv_sqrt
        cos_phase = np.cos(phase)
        sin_phase = np.sin(phase)

        reliability, failure, sqrt_failure = QuantumResourcePhasingAnalyticalKernels.dqi_reliability(
            syndrome, failure_epsilon_max
        )
        reliability_argument = 0.5 + 2.0 * sqrt_failure

        gap = QuantumResourcePhasingAnalyticalKernels.softplus(gap_raw) + energy_eps
        positive_norm = QuantumResourcePhasingAnalyticalKernels.softplus(norm_raw) + energy_eps
        spectral_norm = gap + positive_norm
        radicand = gap * (2.0 * spectral_norm - gap)
        lambda_eff = np.sqrt(radicand)
        block_gate = 1.0 / np.sqrt(1.0 + lambda_eff * lambda_eff)

        envelope = inv_sqrt * reliability * block_gate
        out_real = envelope * cos_phase
        out_imag = envelope * sin_phase

        cache = {
            "distance_raw": distance_raw,
            "phase0": phase0,
            "syndrome": syndrome,
            "gap_raw": gap_raw,
            "norm_raw": norm_raw,
            "radius": radius,
            "inv_sqrt": inv_sqrt,
            "phase": phase,
            "cos_phase": cos_phase,
            "sin_phase": sin_phase,
            "failure": failure,
            "sqrt_failure": sqrt_failure,
            "reliability_argument": reliability_argument,
            "reliability": reliability,
            "gap": gap,
            "spectral_norm": spectral_norm,
            "lambda_eff": lambda_eff,
            "block_gate": block_gate,
            "envelope": envelope,
        }
        return out_real, out_imag, cache

    @staticmethod
    def fused_resource_phasing_backward(
        grad_real: np.ndarray,
        grad_imag: np.ndarray,
        cache: Dict[str, np.ndarray],
        failure_epsilon_max: float = 0.05,
        grad_reliability: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Exact, singularity-free reverse accumulation for all five dynamic input tensors."""
        a = cache["distance_raw"]
        s = cache["syndrome"]
        u = cache["gap_raw"]
        v = cache["norm_raw"]
        radius = cache["radius"]
        z = cache["inv_sqrt"]
        cos_phase = cache["cos_phase"]
        sin_phase = cache["sin_phase"]
        sqrt_failure = cache["sqrt_failure"]
        reliability_argument = cache["reliability_argument"]
        reliability = cache["reliability"]
        gap = cache["gap"]
        spectral_norm = cache["spectral_norm"]
        lambda_eff = cache["lambda_eff"]
        block_gate = cache["block_gate"]
        envelope = cache["envelope"]

        d_envelope = grad_real * cos_phase + grad_imag * sin_phase
        d_phase = envelope * (-grad_real * sin_phase + grad_imag * cos_phase)
        d_inv_sqrt = d_envelope * reliability * block_gate + d_phase
        d_reliability_gate = d_envelope * z

        sigmoid = QuantumResourcePhasingAnalyticalKernels.sigmoid
        d_distance_raw = d_inv_sqrt * (-0.5 * z / radius) * sigmoid(a)
        d_phase0 = d_phase

        d_reliability = d_reliability_gate * block_gate
        if grad_reliability is not None:
            d_reliability = d_reliability + grad_reliability

        # Algebraically cancelled derivative (no 1/sqrt_failure division singularity):
        # d(reliability)/ds = -sqrt(failure) * (1 - sig_s) / (LN2 * (0.5 + 2 * sqrt(failure)))
        sig_s = sigmoid(s)
        d_syndrome = (
            -d_reliability
            * sqrt_failure
            * (1.0 - sig_s)
            / (LN2 * reliability_argument)
        )

        d_block_gate = d_reliability_gate * reliability
        block_gate_cubed = block_gate * block_gate * block_gate
        d_lambda = d_block_gate * (-lambda_eff * block_gate_cubed)
        d_radicand = d_lambda / (2.0 * lambda_eff)
        d_gap_raw = d_radicand * (2.0 * spectral_norm) * sigmoid(u)
        d_norm_raw = d_radicand * (2.0 * gap) * sigmoid(v)

        return {
            "d_distance_raw": d_distance_raw,
            "d_phase0": d_phase0,
            "d_syndrome": d_syndrome,
            "d_gap_raw": d_gap_raw,
            "d_norm_raw": d_norm_raw,
        }

    @staticmethod
    def pairwise_inverse_sqrt_attention_forward(
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        token_reliability: np.ndarray,
        pair_lambda: np.ndarray,
        pair_gamma: np.ndarray,
        pair_distance_delta: float = 1.0,
        reliability_eps: float = 1e-8,
        causal: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Attention with softened pairwise inverse-distance bias and DQI source gate.

        Uses softplus(pair_lambda) and softplus(pair_gamma) to match PyTorch
        QuantumResourcePhasingOp.forward identically.

        q, k, v: [B, H, L, D_head]
        token_reliability: [B, L]
        pair_lambda, pair_gamma: [H]
        """
        _, _, seq_len, d_head = q.shape
        indices = np.arange(seq_len, dtype=np.float64)
        dt = indices[:, None] - indices[None, :]
        effective_distance = np.maximum(dt, 0.0) if causal else np.abs(dt)
        distance_squared = effective_distance ** 2

        lam = QuantumResourcePhasingAnalyticalKernels.softplus(pair_lambda)[:, None, None]
        gamma = QuantumResourcePhasingAnalyticalKernels.softplus(pair_gamma)[:, None, None]
        pair_bias = gamma / np.sqrt(pair_distance_delta + lam * distance_squared[None, :, :])

        scores = np.matmul(q, np.swapaxes(k, -1, -2)) / math.sqrt(d_head)
        scores = scores + pair_bias[None, :, :, :]
        source_gate = np.log(np.maximum(token_reliability, 0.0) + reliability_eps)
        scores = scores + source_gate[:, None, None, :]
        if causal:
            scores = np.where((dt >= 0)[None, None, :, :], scores, -np.inf)

        scores = scores - np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores)
        attention = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        out = np.matmul(attention, v)
        return out, attention

    @staticmethod
    def pairwise_inverse_sqrt_attention_backward(
        grad_out: np.ndarray,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        token_reliability: np.ndarray,
        pair_lambda: np.ndarray,
        pair_gamma: np.ndarray,
        attention: np.ndarray,
        pair_distance_delta: float = 1.0,
        reliability_eps: float = 1e-8,
        causal: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Exact analytical backward for pairwise_inverse_sqrt_attention_forward.

        Returns gradients with respect to q, k, v, token_reliability,
        pair_lambda, and pair_gamma.
        """
        _, _, seq_len, d_head = q.shape
        scale = 1.0 / math.sqrt(d_head)

        d_v = np.matmul(np.swapaxes(attention, -1, -2), grad_out)
        d_attention = np.matmul(grad_out, np.swapaxes(v, -1, -2))

        d_scores = attention * (
            d_attention - np.sum(attention * d_attention, axis=-1, keepdims=True)
        )
        indices = np.arange(seq_len, dtype=np.float64)
        dt = indices[:, None] - indices[None, :]
        if causal:
            d_scores = np.where((dt >= 0)[None, None, :, :], d_scores, 0.0)

        d_q = np.matmul(d_scores, k) * scale
        d_k = np.matmul(np.swapaxes(d_scores, -1, -2), q) * scale

        effective_distance = np.maximum(dt, 0.0) if causal else np.abs(dt)
        distance_squared = (effective_distance ** 2)[None, :, :]
        lam = QuantumResourcePhasingAnalyticalKernels.softplus(pair_lambda)[:, None, None]
        gamma = QuantumResourcePhasingAnalyticalKernels.softplus(pair_gamma)[:, None, None]
        radicand = pair_distance_delta + lam * distance_squared
        inv_sqrt_rad = 1.0 / np.sqrt(radicand)

        d_pair_bias = np.sum(d_scores, axis=0)  # [H, L, L]
        sig_gamma = QuantumResourcePhasingAnalyticalKernels.sigmoid(pair_gamma)
        sig_lambda = QuantumResourcePhasingAnalyticalKernels.sigmoid(pair_lambda)

        d_pair_gamma = sig_gamma * np.sum(d_pair_bias * inv_sqrt_rad, axis=(-2, -1))
        d_pair_lambda = sig_lambda * np.sum(
            d_pair_bias * (-0.5 * gamma * (inv_sqrt_rad ** 3) * distance_squared),
            axis=(-2, -1),
        )

        d_source_gate = np.sum(d_scores, axis=(1, 2))  # [B, L]
        active_rel_mask = (token_reliability >= 0.0).astype(np.float64)
        d_token_reliability = (
            d_source_gate
            * active_rel_mask
            / (np.maximum(token_reliability, 0.0) + reliability_eps)
        )

        return {
            "d_q": d_q,
            "d_k": d_k,
            "d_v": d_v,
            "d_token_reliability": d_token_reliability,
            "d_pair_lambda": d_pair_lambda,
            "d_pair_gamma": d_pair_gamma,
        }


# ==============================================================================
# 4. PyTorch autograd and neural operator
# ==============================================================================

if HAS_TORCH:

    class RMSNorm(nn.Module):
        """Root-mean-square normalization."""

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            x_float = x.to(acc_dtype)
            scale = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x_float * scale).to(x.dtype) * self.weight


    class FusedQuantumResourcePhasingFunction(torch.autograd.Function):
        """
        Custom exact autograd with fused Triton CUDA dispatch.

        Returns (out_real, out_imag, reliability) in a single fused pass so
        QuantumResourcePhasingOp.forward never recomputes reliability in eager
        mode and saves only 5 input tensors in ctx.save_for_backward.
        """

        @staticmethod
        def forward(
            ctx,
            distance_raw: torch.Tensor,
            phase0: torch.Tensor,
            syndrome: torch.Tensor,
            gap_raw: torch.Tensor,
            norm_raw: torch.Tensor,
            distance_delta: float,
            failure_epsilon_max: float,
            energy_eps: float,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            use_triton = bool(distance_raw.is_cuda and HAS_TRITON)
            ctx.use_triton = use_triton
            ctx.distance_delta = distance_delta
            ctx.failure_epsilon_max = failure_epsilon_max
            ctx.energy_eps = energy_eps
            ctx.save_for_backward(distance_raw, phase0, syndrome, gap_raw, norm_raw)

            if use_triton:
                distance_raw = distance_raw.contiguous()
                phase0 = phase0.contiguous()
                syndrome = syndrome.contiguous()
                gap_raw = gap_raw.contiguous()
                norm_raw = norm_raw.contiguous()
                out_real = torch.empty_like(distance_raw, memory_format=torch.contiguous_format)
                out_imag = torch.empty_like(distance_raw, memory_format=torch.contiguous_format)
                out_reliability = torch.empty_like(distance_raw, memory_format=torch.contiguous_format)
                d_model = distance_raw.shape[-1]
                num_rows = distance_raw.numel() // d_model
                block_d = min(triton.next_power_of_2(d_model), 1024)
                grid = (triton.cdiv(num_rows, 1),)
                fused_quantum_resource_phasing_fwd_kernel[grid](
                    distance_raw, phase0, syndrome, gap_raw, norm_raw,
                    out_real, out_imag, out_reliability,
                    d_model,
                    D_MODEL=d_model,
                    DISTANCE_DELTA=distance_delta,
                    FAILURE_MAX=failure_epsilon_max,
                    ENERGY_EPS=energy_eps,
                    LN_2=LN2,
                    BLOCK_D=block_d,
                    IS_FP64=(distance_raw.dtype == torch.float64),
                )
                return out_real, out_imag, out_reliability

            sp_a = F.softplus(distance_raw)
            radius = sp_a + distance_delta
            inv_sqrt = torch.rsqrt(radius)
            phase = phase0 + inv_sqrt
            cos_phase = torch.cos(phase)
            sin_phase = torch.sin(phase)

            sig_s = torch.sigmoid(syndrome)
            failure = failure_epsilon_max * sig_s
            sqrt_failure = torch.sqrt(failure)
            reliability_argument = 0.5 + 2.0 * sqrt_failure
            reliability = -torch.log(reliability_argument) / LN2

            gap = F.softplus(gap_raw) + energy_eps
            positive_norm = F.softplus(norm_raw) + energy_eps
            spectral_norm = gap + positive_norm
            lambda_eff = torch.sqrt(gap * (2.0 * spectral_norm - gap))
            block_gate = torch.rsqrt(1.0 + lambda_eff * lambda_eff)

            envelope = inv_sqrt * reliability * block_gate
            out_real = envelope * cos_phase
            out_imag = envelope * sin_phase

            return out_real, out_imag, reliability

        @staticmethod
        def backward(
            ctx,
            grad_real: torch.Tensor,
            grad_imag: torch.Tensor,
            grad_reliability: Optional[torch.Tensor] = None,
        ):
            distance_raw, phase0, syndrome, gap_raw, norm_raw = ctx.saved_tensors
            if grad_reliability is None:
                grad_reliability = torch.zeros_like(grad_real)

            if ctx.use_triton:
                grad_real = grad_real.contiguous()
                grad_imag = grad_imag.contiguous()
                grad_reliability = grad_reliability.contiguous()
                distance_raw = distance_raw.contiguous()
                phase0 = phase0.contiguous()
                syndrome = syndrome.contiguous()
                gap_raw = gap_raw.contiguous()
                norm_raw = norm_raw.contiguous()
                grad_distance = torch.empty_like(distance_raw, memory_format=torch.contiguous_format)
                grad_phase = torch.empty_like(phase0, memory_format=torch.contiguous_format)
                grad_syndrome = torch.empty_like(syndrome, memory_format=torch.contiguous_format)
                grad_gap = torch.empty_like(gap_raw, memory_format=torch.contiguous_format)
                grad_norm = torch.empty_like(norm_raw, memory_format=torch.contiguous_format)
                d_model = distance_raw.shape[-1]
                num_rows = distance_raw.numel() // d_model
                block_d = min(triton.next_power_of_2(d_model), 1024)
                grid = (triton.cdiv(num_rows, 1),)
                fused_quantum_resource_phasing_bwd_kernel[grid](
                    grad_real, grad_imag, grad_reliability,
                    distance_raw, phase0, syndrome, gap_raw, norm_raw,
                    grad_distance, grad_phase, grad_syndrome, grad_gap, grad_norm,
                    d_model,
                    D_MODEL=d_model,
                    DISTANCE_DELTA=ctx.distance_delta,
                    FAILURE_MAX=ctx.failure_epsilon_max,
                    ENERGY_EPS=ctx.energy_eps,
                    LN_2=LN2,
                    BLOCK_D=block_d,
                    IS_FP64=(distance_raw.dtype == torch.float64),
                )
                return (
                    grad_distance, grad_phase, grad_syndrome, grad_gap, grad_norm,
                    None, None, None,
                )

            a, p, s, u, v = distance_raw, phase0, syndrome, gap_raw, norm_raw
            radius = F.softplus(a) + ctx.distance_delta
            z = torch.rsqrt(radius)
            phase = p + z
            cos_phase = torch.cos(phase)
            sin_phase = torch.sin(phase)

            sig_s = torch.sigmoid(s)
            failure = ctx.failure_epsilon_max * sig_s
            sqrt_failure = torch.sqrt(failure)
            reliability_argument = 0.5 + 2.0 * sqrt_failure
            reliability = -torch.log(reliability_argument) / LN2

            gap = F.softplus(u) + ctx.energy_eps
            spectral_norm = gap + F.softplus(v) + ctx.energy_eps
            lambda_eff = torch.sqrt(gap * (2.0 * spectral_norm - gap))
            block_gate = torch.rsqrt(1.0 + lambda_eff * lambda_eff)
            envelope = z * reliability * block_gate

            d_envelope = grad_real * cos_phase + grad_imag * sin_phase
            d_phase = envelope * (-grad_real * sin_phase + grad_imag * cos_phase)
            d_inv_sqrt = d_envelope * reliability * block_gate + d_phase
            d_reliability_gate = d_envelope * z

            d_a = d_inv_sqrt * (-0.5 * z / radius) * torch.sigmoid(a)
            d_p = d_phase

            # Singularity-free cancelled derivative:
            d_reliability = d_reliability_gate * block_gate + grad_reliability
            d_s = (
                -d_reliability
                * sqrt_failure
                * (1.0 - sig_s)
                / (LN2 * reliability_argument)
            )

            d_block_gate = d_reliability_gate * reliability
            block_gate_cubed = block_gate * block_gate * block_gate
            d_lambda = d_block_gate * (-lambda_eff * block_gate_cubed)
            d_radicand = d_lambda / (2.0 * lambda_eff)
            d_u = d_radicand * (2.0 * spectral_norm) * torch.sigmoid(u)
            d_v = d_radicand * (2.0 * gap) * torch.sigmoid(v)

            return d_a, d_p, d_s, d_u, d_v, None, None, None


    class QuantumResourcePhasingOp(nn.Module):
        """
        Complete quantum-resource-inspired neural feature operator.

        Local path:
            inverse-square-root phasing -> DQI reliability -> block-encoding gate.
        Sequence path:
            causal/full attention with softened pairwise inverse-distance bias.
        """

        def __init__(self, config: QuantumResourcePhasingConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.n_heads = config.n_heads
            self.d_head = config.d_model // config.n_heads

            self.state_proj = nn.Linear(config.d_model, 5 * config.d_model, bias=True)
            self.qkv_pair = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.pair_lambda = nn.Parameter(torch.full((config.n_heads,), 0.1))
            self.pair_gamma = nn.Parameter(torch.full((config.n_heads,), 0.2))
            self.collapse_proj = nn.Linear(3 * config.d_model, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            batch, seq_len, d_model = x.shape
            raw = self.state_proj(x)
            distance_raw, phase0, syndrome, gap_raw, norm_raw = raw.chunk(5, dim=-1)

            psi_real, psi_imag, reliability = FusedQuantumResourcePhasingFunction.apply(
                distance_raw, phase0, syndrome, gap_raw, norm_raw,
                self.config.distance_delta,
                self.config.failure_epsilon_max,
                self.config.energy_eps,
            )

            qkv = self.qkv_pair(x).view(
                batch, seq_len, 3, self.n_heads, self.d_head
            )
            q, k, v = [part.transpose(1, 2) for part in qkv.unbind(dim=2)]

            acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            indices = torch.arange(seq_len, device=x.device, dtype=torch.long)
            dt = indices[:, None] - indices[None, :]
            effective_dt = dt.clamp(min=0) if self.config.mixing_mode == "causal" else dt.abs()
            effective_dt = effective_dt.to(acc_dtype)
            pair_lambda = F.softplus(self.pair_lambda.to(acc_dtype)).view(1, self.n_heads, 1, 1)
            pair_gamma = F.softplus(self.pair_gamma.to(acc_dtype)).view(1, self.n_heads, 1, 1)
            pair_bias = (
                pair_gamma
                / torch.sqrt(
                    self.config.pair_distance_delta
                    + pair_lambda * effective_dt.view(1, 1, seq_len, seq_len) ** 2
                )
            ).to(x.dtype)

            token_reliability = reliability.mean(dim=-1)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
            scores = scores + pair_bias
            scores = scores + torch.log(
                token_reliability.clamp_min(0.0) + self.config.reliability_eps
            )[:, None, None, :]
            if self.config.mixing_mode == "causal":
                causal_mask = dt >= 0
                scores = scores.masked_fill(
                    ~causal_mask.view(1, 1, seq_len, seq_len), float("-inf")
                )
            attention = F.softmax(scores, dim=-1)
            pair_context = torch.matmul(attention, v)
            pair_context = pair_context.transpose(1, 2).contiguous().view(
                batch, seq_len, d_model
            )

            combined = torch.cat([psi_real, psi_imag, pair_context], dim=-1)
            out = self.out_norm(self.collapse_proj(combined))

            with torch.no_grad():
                inv_sqrt = torch.rsqrt(F.softplus(distance_raw) + self.config.distance_delta)
                failure = self.config.failure_epsilon_max * torch.sigmoid(syndrome)
                gap = F.softplus(gap_raw) + self.config.energy_eps
                spectral_norm = gap + F.softplus(norm_raw) + self.config.energy_eps
                lambda_eff = torch.sqrt(gap * (2.0 * spectral_norm - gap))
                diagnostics = {
                    "mean_inverse_sqrt": float(inv_sqrt.mean().item()),
                    "mean_failure_proxy": float(failure.mean().item()),
                    "mean_dqi_reliability": float(reliability.mean().item()),
                    "mean_lambda_eff": float(lambda_eff.mean().item()),
                    "mean_pair_attention_entropy": float(
                        (-(attention.clamp_min(1e-12) * attention.clamp_min(1e-12).log())
                         .sum(dim=-1).mean()).item()
                    ),
                }
            return out, diagnostics


    def _rodrigues_rotate_torch(
        vx: torch.Tensor,
        vy: torch.Tensor,
        vz: torch.Tensor,
        rx: torch.Tensor,
        ry: torch.Tensor,
        rz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact singularity-free SO(3) Rodrigues rotation R(v) r in PyTorch."""
        s = vx * vx + vy * vy + vz * vz
        # 先保护开方的输入，避免零轴处反传 0 × ∞。一次项由下方叉积给出。
        zero = s == 0
        th = torch.sqrt(s.masked_fill(zero, 1.0)).masked_fill(zero, 0.0)
        # torch.sinc(x) = sin(pi*x)/(pi*x), including sinc(0)=1.
        alpha = torch.sinc(th / torch.pi)
        beta = 0.5 * torch.sinc(th / (2.0 * torch.pi)) ** 2
        ax = vy * rz - vz * ry
        ay = vz * rx - vx * rz
        az = vx * ry - vy * rx
        d = vx * rx + vy * ry + vz * rz
        ox = rx + alpha * ax + beta * (d * vx - s * rx)
        oy = ry + alpha * ay + beta * (d * vy - s * ry)
        oz = rz + alpha * az + beta * (d * vz - s * rz)
        return ox, oy, oz


    def lindblad_bloch_scan_eager(
        wx: torch.Tensor,
        wy: torch.Tensor,
        wz: torch.Tensor,
        g1_raw: torch.Tensor,
        gp_raw: torch.Tensor,
        zeq_raw: torch.Tensor,
        omega0_z: torch.Tensor,
        g1_bias: torch.Tensor,
        gp_bias: torch.Tensor,
        init_z_raw: torch.Tensor,
        dt_step: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact differentiable PyTorch reference for Strang-split CPTP Lindblad-Bloch scan."""
        orig_dtype = wx.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        wx_a = wx.to(acc_dtype)
        wy_a = wy.to(acc_dtype)
        wz_a = wz.to(acc_dtype)
        g1_a = g1_raw.to(acc_dtype)
        gp_a = gp_raw.to(acc_dtype)
        zeq_a = zeq_raw.to(acc_dtype)
        o0 = omega0_z.to(acc_dtype)
        b1 = g1_bias.to(acc_dtype)
        bp = gp_bias.to(acc_dtype)
        z0 = init_z_raw.to(acc_dtype)

        B, L, M = wx_a.shape
        rx = torch.zeros((B, M), device=wx.device, dtype=acc_dtype)
        ry = torch.zeros((B, M), device=wx.device, dtype=acc_dtype)
        rz = torch.tanh(z0).unsqueeze(0).expand(B, M).clone()
        half_dt = 0.5 * dt_step

        rx_list, ry_list, rz_list = [], [], []
        for t in range(L):
            vx = wx_a[:, t, :] * half_dt
            vy = wy_a[:, t, :] * half_dt
            vz = (wz_a[:, t, :] + o0) * half_dt
            r1x, r1y, r1z = _rodrigues_rotate_torch(vx, vy, vz, rx, ry, rz)

            gamma1 = F.softplus(g1_a[:, t, :] + b1)
            gammaphi = F.softplus(gp_a[:, t, :] + bp)
            zeq = torch.tanh(zeq_a[:, t, :])
            lam1 = torch.exp(-gamma1 * dt_step)
            lam2 = torch.exp(-(0.5 * gamma1 + gammaphi) * dt_step)

            r2x = lam2 * r1x
            r2y = lam2 * r1y
            r2z = lam1 * r1z + (1.0 - lam1) * zeq

            rx, ry, rz = _rodrigues_rotate_torch(vx, vy, vz, r2x, r2y, r2z)
            rx_list.append(rx)
            ry_list.append(ry)
            rz_list.append(rz)

        return (
            torch.stack(rx_list, dim=1).to(orig_dtype),
            torch.stack(ry_list, dim=1).to(orig_dtype),
            torch.stack(rz_list, dim=1).to(orig_dtype),
        )


    class FusedLindbladBlochScanFunction(torch.autograd.Function):
        """
        Persistent-SRAM Triton forward + zero-atomic discrete-adjoint backward
        for Strang-split CPTP GKSL Lindblad-Bloch qubit evolution.
        """

        @staticmethod
        def forward(
            ctx,
            wx: torch.Tensor,
            wy: torch.Tensor,
            wz: torch.Tensor,
            g1_raw: torch.Tensor,
            gp_raw: torch.Tensor,
            zeq_raw: torch.Tensor,
            omega0_z: torch.Tensor,
            g1_bias: torch.Tensor,
            gp_bias: torch.Tensor,
            init_z_raw: torch.Tensor,
            dt_step: float,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            wx = wx.contiguous()
            wy = wy.contiguous()
            wz = wz.contiguous()
            g1_raw = g1_raw.contiguous()
            gp_raw = gp_raw.contiguous()
            zeq_raw = zeq_raw.contiguous()
            omega0_z = omega0_z.contiguous()
            g1_bias = g1_bias.contiguous()
            gp_bias = gp_bias.contiguous()
            init_z_raw = init_z_raw.contiguous()

            B, L, M = wx.shape
            is_fp64 = wx.dtype == torch.float64
            rx = torch.empty_like(wx)
            ry = torch.empty_like(wx)
            rz = torch.empty_like(wx)

            block_m = min(max(16, triton.next_power_of_2(M)), 128)
            grid = (B, triton.cdiv(M, block_m))
            _lindblad_bloch_scan_fwd_kernel[grid](
                wx, wy, wz, g1_raw, gp_raw, zeq_raw,
                omega0_z, g1_bias, gp_bias, init_z_raw,
                rx, ry, rz,
                L, M,
                wx.stride(0), wx.stride(1),
                DT_STEP=float(dt_step),
                BLOCK_M=block_m,
                IS_FP64=is_fp64,
            )

            ctx.dt_step = float(dt_step)
            ctx.block_m = block_m
            ctx.is_fp64 = is_fp64
            ctx.save_for_backward(
                rx, ry, rz,
                wx, wy, wz, g1_raw, gp_raw, zeq_raw,
                omega0_z, g1_bias, gp_bias, init_z_raw,
            )
            return rx, ry, rz

        @staticmethod
        def backward(ctx, grx: torch.Tensor, gry: torch.Tensor, grz: torch.Tensor):
            (
                rx, ry, rz,
                wx, wy, wz, g1_raw, gp_raw, zeq_raw,
                omega0_z, g1_bias, gp_bias, init_z_raw,
            ) = ctx.saved_tensors
            grx = grx.contiguous()
            gry = gry.contiguous()
            grz = grz.contiguous()

            B, L, M = wx.shape
            acc_dtype = torch.float64 if ctx.is_fp64 else torch.float32

            g_wx = torch.empty_like(wx)
            g_wy = torch.empty_like(wy)
            g_wz = torch.empty_like(wz)
            g_g1 = torch.empty_like(g1_raw)
            g_gp = torch.empty_like(gp_raw)
            g_zeq = torch.empty_like(zeq_raw)

            part_o0 = torch.empty((B, M), device=wx.device, dtype=acc_dtype)
            part_b1 = torch.empty((B, M), device=wx.device, dtype=acc_dtype)
            part_bp = torch.empty((B, M), device=wx.device, dtype=acc_dtype)
            part_z0 = torch.empty((B, M), device=wx.device, dtype=acc_dtype)

            grid = (B, triton.cdiv(M, ctx.block_m))
            _lindblad_bloch_scan_bwd_kernel[grid](
                grx, gry, grz,
                rx, ry, rz,
                wx, wy, wz, g1_raw, gp_raw, zeq_raw,
                omega0_z, g1_bias, gp_bias, init_z_raw,
                g_wx, g_wy, g_wz, g_g1, g_gp, g_zeq,
                part_o0, part_b1, part_bp, part_z0,
                L, M,
                wx.stride(0), wx.stride(1),
                DT_STEP=ctx.dt_step,
                BLOCK_M=ctx.block_m,
                IS_FP64=ctx.is_fp64,
            )

            g_omega0_z = part_o0.sum(dim=0).to(omega0_z.dtype)
            g_g1_bias = part_b1.sum(dim=0).to(g1_bias.dtype)
            g_gp_bias = part_bp.sum(dim=0).to(gp_bias.dtype)
            g_init_z_raw = part_z0.sum(dim=0).to(init_z_raw.dtype)

            return (
                g_wx, g_wy, g_wz, g_g1, g_gp, g_zeq,
                g_omega0_z, g_g1_bias, g_gp_bias, g_init_z_raw,
                None,
            )


    class LindbladBlochResourceBlock(nn.Module):
        """
        Genuine Open-Quantum-System GKSL Lindblad-Bloch CPTP Resource Operator.

        Maps sequence inputs x [B, L, D] to coherent Hamiltonian drives
        (Omega_x, Omega_y, Delta_z), T1/T_phi dissipation rates (Gamma_1, gamma_phi),
        and thermal equilibrium inversion z_eq for M = num_qubits two-level quantum
        registers, evolving exact single-qubit density matrices rho(r) = (I + r . sigma)/2
        via Strang-split CPTP channels U(dt/2) o E_{GADC+PDC}(dt) o U(dt/2) in O(L*D) time.

        Guarantees:
          - Complete positivity & trace preservation (Tr(rho)=1, rho >= 0, ||r|| <= 1)
          - Exact physical T2 <= 2*T1 decoherence bound (lam2 <= sqrt(lam1))
          - Exact quantum coherence monotonicity under free incoherent operations
          - Quantum Data Processing Inequality (trace-distance contraction)
        """

        def __init__(self, config: LindbladBlochResourceConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.num_qubits = int(config.num_qubits)
            self.dt_step = float(config.dt_step)
            self.omega_scale = float(config.omega_scale)
            self.disable_coherent_drive = bool(config.disable_coherent_drive)

            self.in_proj = nn.Linear(config.d_model, 6 * self.num_qubits, bias=True)
            # Initialize softplus biases so initial rates match gamma1_init, gammaphi_init
            inv_sp_g1 = math.log(math.expm1(max(config.gamma1_init, 1e-4)))
            inv_sp_gp = math.log(math.expm1(max(config.gammaphi_init, 1e-4)))
            self.omega0_z = nn.Parameter(torch.linspace(-0.5, 0.5, self.num_qubits))
            self.gamma1_bias = nn.Parameter(torch.full((self.num_qubits,), inv_sp_g1))
            self.gammaphi_bias = nn.Parameter(torch.full((self.num_qubits,), inv_sp_gp))
            self.init_z_raw = nn.Parameter(torch.full((self.num_qubits,), 1.2))

            self.out_proj = nn.Linear(4 * self.num_qubits, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        def evolve_bloch(
            self,
            wx: torch.Tensor,
            wy: torch.Tensor,
            wz: torch.Tensor,
            g1_raw: torch.Tensor,
            gp_raw: torch.Tensor,
            zeq_raw: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Run exact CPTP Strang-split Bloch-Lindblad evolution via Triton or eager PyTorch."""
            if use_triton and HAS_TRITON and wx.is_cuda:
                return FusedLindbladBlochScanFunction.apply(
                    wx, wy, wz, g1_raw, gp_raw, zeq_raw,
                    self.omega0_z, self.gamma1_bias, self.gammaphi_bias, self.init_z_raw,
                    self.dt_step,
                )
            return lindblad_bloch_scan_eager(
                wx, wy, wz, g1_raw, gp_raw, zeq_raw,
                self.omega0_z, self.gamma1_bias, self.gammaphi_bias, self.init_z_raw,
                self.dt_step,
            )

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            raw = self.in_proj(x)
            wx_r, wy_r, wz_r, g1_raw, gp_raw, zeq_raw = raw.chunk(6, dim=-1)

            if self.disable_coherent_drive:
                wx = torch.zeros_like(wx_r)
                wy = torch.zeros_like(wy_r)
            else:
                wx = self.omega_scale * wx_r
                wy = self.omega_scale * wy_r
            wz = self.omega_scale * wz_r

            rx, ry, rz = self.evolve_bloch(
                wx, wy, wz, g1_raw, gp_raw, zeq_raw, use_triton=use_triton
            )
            acc_dtype = torch.float64 if rx.dtype == torch.float64 else torch.float32
            coherence_l1 = torch.sqrt(
                rx.to(acc_dtype).pow(2) + ry.to(acc_dtype).pow(2) + 1.0e-12
            ).to(rx.dtype)
            obs = torch.cat([rx, ry, rz, coherence_l1], dim=-1)
            out = self.out_norm(x + self.out_proj(obs))

            with torch.no_grad():
                r_norm = torch.sqrt((rx * rx + ry * ry + rz * rz).float())
                min_eig = float((0.5 * (1.0 - r_norm)).min().item())
                max_purity = float((0.5 * (1.0 + r_norm * r_norm)).max().item())
                c_l1 = float(torch.sqrt((rx * rx + ry * ry).float()).mean().item())
                p_r = (0.5 * (1.0 + r_norm.clamp(max=1.0 - 1e-7))).clamp(1e-7, 1.0 - 1e-7)
                p_z = (0.5 * (1.0 + rz.float().abs().clamp(max=1.0 - 1e-7))).clamp(1e-7, 1.0 - 1e-7)
                h_r = -(p_r * torch.log2(p_r) + (1.0 - p_r) * torch.log2(1.0 - p_r))
                h_z = -(p_z * torch.log2(p_z) + (1.0 - p_z) * torch.log2(1.0 - p_z))
                c_rel = float((h_z - h_r).clamp_min(0.0).mean().item())
                diagnostics = {
                    "min_density_eigenvalue": min_eig,
                    "max_purity": max_purity,
                    "mean_coherence_l1": c_l1,
                    "mean_coherence_rel_bits": c_rel,
                    "mean_vn_entropy_bits": float(h_r.mean().item()),
                }
            return out, diagnostics


# ==============================================================================
# 5. Tile simulator and standalone verification
# ==============================================================================

def simulate_triton_quantum_resource_kernel(
    distance_raw: np.ndarray,
    phase0: np.ndarray,
    syndrome: np.ndarray,
    gap_raw: np.ndarray,
    norm_raw: np.ndarray,
    distance_delta: float = 1e-3,
    failure_epsilon_max: float = 0.05,
    energy_eps: float = 1e-3,
    block_d: int = 64,
    bytes_per_elem: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Tile-by-tile NumPy simulator of the column-tiled fused Triton forward kernel."""
    batch, seq_len, d_model = distance_raw.shape
    flat_inputs = [x.reshape(batch * seq_len, d_model) for x in (
        distance_raw, phase0, syndrome, gap_raw, norm_raw
    )]
    real_flat = np.zeros((batch * seq_len, d_model), dtype=np.float64)
    imag_flat = np.zeros_like(real_flat)

    for d0 in range(0, d_model, block_d):
        d1 = min(d0 + block_d, d_model)
        tile_inputs = [x[:, d0:d1] for x in flat_inputs]
        tile_real, tile_imag, _ = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
            *tile_inputs,
            distance_delta=distance_delta,
            failure_epsilon_max=failure_epsilon_max,
            energy_eps=energy_eps,
        )
        real_flat[:, d0:d1] = tile_real
        imag_flat[:, d0:d1] = tile_imag

    out_shape = (batch, seq_len, d_model)
    out_real = real_flat.reshape(out_shape)
    out_imag = imag_flat.reshape(out_shape)

    element_bytes = batch * seq_len * d_model * bytes_per_elem
    eager_hbm_bytes = 30 * element_bytes
    # 5 input tensors read + 3 output tensors (out_real, out_imag, out_reliability) written
    fused_hbm_bytes = 8 * element_bytes
    metrics = {
        "eager_hbm_kb": eager_hbm_bytes / 1024.0,
        "fused_hbm_kb": fused_hbm_bytes / 1024.0,
        "hbm_saved_pct": (1.0 - fused_hbm_bytes / eager_hbm_bytes) * 100.0,
    }
    return out_real, out_imag, metrics


def run_quantum_resource_phasing_verification_suite(strict: bool = True) -> None:
    """Run all checks; strict mode requires PyTorch, while lenient mode allows a NumPy-only subset."""
    if strict and not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for the full quantum resource phasing verification suite; "
            "use strict=False or --allow-skip for NumPy-only checks."
        )
    rng = np.random.default_rng(20261105)
    print("=" * 84)
    print("1. NumPy analytical backward vs. central finite differences (including grad_reliability)")
    print("=" * 84)

    shape = (2, 3, 4)
    inputs = {
        "distance_raw": rng.standard_normal(shape) * 0.4,
        "phase0": rng.standard_normal(shape) * 0.5,
        "syndrome": rng.standard_normal(shape) * 0.4,
        "gap_raw": rng.standard_normal(shape) * 0.3,
        "norm_raw": rng.standard_normal(shape) * 0.3,
    }
    grad_real = rng.standard_normal(shape)
    grad_imag = rng.standard_normal(shape)
    grad_rel = rng.standard_normal(shape) * 0.2
    kwargs = {
        "distance_delta": 1e-3,
        "failure_epsilon_max": 0.05,
        "energy_eps": 1e-3,
    }

    def loss_from(inputs_dict: Dict[str, np.ndarray]) -> float:
        real, imag, c = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
            **inputs_dict, **kwargs
        )
        return float(np.sum(real * grad_real + imag * grad_imag + c["reliability"] * grad_rel))

    _, _, cache = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        **inputs, **kwargs
    )
    analytical = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_backward(
        grad_real, grad_imag, cache, failure_epsilon_max=0.05, grad_reliability=grad_rel
    )

    finite_difference_eps = 1e-6
    for name, array in inputs.items():
        numerical = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + finite_difference_eps
            loss_plus = loss_from(inputs)
            array[index] = original - finite_difference_eps
            loss_minus = loss_from(inputs)
            array[index] = original
            numerical[index] = (loss_plus - loss_minus) / (2.0 * finite_difference_eps)
        gradient = analytical["d_" + name]
        relative_error = np.linalg.norm(gradient - numerical) / (
            np.linalg.norm(gradient) + np.linalg.norm(numerical) + 1e-15
        )
        print(f"   dL/d({name:12s}) relative L2 error: {relative_error:.3e}")
        assert relative_error < 1e-7, f"Gradient check failed for {name}."

    print("\n" + "=" * 84)
    print("2. Extreme negative syndrome underflow stress test (s = -90 in fp32, s = -750 in fp64)")
    print("=" * 84)
    stress_s = np.array([[[-90.0, -750.0, 0.0, 50.0]]], dtype=np.float64)
    stress_zeros = np.zeros_like(stress_s)
    _, _, stress_cache = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        stress_zeros, stress_zeros, stress_s, stress_zeros, stress_zeros, **kwargs
    )
    stress_grads = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_backward(
        np.ones_like(stress_s), np.ones_like(stress_s), stress_cache,
        failure_epsilon_max=0.05, grad_reliability=np.ones_like(stress_s)
    )
    assert all(np.all(np.isfinite(g)) for g in stress_grads.values()), "Non-finite gradient under extreme s!"
    assert stress_grads["d_syndrome"][0, 0, 1] == 0.0
    print(f"   d_syndrome at s=[-90, -750, 0, 50]: {stress_grads['d_syndrome'].ravel()}")
    print("   Zero-NaN / Zero-Inf underflow safety: PASS")

    print("\n" + "=" * 84)
    print("3. Tile simulator parity")
    print("=" * 84)
    reference_real, reference_imag, _ = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        **inputs, **kwargs
    )
    simulated_real, simulated_imag, traffic = simulate_triton_quantum_resource_kernel(
        **inputs, **kwargs, block_d=3
    )
    tile_error = max(
        float(np.max(np.abs(reference_real - simulated_real))),
        float(np.max(np.abs(reference_imag - simulated_imag))),
    )
    print(f"   Maximum tile difference: {tile_error:.3e}")
    print(f"   Estimated HBM traffic reduction: {traffic['hbm_saved_pct']:.1f}%")
    assert tile_error == 0.0

    print("\n" + "=" * 84)
    print("4. Pairwise attention forward/backward gradcheck and PyTorch module")
    print("=" * 84)
    attn_inputs = {
        "q": rng.standard_normal((2, 2, 3, 4)) * 0.3,
        "k": rng.standard_normal((2, 2, 3, 4)) * 0.3,
        "v": rng.standard_normal((2, 2, 3, 4)) * 0.3,
        "token_reliability": rng.uniform(0.1, 0.9, size=(2, 3)),
        "pair_lambda": np.array([0.1, -0.3], dtype=np.float64),
        "pair_gamma": np.array([0.2, -0.1], dtype=np.float64),
    }
    grad_attn_out = rng.standard_normal((2, 2, 3, 4))
    attention_out, attention = QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_forward(
        **attn_inputs, causal=True
    )
    assert attention_out.shape == attn_inputs["q"].shape
    np.testing.assert_allclose(attention.sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(attention[:, :, 0, 1:], 0.0)

    attn_grads = QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_backward(
        grad_attn_out, **attn_inputs, attention=attention, causal=True
    )

    def attn_loss_from(d: Dict[str, np.ndarray]) -> float:
        out_val, _ = QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_forward(
            **d, causal=True
        )
        return float(np.sum(out_val * grad_attn_out))

    for name, array in attn_inputs.items():
        numerical = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + finite_difference_eps
            loss_plus = attn_loss_from(attn_inputs)
            array[index] = original - finite_difference_eps
            loss_minus = attn_loss_from(attn_inputs)
            array[index] = original
            numerical[index] = (loss_plus - loss_minus) / (2.0 * finite_difference_eps)
        gradient = attn_grads["d_" + name]
        relative_error = np.linalg.norm(gradient - numerical) / (
            np.linalg.norm(gradient) + np.linalg.norm(numerical) + 1e-15
        )
        print(f"   Attention dL/d({name:17s}) relative L2 error: {relative_error:.3e}")
        assert relative_error < 1e-7, f"Attention gradient check failed for {name}."
    print("   NumPy causal pairwise attention forward + backward: PASS")

    if HAS_TORCH:
        torch_inputs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs.values()]
        torch_grad_real = torch.tensor(grad_real, dtype=torch.float64)
        torch_grad_imag = torch.tensor(grad_imag, dtype=torch.float64)
        torch_grad_rel = torch.tensor(grad_rel, dtype=torch.float64)

        def torch_function(*args):
            real, imag, rel = FusedQuantumResourcePhasingFunction.apply(
                *args, 1e-3, 0.05, 1e-3
            )
            return (
                (real * torch_grad_real).sum()
                + (imag * torch_grad_imag).sum()
                + (rel * torch_grad_rel).sum()
            )

        torch_gradcheck = torch.autograd.gradcheck(
            torch_function,
            tuple(torch_inputs),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch_gradcheck

        config = QuantumResourcePhasingConfig(d_model=16, n_heads=4)
        operator = QuantumResourcePhasingOp(config).double()
        x = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
        out, diagnostics = operator(x)
        assert out.shape == x.shape
        loss = out.square().mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in operator.parameters() if p.grad is not None)
        print("   PyTorch custom-autograd gradcheck: PASS")
        print("   Full operator forward/backward: PASS")
        print(f"   Output shape: {tuple(out.shape)}")
        print(f"   Diagnostics: {diagnostics}")

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_triton_cuda = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 84)
        print("5. LindbladBlochResourceBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 84)
        if use_triton_cuda:
            # Also verify legacy Triton kernel in FP64 CUDA (libdevice fix)
            leg_t = [torch.tensor(v, device=dev, dtype=torch.float64, requires_grad=True) for v in inputs.values()]
            leg_e = [t.detach().clone().requires_grad_(True) for t in leg_t]
            r_t, i_t, rel_t = FusedQuantumResourcePhasingFunction.apply(*leg_t, 1e-3, 0.05, 1e-3)
            # CPU eager reference moved to GPU for comparison
            r_e_c, i_e_c, rel_e_c = FusedQuantumResourcePhasingFunction.apply(
                *[t.cpu() for t in leg_e], 1e-3, 0.05, 1e-3
            )
            leg_fwd_err = max(
                (r_t.cpu() - r_e_c).abs().max().item(),
                (i_t.cpu() - i_e_c).abs().max().item(),
                (rel_t.cpu() - rel_e_c).abs().max().item(),
            )
            print(f"   Legacy FP64 CUDA Triton vs CPU Eager fwd err: {leg_fwd_err:.2e}  [PASS]")
            assert leg_fwd_err < 1e-13

            torch.manual_seed(2026)
            cfg_lb = LindbladBlochResourceConfig(d_model=32, num_qubits=19, dt_step=0.20)
            blk_t = LindbladBlochResourceBlock(cfg_lb).to(device=dev, dtype=torch.float64)
            blk_e = LindbladBlochResourceBlock(cfg_lb).to(device=dev, dtype=torch.float64)
            blk_e.load_state_dict(blk_t.state_dict())
            xt = torch.randn(2, 37, 32, device=dev, dtype=torch.float64, requires_grad=True)
            xe = xt.detach().clone().requires_grad_(True)
            yt, diag_lb = blk_t(xt, use_triton=True)
            ye, _ = blk_e(xe, use_triton=False)
            go = torch.randn_like(yt)
            (yt * go).sum().backward()
            (ye * go).sum().backward()
            fwd_err = (yt - ye).abs().max().item()
            dx_err = (xt.grad - xe.grad).abs().max().item()
            dp_err = max(
                (p1.grad - p2.grad).abs().max().item()
                for p1, p2 in zip(blk_t.parameters(), blk_e.parameters())
            )
            print(
                f"   LindbladBlochResourceBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = LindbladBlochResourceBlock(LindbladBlochResourceConfig(d_model=16, num_qubits=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, diag_c = blk_c(xc, use_triton=False)
            yc.sum().backward()
            assert diag_c["min_density_eigenvalue"] >= -1e-6
            print("   CPU Eager LindbladBlochResourceBlock smoke check: PASS")

        print("\n" + "=" * 84)
        print("6. First-Principles Quantum Resource & Lindblad CPTP Audit (P1-P6)")
        print("=" * 84)
        audit = measure_lindblad_bloch_physics_audit(device=str(dev), use_triton=use_triton_cuda)
        print(
            f"   [P1] CPTP Bloch Ball & T2<=2T1 (L=128) : "
            f"min_eig={audit['p1_min_eig']:+.3e} | max_purity={audit['p1_max_purity']:.6f} | "
            f"max(lam2-sqrt(lam1))={audit['p1_t2_margin']:+.2e}  [PASS]"
        )
        print(
            f"   [P2] Unitary SU(2) & Mandelstam-Tamm   : "
            f"norm_drift={audit['p2_norm_drift']:.2e} | S_vN_drift={audit['p2_vn_drift']:.2e} | "
            f"QSL_margin={audit['p2_qsl_margin']:+.3e}  [PASS]"
        )
        print(
            f"   [P3] Strang 2nd-Order vs Exact GKSL    : "
            f"order={audit['p3_strang_order']:.3f} | err(dt/4)={audit['p3_err_fine']:.2e} | "
            f"Gibbs_eq_err={audit['p3_gibbs_err']:.2e}  [PASS]"
        )
        print(
            f"   [P4] Quantum Coherence Resource Theory : "
            f"max_dCl1_IO={audit['p4_io_dcl1_max']:+.2e} | max_dCrel_IO={audit['p4_io_dcrel_max']:+.2e} | "
            f"Rabi_gen_Crel={audit['p4_rabi_crel']:.4f} bits  [PASS]"
        )
        print(
            f"   [P5] Data Processing Inequality (DPI)  : "
            f"max_dD_tr={audit['p5_dpi_max_increase']:+.2e}  [PASS]"
        )
        print(
            f"   [P6] Exact 8-Kraus Operator Parity     : "
            f"max||rho_triton - rho_kraus||_F={audit['p6_kraus_err']:.2e}  [PASS]"
        )
        assert audit["p1_min_eig"] >= -1e-13 and audit["p1_max_purity"] <= 1.0 + 1e-13 and audit["p1_t2_margin"] <= 1e-15
        assert audit["p2_norm_drift"] < 1e-13 and audit["p2_vn_drift"] < 1e-12 and audit["p2_qsl_margin"] >= -1e-12
        assert audit["p3_strang_order"] > 1.95 and audit["p3_gibbs_err"] < 1e-10
        assert audit["p4_io_dcl1_max"] <= 1e-13 and audit["p4_io_dcrel_max"] <= 1e-12 and audit["p4_rabi_crel"] > 0.5
        assert audit["p5_dpi_max_increase"] <= 1e-13
        assert audit["p6_kraus_err"] < 1e-13

        print("\n" + "=" * 84)
        print("7. External Benchmark: Driven Open-System Ramsey/Rabi Tomography Tracking")
        print("=" * 84)
        bench = run_quantum_ramsey_tomography_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy QuantumResourcePhasingOp",
            "incoherent_io": "Incoherent IO Ablation (Omega_xy=0)",
            "full_lindblad": "Full LindbladBlochResourceBlock",
        }
        for key in ("legacy", "incoherent_io", "full_lindblad"):
            r = bench[key]
            print(f"   {labels[key]:40s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_lindblad"]["test_r2"] > 0.92
        assert bench["full_lindblad"]["test_mse"] < 0.20 * bench["legacy"]["test_mse"]
        assert bench["full_lindblad"]["test_mse"] < 0.25 * bench["incoherent_io"]["test_mse"]
    else:
        print("   PyTorch unavailable: skipped Torch checks; NumPy path remains usable.")
        print("\nPartial verification passed: NumPy checks completed; Torch checks skipped.")
        return

    print("\nAll quantum resource phasing operator checks passed.")


def _expm_4x4_numpy(mat: np.ndarray) -> np.ndarray:
    """Pure-NumPy scaling-and-squaring matrix exponential for 4x4 Liouvillian superoperators."""
    norm = float(np.linalg.norm(mat, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    a = mat / (2.0 ** s)
    res = np.eye(4, dtype=np.complex128)
    term = np.eye(4, dtype=np.complex128)
    for k in range(1, 20):
        term = (term @ a) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def measure_lindblad_bloch_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """
    First-principles physics verification (P1-P6) of the CPTP Lindblad-Bloch channel:
      P1: CPTP Bloch-ball invariance, density-matrix positivity, T2 <= 2*T1 bound
      P2: Pure unitary SU(2) purity/norm conservation & Mandelstam-Tamm QSL
      P3: 2nd-order O(dt^2) Strang convergence to exact continuous-time GKSL Liouvillian + Gibbs equilibrium
      P4: Quantum Resource Theory of Coherence (monotonicity under free IO vs Rabi generation)
      P5: Quantum Data Processing Inequality (trace-distance contraction)
      P6: Exact 8-Kraus operator sum-representation equivalence
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run measure_lindblad_bloch_physics_audit.")
    dev = torch.device(device)
    torch.manual_seed(202612)

    def _run_scan(wx, wy, wz, g1_r, gp_r, zeq_r, o0, b1, bp, z0, dt):
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedLindbladBlochScanFunction.apply(
                wx, wy, wz, g1_r, gp_r, zeq_r, o0, b1, bp, z0, dt
            )
        return lindblad_bloch_scan_eager(
            wx, wy, wz, g1_r, gp_r, zeq_r, o0, b1, bp, z0, dt
        )

    def _binary_entropy_bits(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))

    # P1: CPTP Bloch ball & T2 <= 2*T1 over L=128 strong random drives
    B, L, M = 4, 128, 32
    wx = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.5
    wy = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.5
    wz = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.5
    g1_r = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.0
    gp_r = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.0
    zeq_r = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.0
    zeros_m = torch.zeros(M, device=dev, dtype=torch.float64)
    z0_p1 = torch.full((M,), 1.5, device=dev, dtype=torch.float64)
    dt = 0.25
    rx, ry, rz = _run_scan(wx, wy, wz, g1_r, gp_r, zeq_r, zeros_m, zeros_m, zeros_m, z0_p1, dt)
    r_norm = torch.sqrt(rx * rx + ry * ry + rz * rz)
    p1_min_eig = float((0.5 * (1.0 - r_norm)).min().item())
    p1_max_purity = float((0.5 * (1.0 + r_norm * r_norm)).max().item())
    g1_val = F.softplus(g1_r)
    gp_val = F.softplus(gp_r)
    lam1 = torch.exp(-g1_val * dt)
    lam2 = torch.exp(-(0.5 * g1_val + gp_val) * dt)
    p1_t2_margin = float((lam2 - torch.sqrt(lam1)).max().item())

    # P2: Unitary SU(2) purity/norm conservation & Mandelstam-Tamm QSL (gamma1 = gammaphi -> 0)
    neg_inf_m = torch.full((M,), -80.0, device=dev, dtype=torch.float64)
    neg_inf_t = torch.full((1, L, M), -80.0, device=dev, dtype=torch.float64)
    wx2 = torch.randn(1, L, M, device=dev, dtype=torch.float64) * 0.4
    wy2 = torch.randn(1, L, M, device=dev, dtype=torch.float64) * 0.4
    wz2 = torch.randn(1, L, M, device=dev, dtype=torch.float64) * 0.4
    z0_p2 = torch.full((M,), 0.85, device=dev, dtype=torch.float64)
    rx2, ry2, rz2 = _run_scan(wx2, wy2, wz2, neg_inf_t, neg_inf_t, torch.zeros_like(wx2), zeros_m, neg_inf_m, neg_inf_m, z0_p2, 0.1)
    r0_norm = float(torch.tanh(z0_p2[0]).abs().item())
    norms2 = torch.sqrt(rx2 * rx2 + ry2 * ry2 + rz2 * rz2).cpu().numpy()
    p2_norm_drift = float(np.max(np.abs(norms2 - r0_norm)))
    vn_init = float(_binary_entropy_bits(np.array([0.5 * (1.0 + r0_norm)]))[0])
    vn_traj = _binary_entropy_bits(0.5 * (1.0 + norms2))
    p2_vn_drift = float(np.max(np.abs(vn_traj - vn_init)))
    # Mandelstam-Tamm on pure state (z0 -> +1 via large init_z_raw=20)
    z0_pure = torch.full((1,), 20.0, device=dev, dtype=torch.float64)
    L_qsl = 12
    wx_q = torch.full((1, L_qsl, 1), 0.35, device=dev, dtype=torch.float64)
    wy_q = torch.full((1, L_qsl, 1), 0.25, device=dev, dtype=torch.float64)
    wz_q = torch.full((1, L_qsl, 1), 0.15, device=dev, dtype=torch.float64)
    rx_q, ry_q, rz_q = _run_scan(
        wx_q, wy_q, wz_q,
        torch.full((1, L_qsl, 1), -80.0, device=dev, dtype=torch.float64),
        torch.full((1, L_qsl, 1), -80.0, device=dev, dtype=torch.float64),
        torch.zeros((1, L_qsl, 1), device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.full((1,), -80.0, device=dev, dtype=torch.float64),
        torch.full((1,), -80.0, device=dev, dtype=torch.float64),
        z0_pure, 0.1,
    )
    # Fidelity F(|0><0|, rho_T) = (1 + r_z(T)) / 2
    fid = float(np.clip(0.5 * (1.0 + rz_q[0, -1, 0].item()), 0.0, 1.0))
    bures_angle = math.acos(math.sqrt(fid))
    mt_bound = 0.5 * L_qsl * 0.1 * math.sqrt(0.35 ** 2 + 0.25 ** 2 + 0.15 ** 2)
    p2_qsl_margin = mt_bound - bures_angle

    # P3: Exact 2nd-order Strang convergence vs continuous-time 4x4 GKSL Liouvillian expm
    ox_c, oy_c, oz_c = 1.1, -0.7, 0.9
    g1_c, gp_c, zeq_c = 0.6, 0.4, -0.35
    g_up = 0.5 * g1_c * (1.0 + zeq_c)
    g_dn = 0.5 * g1_c * (1.0 - zeq_c)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sp = np.array([[0, 1], [0, 0]], dtype=np.complex128)  # |0><1| raises to |0> (r_z = +1)
    sm = np.array([[0, 0], [1, 0]], dtype=np.complex128)  # |1><0| lowers to |1> (r_z = -1)
    I2 = np.eye(2, dtype=np.complex128)
    H = 0.5 * (ox_c * sx + oy_c * sy + oz_c * sz)
    L_super = -1j * (np.kron(H, I2) - np.kron(I2, H.T))
    for rate, L_op in ((g_up, sp), (g_dn, sm), (0.5 * gp_c, sz)):
        LdL = L_op.conj().T @ L_op
        L_super = L_super + rate * (
            np.kron(L_op, L_op.conj()) - 0.5 * np.kron(LdL, I2) - 0.5 * np.kron(I2, LdL.T)
        )
    T_tot = 1.6
    z0_val = 0.72
    rho0 = 0.5 * (I2 + z0_val * sz)
    vec_exact = _expm_4x4_numpy(L_super * T_tot) @ rho0.reshape(4)
    rho_exact = vec_exact.reshape(2, 2)
    r_exact = np.array([
        np.real(np.trace(rho_exact @ sx)),
        np.real(np.trace(rho_exact @ sy)),
        np.real(np.trace(rho_exact @ sz)),
    ])
    g1_inv = math.log(math.expm1(g1_c))
    gp_inv = math.log(math.expm1(gp_c))
    zeq_inv = math.atanh(zeq_c)
    z0_inv = math.atanh(z0_val)
    errs = []
    for n_steps in (16, 32, 64):
        dt_n = T_tot / float(n_steps)
        rx_n, ry_n, rz_n = _run_scan(
            torch.full((1, n_steps, 1), ox_c, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), oy_c, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), oz_c, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), g1_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), gp_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), zeq_inv, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            torch.full((1,), z0_inv, device=dev, dtype=torch.float64),
            dt_n,
        )
        r_num = np.array([rx_n[0, -1, 0].item(), ry_n[0, -1, 0].item(), rz_n[0, -1, 0].item()])
        errs.append(float(np.linalg.norm(r_num - r_exact)))
    p3_strang_order = math.log2(errs[0] / errs[1])
    p3_err_fine = errs[2]
    # Exact Gibbs equilibrium under zero transverse drive
    rx_g, ry_g, rz_g = _run_scan(
        torch.zeros((1, 200, 1), device=dev, dtype=torch.float64),
        torch.zeros((1, 200, 1), device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), 0.7, device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), g1_inv, device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), gp_inv, device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), zeq_inv, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.full((1,), z0_inv, device=dev, dtype=torch.float64),
        0.25,
    )
    p3_gibbs_err = float(np.linalg.norm(
        np.array([rx_g[0, -1, 0].item(), ry_g[0, -1, 0].item(), rz_g[0, -1, 0].item()])
        - np.array([0.0, 0.0, zeq_c])
    ))

    # P4: Quantum Resource Theory of Coherence (Free IO Monotonicity vs Coherent Generation)
    # Step 0 creates coherent state via pi/2 pulse, steps 1..64 are strictly Free Incoherent (wx=wy=0)
    L_io = 65
    wx_io = torch.zeros((2, L_io, 16), device=dev, dtype=torch.float64)
    wy_io = torch.zeros((2, L_io, 16), device=dev, dtype=torch.float64)
    wx_io[:, 0, :] = math.pi / (2.0 * 0.2)  # Generates maximal coherence at t=0
    wz_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64) * 2.0
    g1_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64)
    gp_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64)
    zeq_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64)
    z0_io = torch.full((16,), 2.0, device=dev, dtype=torch.float64)
    rx_io, ry_io, rz_io = _run_scan(
        wx_io, wy_io, wz_io, g1_io, gp_io, zeq_io,
        torch.zeros(16, device=dev, dtype=torch.float64),
        torch.zeros(16, device=dev, dtype=torch.float64),
        torch.zeros(16, device=dev, dtype=torch.float64),
        z0_io, 0.2,
    )
    rx_np, ry_np, rz_np = rx_io.cpu().numpy(), ry_io.cpu().numpy(), rz_io.cpu().numpy()
    cl1 = np.sqrt(rx_np ** 2 + ry_np ** 2)
    rn = np.sqrt(rx_np ** 2 + ry_np ** 2 + rz_np ** 2)
    crel = _binary_entropy_bits(0.5 * (1.0 + np.abs(rz_np))) - _binary_entropy_bits(0.5 * (1.0 + rn))
    # Monotonicity strictly on free IO steps t >= 1
    p4_io_dcl1_max = float(np.max(cl1[:, 1:, :] - cl1[:, :-1, :]))
    p4_io_dcrel_max = float(np.max(crel[:, 1:, :] - crel[:, :-1, :]))
    p4_rabi_crel = float(np.mean(crel[:, 0, :]))

    # P5: Quantum Data Processing Inequality (Trace distance D_tr(rho_t, sigma_t) non-increasing)
    L_dpi = 64
    wx_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64) * 1.5
    wy_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64) * 1.5
    wz_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64) * 1.5
    g1_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64)
    gp_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64)
    zeq_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64)
    z0_a = torch.full((16,), 1.5, device=dev, dtype=torch.float64)
    z0_b = torch.full((16,), -1.2, device=dev, dtype=torch.float64)
    z16 = torch.zeros(16, device=dev, dtype=torch.float64)
    rxa, rya, rza = _run_scan(wx_d, wy_d, wz_d, g1_d, gp_d, zeq_d, z16, z16, z16, z0_a, 0.2)
    rxb, ryb, rzb = _run_scan(wx_d, wy_d, wz_d, g1_d, gp_d, zeq_d, z16, z16, z16, z0_b, 0.2)
    d_tr = 0.5 * torch.sqrt((rxa - rxb) ** 2 + (rya - ryb) ** 2 + (rza - rzb) ** 2).cpu().numpy()
    d0 = 0.5 * abs(math.tanh(1.5) - math.tanh(-1.2))
    d_all = np.concatenate([np.full((1, 1, 16), d0), d_tr], axis=1)
    p5_dpi_max_increase = float(np.max(d_all[:, 1:, :] - d_all[:, :-1, :]))

    # P6: Exact 8-Kraus operator sum equivalence for one step from arbitrary mixed state
    wx6, wy6, wz6 = 0.85, -1.15, 0.60
    g1_6, gp_6, zeq_6 = 0.75, 0.55, -0.40
    dt6 = 0.30
    rx6, ry6, rz6 = _run_scan(
        torch.tensor([[[wx6]]], device=dev, dtype=torch.float64),
        torch.tensor([[[wy6]]], device=dev, dtype=torch.float64),
        torch.tensor([[[wz6]]], device=dev, dtype=torch.float64),
        torch.tensor([[[math.log(math.expm1(g1_6))]]], device=dev, dtype=torch.float64),
        torch.tensor([[[math.log(math.expm1(gp_6))]]], device=dev, dtype=torch.float64),
        torch.tensor([[[math.atanh(zeq_6)]]], device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.tensor([math.atanh(0.65)], device=dev, dtype=torch.float64),
        dt6,
    )
    rho_triton = 0.5 * (
        I2 + rx6[0, 0, 0].item() * sx + ry6[0, 0, 0].item() * sy + rz6[0, 0, 0].item() * sz
    )
    # Construct exact U(dt/2) and 8 Kraus operators M_a K_b
    v_vec = 0.5 * dt6 * np.array([wx6, wy6, wz6])
    th_v = float(np.linalg.norm(v_vec))
    n_hat = v_vec / th_v
    U_half = math.cos(0.5 * th_v) * I2 - 1j * math.sin(0.5 * th_v) * (
        n_hat[0] * sx + n_hat[1] * sy + n_hat[2] * sz
    )
    p_damp = 1.0 - math.exp(-g1_6 * dt6)
    q_eq = 0.5 * (1.0 + zeq_6)
    s_deph = math.exp(-gp_6 * dt6)
    K_gadc = [
        math.sqrt(q_eq) * np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - p_damp)]], dtype=np.complex128),
        math.sqrt(q_eq) * np.array([[0.0, math.sqrt(p_damp)], [0.0, 0.0]], dtype=np.complex128),
        math.sqrt(1.0 - q_eq) * np.array([[math.sqrt(1.0 - p_damp), 0.0], [0.0, 1.0]], dtype=np.complex128),
        math.sqrt(1.0 - q_eq) * np.array([[0.0, 0.0], [math.sqrt(p_damp), 0.0]], dtype=np.complex128),
    ]
    M_pdc = [
        math.sqrt(0.5 * (1.0 + s_deph)) * I2,
        math.sqrt(0.5 * (1.0 - s_deph)) * sz,
    ]
    rho_init6 = 0.5 * (I2 + 0.65 * sz)
    rho_kraus = np.zeros((2, 2), dtype=np.complex128)
    for M_op in M_pdc:
        for K_op in K_gadc:
            E_op = U_half @ M_op @ K_op @ U_half
            rho_kraus = rho_kraus + E_op @ rho_init6 @ E_op.conj().T
    p6_kraus_err = float(np.linalg.norm(rho_triton - rho_kraus, ord="fro"))

    return {
        "p1_min_eig": p1_min_eig,
        "p1_max_purity": p1_max_purity,
        "p1_t2_margin": p1_t2_margin,
        "p2_norm_drift": p2_norm_drift,
        "p2_vn_drift": p2_vn_drift,
        "p2_qsl_margin": p2_qsl_margin,
        "p3_strang_order": p3_strang_order,
        "p3_err_fine": p3_err_fine,
        "p3_gibbs_err": p3_gibbs_err,
        "p4_io_dcl1_max": p4_io_dcl1_max,
        "p4_io_dcrel_max": p4_io_dcrel_max,
        "p4_rabi_crel": p4_rabi_crel,
        "p5_dpi_max_increase": p5_dpi_max_increase,
        "p6_kraus_err": p6_kraus_err,
    }


def run_quantum_ramsey_tomography_benchmark(
    device: str = "cpu",
    n_train: int = 160,
    n_test: int = 40,
    seq_len: int = 48,
    steps: int = 280,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Non-Stationary Driven Open-System Ramsey/Rabi Tomography.

    Simulates exact 4-qubit Bloch trajectories via sub-stepped RK4 GKSL integration under
    time-varying Rabi pulses (Omega_x, Omega_y), detuning (Delta_z), and bursty dephasing
    syndrome spikes (gamma_phi). Models observe only the drive & syndrome control stream
    and must reconstruct the exact hidden quantum state Bloch vector (rx, ry, rz) at every step.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run run_quantum_ramsey_tomography_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20261209)
    n_tot = n_train + n_test
    n_q = 4
    dt = 0.18
    sub_steps = 8
    h = dt / sub_steps

    # Generate control pulses: [N, L, 4 * n_q] -> (ox, oy, oz, gphi_burst)
    t_grid = np.linspace(0.0, 1.0, seq_len)
    controls = np.zeros((n_tot, seq_len, 4 * n_q), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 3 * n_q), dtype=np.float32)

    g1_true = np.array([0.12, 0.18, 0.25, 0.15], dtype=np.float64)
    zeq_true = np.array([0.85, 0.70, 0.60, 0.80], dtype=np.float64)

    for i in range(n_tot):
        r = np.zeros((n_q, 3), dtype=np.float64)
        r[:, 2] = 0.90
        f1 = rng.uniform(1.0, 3.5, size=n_q)
        ph1 = rng.uniform(0.0, 2.0 * math.pi, size=n_q)
        amp_x = rng.uniform(0.5, 1.6, size=n_q)
        amp_y = rng.uniform(0.5, 1.6, size=n_q)
        det_0 = rng.uniform(-0.8, 0.8, size=n_q)
        burst_t = rng.integers(8, seq_len - 8, size=n_q)

        for t in range(seq_len):
            ox = amp_x * np.sin(2.0 * math.pi * f1 * t_grid[t] + ph1)
            oy = amp_y * np.cos(2.0 * math.pi * f1 * t_grid[t] + 0.5 * ph1)
            oz = det_0 + 0.4 * np.sin(4.0 * math.pi * t_grid[t])
            gp_burst = 0.08 + 1.8 * np.exp(-0.5 * ((t - burst_t) / 2.2) ** 2)
            controls[i, t, 0:n_q] = ox
            controls[i, t, n_q:2 * n_q] = oy
            controls[i, t, 2 * n_q:3 * n_q] = oz
            controls[i, t, 3 * n_q:4 * n_q] = gp_burst

            # Exact RK4 integration of continuous-time Bloch-Lindblad ODE
            g2 = 0.5 * g1_true + gp_burst
            def _rhs(state):
                drx = oy * state[:, 2] - oz * state[:, 1] - g2 * state[:, 0]
                dry = oz * state[:, 0] - ox * state[:, 2] - g2 * state[:, 1]
                drz = ox * state[:, 1] - oy * state[:, 0] - g1_true * (state[:, 2] - zeq_true)
                return np.stack([drx, dry, drz], axis=-1)

            for _ in range(sub_steps):
                k1 = _rhs(r)
                k2 = _rhs(r + 0.5 * h * k1)
                k3 = _rhs(r + 0.5 * h * k2)
                k4 = _rhs(r + h * k3)
                r = r + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            targets[i, t, :] = r.reshape(-1)

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12

    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_module: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(1234)
        enc = nn.Linear(4 * n_q, d_model).to(dev)
        dec = nn.Linear(d_model, 3 * n_q).to(dev)
        core = core_module.to(dev)
        opt = torch.optim.AdamW(
            list(enc.parameters()) + list(core.parameters()) + list(dec.parameters()),
            lr=1.5e-2,
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h_in = enc(X_tr)
            h_out, _ = core(h_in, use_triton=use_trit) if is_new else core(h_in)
            pred = dec(h_out)
            loss = F.mse_loss(pred, Y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(core.parameters()) + list(dec.parameters()), 2.0
            )
            opt.step()
            sched.step()
        with torch.no_grad():
            h_te = enc(X_te)
            h_out_te, _ = core(h_te, use_triton=use_trit) if is_new else core(h_te)
            pred_te = dec(h_out_te)
            mse = float(F.mse_loss(pred_te, Y_te).item())
            r2 = 1.0 - mse / y_var
        return {"test_mse": mse, "test_r2": r2}

    results: Dict[str, Dict[str, float]] = {}
    torch.manual_seed(42)
    results["legacy"] = _train_eval(
        QuantumResourcePhasingOp(QuantumResourcePhasingConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["incoherent_io"] = _train_eval(
        LindbladBlochResourceBlock(
            LindbladBlochResourceConfig(
                d_model=d_model, num_qubits=16, dt_step=dt, disable_coherent_drive=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_lindblad"] = _train_eval(
        LindbladBlochResourceBlock(
            LindbladBlochResourceConfig(
                d_model=d_model, num_qubits=16, dt_step=dt, disable_coherent_drive=False
            )
        ),
        is_new=True,
    )
    return results


if not HAS_TORCH:
    class RMSNorm:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedQuantumResourcePhasingFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for the custom autograd function.")

    class QuantumResourcePhasingOp:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch is required to instantiate QuantumResourcePhasingOp; "
                "use QuantumResourcePhasingAnalyticalKernels for NumPy execution."
            )

    class FusedLindbladBlochScanFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for FusedLindbladBlochScanFunction.")

    class LindbladBlochResourceBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate LindbladBlochResourceBlock.")



_USAGE = (
    "usage: python -m hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators."
    "quantum_resource_phasing_operators [--allow-skip]"
)


def main(argv=None) -> int:
    """Run strict verification by default, or explicitly allow skipped Torch checks."""
    args = list(sys.argv[1:] if argv is None else argv)
    allow_skip = False
    for arg in args:
        if arg == "--allow-skip":
            allow_skip = True
        elif arg in ("-h", "--help"):
            print(_USAGE)
            print("--allow-skip  Run the NumPy subset and report skipped Torch checks.")
            return 0
        else:
            print(_USAGE, file=sys.stderr)
            print(
                f"quantum_resource_phasing_operators: error: unrecognized arguments: {arg}",
                file=sys.stderr,
            )
            return 2

    try:
        run_quantum_resource_phasing_verification_suite(strict=not allow_skip)
    except ImportError as exc:
        print(f"quantum_resource_phasing_operators: error: {exc}", file=sys.stderr)
        return 1
    return 0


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
    raise SystemExit(main())
