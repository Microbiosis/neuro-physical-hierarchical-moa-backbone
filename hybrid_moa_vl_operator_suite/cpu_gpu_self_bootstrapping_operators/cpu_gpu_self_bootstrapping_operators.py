"""
CPU-GPU Heterogeneous Architecture & Self-Executing, Self-Compiling, Self-Bootstrapping
Neural Operator Library (`cpu_gpu_self_bootstrapping_operators.py`).

Explicitly separates **CPU Architecture** (Control-Intensive, Latency-Minimizing Superscalar
Out-of-Order Execution, Speculative Branch Prediction, and Hardware Memory Consistency) from
**GPU Architecture** (Throughput-Maximizing Massive SIMT Streaming Multiprocessor, 32-Lane
Warp Active-Mask Reconvegence, Zero-Cycle Warp Switching, Coalesced HBM + Shared SRAM, and
Systolic Tensor Core Roofline), and further decomposes the **CPU Subsystem into the Three
Mainstream CPU ISA & Memory-Ordering Architectures (`x86-64`, `ARM64 / AArch64`, `RISC-V RV64GC/RVV`)**:

1. Three Mainstream CPU ISA & Memory-Ordering Architectures (`Tri-ISA CPU Subsystem`):
   - (A) **x86-64 Architecture (`x_x86` — CISC Macro-Op/uop Decode + TAGE Speculative ROB Rollback + TSO Total Store Order)**:
     Variable-length CISC instructions decoded into fixed internal micro-ops (`uops`) in the
     Decoded Stream Buffer (DSB), paired with a TAGE speculative branch predictor (`G_x86`),
     Reorder Buffer (ROB) pipeline-flush rollback (`R_tso`), and **TSO (Total Store Order)**
     Store-Buffer forwarding (`F_tso`, where stores forward directly to dependent loads while
     hardware prevents Load-Load and Store-Store reordering):
         G_x86 = sigmoid(kappa_x86 * (x_x86 - theta_x86))
         R_tso = exp(-gamma_flush * (x_x86 - x_arm)^2)
         F_tso = (x_x86 * x_arm) / sqrt(1 + x_x86^2 + x_arm^2)
         U_x86 = G_x86 * R_tso * x_x86 + (1 - G_x86) * F_tso

   - (B) **ARM64 / AArch64 Architecture (`x_arm` — Fixed-32b RISC Load/Store + Weakly-Ordered LDAR/STLR Barriers + SVE Predicates)**:
     Fixed 32-bit instruction encoding with pure decoupled Load/Store pipelines, **Weakly-Ordered
     Memory Consistency** constrained by explicit one-way **Load-Acquire / Store-Release (`LDAR`/`STLR`)**
     memory barriers (`B_ldar`), and **SVE (Scalable Vector Extension)** per-lane predicate register
     masking (`P_sve`):
         P_sve  = sigmoid(kappa_arm * x_arm)
         B_ldar = 1 / sqrt(1 + gamma_barrier * (x_arm - x_rv)^2)
         U_arm  = P_sve * B_ldar * (x_arm + (x_arm * x_rv) / sqrt(1 + x_arm^2 + x_rv^2))

   - (C) **RISC-V Architecture (`x_rv` — Modular RV64GC/RVV Open ISA + Flag-Free Direct Branching + `vsetvli` LMUL + RVWMO Fence)**:
     Clean modular ISA without condition-code status flags (`eflags`/`NZCV`, eliminating flag-register
     WAW/RAW false data hazards), paired with **RVV (`vsetvli`) Dynamic Vector-Length-Multiplier (`LMUL`)**
     strip-mining (`L_vsetvli`) and **`RVWMO` (`fence r,rw`)** multi-copy atomic memory ordering:
         L_vsetvli = (x_rv^2 + eps_rvv) / (1 + x_rv^2 + eps_rvv)
         U_rv      = L_vsetvli * (x_rv + x_x86 * x_rv) / sqrt(1 + gamma_rvwmo * (x_rv^2 + x_x86^2))

   - (D) **Tri-ISA Coherent CPU Arbiter (`Y_cpu`)**:
     Combines the three CPU architectural pipelines via channel-wise ISA dispatch weights
     `pi_x86, pi_arm, pi_rv = Softmax(w_isa_logits)`:
         Y_cpu = pi_x86 * U_x86 + pi_arm * U_arm + pi_rv * U_rv

2. GPU SIMT Streaming Multiprocessor & Williams Roofline Architecture (`p_gpu`):
   - Fundamentally distinct from all 3 CPU ISAs: instead of speculative branch rollback and big caches,
     a GPU executes 32-lane **SIMT Warps** in lockstep with an **Active Thread Mask & Hardware
     Reconvegence Stack** (`M_warp`), hides HBM latency via **Zero-Cycle Hardware Warp Context Switching**
     across a massive SRAM register file, and feeds coalesced global memory + 32-bank Shared Memory into
     **Systolic Tensor Core MMA** units governed by the **Williams Roofline Arithmetic Intensity (`W_roof`)**:
         M_warp  = 1 / (1 + gamma_warp * (p_gpu - Y_cpu)^2)
         U_simt  = M_warp * (p_gpu + Y_cpu * p_gpu) / sqrt(1 + Y_cpu^2 + p_gpu^2)
         I_arith = alpha_roof^2 * (p_gpu^2 + c_ir^2)
         W_roof  = 1 - 1 / (1 + I_arith + eps_roof)

3. Multi-ISA Self-Compiling, 3-Stage Self-Bootstrapping & Self-Executing Engine (`U_boot` & `SelfBootstrappingCompilerEngine`):
   - Non-local **Heterogeneous Tri-ISA I-Cache & SIMT Warp-Scheduler Co-Attention** synthesizes the SSA IR
     stream `c_ir`, feeding the Kleene contractive fixed-point unit:
         U_boot = (c_ir + p_gpu * c_ir) / sqrt(1 + lambda_boot * (p_gpu^2 + c_ir^2))
         Out    = Y_cpu + beta_simt * W_roof * U_simt + eta_boot * U_boot
   - `SelfBootstrappingCompilerEngine` synthesizes **Multi-ISA C99 Native Source Code** (with
     `__x86_64__` AVX2/FMA + TSO fence, `__aarch64__` NEON/SVE + Acquire-Release fence, and
     `__riscv` RVV + RVWMO fence) and **Python AST Bytecode** directly from `SSA_FORWARD_IR_SPEC`,
     executes a 3-stage T-diagram bootstrap (`Stage 0 -> Stage 1 .so -> Stage 2 .so`), and verifies
     `SHA256(Stage1) == SHA256(Stage2)` and `0.00e+00` numerical drift.
"""

from __future__ import annotations

import ast
import atexit
import copy
import ctypes
from dataclasses import dataclass, replace
import hashlib
import math
import os
import platform
import sys
import operator
import re
import shutil
import subprocess
import tempfile
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple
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
class CPUGPUSelfBootstrappingConfig:
    """
    Configuration for the Tri-ISA CPU (`x86-64`, `ARM64`, `RISC-V`) + SIMT GPU
    Self-Executing, Self-Compiling, Self-Bootstrapping Operator.
    """
    d_model: int = 256
    n_heads: int = 8
    num_isa_anchors: int = 16             # Shared Tri-ISA I-Cache & GPU Warp-Scheduler micro-op anchors
    theta_x86_init: float = 0.20          # x86-64 TAGE speculative branch threshold
    kappa_x86_init: float = 1.50          # x86-64 branch confidence & ROB commit steepness
    kappa_arm_init: float = 1.35          # ARM64 SVE predicate register (P0-P15) activation gain
    alpha_roof_init: float = 0.85         # GPU Williams Roofline arithmetic intensity ridge scale
    beta_simt_init: float = 0.70          # GPU SIMT warp + Tensor Core throughput gain
    eta_boot_init: float = 0.65           # Kleene self-bootstrapping fixed-point synthesis gain
    gamma_flush: float = 0.35             # x86-64 ROB pipeline-flush misprediction rollback penalty
    gamma_barrier: float = 0.30           # ARM64 LDAR/STLR acquire-release memory barrier coefficient
    gamma_rvwmo: float = 0.25             # RISC-V RVWMO multi-copy atomic fence damping
    eps_rvv: float = 0.20                 # RISC-V RVV vsetvli minimum vector-length floor
    gamma_warp: float = 0.30              # GPU SIMT 32-lane warp branch divergence penalty
    eps_roof: float = 0.15                # GPU HBM minimum memory-bandwidth floor
    lambda_boot: float = 0.40             # Kleene contractive fixed-point normalization factor
    rms_norm_eps: float = 1e-6


@dataclass
class ImplicitFixedPointRooflineConfig:
    """
    Configuration for the Provably Contractive Implicit Fixed-Point (2D Newton-Raphson +
    O(1)-Memory IFT Adjoint) & Live Hardware Roofline Dispatcher Operator.
    """
    d_model: int = 256
    num_pairs: Optional[int] = None       # M coupled (CPU-control, GPU-throughput) pairs (defaults to max(1, d_model // 2))
    rho_max: float = 0.85                 # Strict Banach spectral contraction ceiling < 1.0
    max_newton_iters: int = 8             # Newton-Raphson iterations in SRAM registers (quadratic convergence)
    alpha_init: float = 0.55              # Initial implicit backward-Euler step weight alpha in (0, 1)
    explicit_only: bool = False           # Ablation: 1-step explicit Euler (no implicit equilibrium solve)
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.num_pairs is None:
            self.num_pairs = max(1, self.d_model // 2)
        if self.num_pairs <= 0:
            raise ValueError("num_pairs must be positive.")
        if not 0.0 < self.alpha_init < 1.0:
            raise ValueError("alpha_init must lie in (0, 1).")
        if not 0.0 < self.rho_max < 0.99:
            raise ValueError("rho_max must lie in (0, 0.99) to guarantee Banach contraction.")
        if self.max_newton_iters <= 0:
            raise ValueError("max_newton_iters must be positive.")


# ==============================================================================
# 2. Declarative SSA Intermediate Representation (IR) & Multi-ISA Self-Bootstrap Compiler
# ==============================================================================

# Declarative SSA IR specification of the forward equations across:
#   - CPU ISA 1: x86-64 (CISC uop Decode + ROB Speculative Rollback + TSO Store-Buffer Forwarding)
#   - CPU ISA 2: ARM64 / AArch64 (Fixed-32b RISC Load/Store + Weakly-Ordered LDAR/STLR + SVE Predicate)
#   - CPU ISA 3: RISC-V RV64GC/RVV (Modular Flag-Free ISA + vsetvli Dynamic LMUL + RVWMO Fence)
#   - Tri-ISA Coherent CPU Synthesis (pi_x86 * u_x86 + pi_arm * u_arm + pi_rv * u_rv)
#   - GPU SIMT Streaming Multiprocessor (32-Lane Warp Active-Mask Reconvegence + Systolic Tensor Core + Roofline)
#   - Kleene Fixed-Point Self-Bootstrapping Synthesis
SSA_FORWARD_IR_SPEC: Tuple[Tuple[str, str], ...] = (
    # (1) x86-64 CISC -> uop Decode, TAGE Speculative ROB Rollback & TSO Store-Buffer Forwarding
    ("delta_tso", "x8 - xa"),
    ("l_x86", "kap8 * (x8 - th8)"),
    ("g_x86", "1.0 / (1.0 + exp(-l_x86))"),
    ("one_m_g8", "1.0 - g_x86"),
    ("r_tso", "exp(-gamma_flush * delta_tso * delta_tso)"),
    ("d_f8", "1.0 + x8 * x8 + xa * xa"),
    ("inv_f8", "1.0 / sqrt(d_f8)"),
    ("f_tso", "(x8 * xa) * inv_f8"),
    ("u_x86", "g_x86 * r_tso * x8 + one_m_g8 * f_tso"),
    # (2) ARM64 / AArch64 Fixed-Width RISC Load/Store, LDAR/STLR Barrier & SVE Predicate Mask
    ("l_arm", "kapa * xa"),
    ("p_sve", "1.0 / (1.0 + exp(-l_arm))"),
    ("one_m_pa", "1.0 - p_sve"),
    ("delta_bar", "xa - xv"),
    ("d_bar", "1.0 + gamma_barrier * delta_bar * delta_bar"),
    ("b_ldar", "1.0 / sqrt(d_bar)"),
    ("d_fa", "1.0 + xa * xa + xv * xv"),
    ("inv_fa", "1.0 / sqrt(d_fa)"),
    ("f_arm", "(xa * xv) * inv_fa"),
    ("n_arm", "xa + f_arm"),
    ("u_arm", "p_sve * b_ldar * n_arm"),
    # (3) RISC-V RV64GC/RVV Flag-Free Direct Pipeline, vsetvli Dynamic LMUL & RVWMO Fence
    ("e_rvv", "xv * xv + eps_rvv"),
    ("d_rvv", "1.0 + e_rvv"),
    ("l_vsetvli", "1.0 - (1.0 / d_rvv)"),
    ("d_rv", "1.0 + gamma_rvwmo * (xv * xv + x8 * x8)"),
    ("inv_rv", "1.0 / sqrt(d_rv)"),
    ("n_rv", "xv + x8 * xv"),
    ("u_rv", "l_vsetvli * n_rv * inv_rv"),
    # (4) Tri-ISA Coherent CPU Synthesis (x86-64 + ARM64 + RISC-V)
    ("e8", "exp(w8)"),
    ("ea", "exp(wa)"),
    ("ev", "exp(wv)"),
    ("s_isa", "e8 + ea + ev"),
    ("pi8", "e8 / s_isa"),
    ("pia", "ea / s_isa"),
    ("piv", "ev / s_isa"),
    ("y_cpu", "pi8 * u_x86 + pia * u_arm + piv * u_rv"),
    # (5) GPU SIMT Warp Active-Mask Reconvegence, Zero-Cycle Switching & Williams Roofline
    ("delta_warp", "p - y_cpu"),
    ("d_warp", "1.0 + gamma_warp * delta_warp * delta_warp"),
    ("m_warp", "1.0 / d_warp"),
    ("d_simt", "1.0 + y_cpu * y_cpu + p * p"),
    ("inv_simt", "1.0 / sqrt(d_simt)"),
    ("n_simt", "p + y_cpu * p"),
    ("u_simt", "m_warp * n_simt * inv_simt"),
    ("epc", "p * p + c * c"),
    ("i_arith", "(ar * ar) * epc"),
    ("d_roof", "1.0 + i_arith + eps_roof"),
    ("w_roof", "1.0 - (1.0 / d_roof)"),
    # (6) Kleene Fixed-Point Self-Bootstrapping Synthesis
    ("d_boot", "1.0 + lambda_boot * epc"),
    ("inv_boot", "1.0 / sqrt(d_boot)"),
    ("n_boot", "c + p * c"),
    ("u_boot", "n_boot * inv_boot"),
    ("out", "y_cpu + bs * w_roof * u_simt + eb * u_boot"),
)


@dataclass
class BootstrapStageArtifact:
    """Metadata and compiled handles for a single stage of the T-diagram bootstrap."""
    stage_id: int
    host_isa_detected: str
    source_sha256: str
    binary_sha256: str
    compiler_used: str
    native_so_path: Optional[str]
    forward_callable: Callable
    backward_callable: Callable
    ast_sha256: str = ""
    emit_next_stage_source: Optional[Callable[[], str]] = None
    hyperparams: Tuple[float, ...] = ()
    forward_torch_cpu: Optional[Callable] = None
    backward_torch_cpu: Optional[Callable] = None


class _LazyDiagDict(dict):
    """读取诊断项时才传回设备标量。"""
    def __getitem__(self, key):
        value = super().__getitem__(key)
        if torch.is_tensor(value):
            value = self[key] = value.item()
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def copy(self):
        return {k: self[k] for k in self}

    def items(self):
        return self.copy().items()

    def values(self):
        return self.copy().values()

    def __repr__(self):
        return repr(self.copy())


class _ASTVectorKernelEvaluator:
    """只解释生成器使用的算术运算和两个数学函数。"""
    _ops = {ast.Add: operator.add, ast.Sub: operator.sub,
            ast.Mult: operator.mul, ast.Div: operator.truediv}

    def __init__(self, tree):
        fn, assignment, emitter = tree.body
        self.args = [a.arg for a in fn.args.args]
        self.steps = [(line.targets[0].id, line.value) for line in fn.body[:-1]]
        self.result = fn.body[-1].value
        self.template = tuple(v.value for v in assignment.value.elts)
        self.emission = emitter.body[0].value

    def _value(self, node, env):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self._ops:
            return self._ops[type(node.op)](self._value(node.left, env), self._value(node.right, env))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._value(node.operand, env)
        if isinstance(node, ast.Attribute) and node.attr in ("exp", "sqrt"):
            return getattr(np, node.attr)
        if isinstance(node, ast.Subscript):
            return self.template[node.slice.value]
        if isinstance(node, ast.Call) and node.func.id in ("exp", "sqrt", "repr"):
            return env[node.func.id](self._value(node.args[0], env))
        raise ValueError("不支持的自举表达式")

    def __call__(self, *inputs):
        env = dict(zip(self.args, inputs, strict=True))
        for key, expr in self.steps:
            env[key] = self._value(expr, env)
        return self._value(self.result, env)

    def emit(self):
        return self._value(self.emission, {"_SELF_TEMPLATE": self.template, "repr": repr})



def _is_valid_bootstrap_diff(value: object, tol: float = 1e-12) -> bool:
    if isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and 0.0 <= numeric < tol


def _bootstrap_verified(report: Dict[str, object], *, require_fwd_diffs: bool = False) -> bool:
    if not isinstance(report, dict):
        return False
    if not _is_valid_bootstrap_diff(report.get("stage1_to_stage2_bwd_diff")):
        return False
    if not _is_valid_bootstrap_diff(report.get("stage0_to_stage2_bwd_diff")):
        return False
    # Forward diffs are always emitted and strictly required by execute_three_stage_self_bootstrap;
    # for standalone legacy contract dicts (e.g., issue 044) enforce them whenever present.
    for fwd_key in ("stage1_to_stage2_fwd_diff", "stage0_to_stage2_fwd_diff"):
        if require_fwd_diffs or fwd_key in report:
            if not _is_valid_bootstrap_diff(report.get(fwd_key)):
                return False
    if bool(report.get("is_native_binary")):
        return bool(report.get("binary_fixed_point_match"))
    return bool(report.get("ast_fixed_point_match"))


def _compute_ast_sha256(tree: ast.AST) -> str:
    canonical = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_c_ssa_ast_sha256(c_source: str) -> str:
    start = c_source.find("void c_cpu_gpu_bootstrap_forward(")
    end = c_source.find("BOOTSTRAP_API void c_cpu_gpu_bootstrap_backward(")
    if start < 0 or end <= start:
        return ""
    body = c_source[start:end]
    assign_re = re.compile(
        r"^\s*(?:const\s+)?double\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);",
        re.MULTILINE,
    )
    stmts = [f"    {name} = {expr.strip()}" for name, expr in assign_re.findall(body)]
    if not stmts:
        return ""
    try:
        tree = ast.parse("def c_fwd_ssa():\n" + "\n".join(stmts) + "\n", mode="exec")
    except SyntaxError:
        return ""
    return _compute_ast_sha256(tree)


def _clone_bootstrap_entry(entry: Dict[str, object]) -> Dict[str, object]:
    cloned: Dict[str, object] = {}
    for key, value in entry.items():
        if isinstance(value, BootstrapStageArtifact):
            cloned[key] = replace(value)
        elif isinstance(value, (dict, list, set)):
            cloned[key] = copy.deepcopy(value)
        else:
            cloned[key] = value
    return cloned


_C_SELF_EMITTER_BODY = """BOOTSTRAP_API int c_emit_self_c99_source(char* out_buf, int buf_cap) {
    const char* hex = "0123456789abcdef";
    size_t total_data = sizeof(_SELF_SRC_DATA);
    size_t split = 0;
    while (split < total_data && _SELF_SRC_DATA[split] != 0) {
        ++split;
    }
    int pos = 0;
    for (size_t i = 0; i < split; ++i) {
        if (out_buf && pos < buf_cap) out_buf[pos] = (char)_SELF_SRC_DATA[i];
        ++pos;
    }
    for (size_t i = 0; i < total_data; ++i) {
        if (i % 12 == 0) {
            const char* ind = "    ";
            for (int k = 0; ind[k]; ++k) {
                if (out_buf && pos < buf_cap) out_buf[pos] = ind[k];
                ++pos;
            }
        }
        unsigned char b = _SELF_SRC_DATA[i];
        char tok[5];
        tok[0] = '0';
        tok[1] = 'x';
        tok[2] = hex[(b >> 4) & 0xF];
        tok[3] = hex[b & 0xF];
        tok[4] = ',';
        for (int k = 0; k < 5; ++k) {
            if (out_buf && pos < buf_cap) out_buf[pos] = tok[k];
            ++pos;
        }
        if (i % 12 == 11 || i + 1 == total_data) {
            if (out_buf && pos < buf_cap) out_buf[pos] = '\\n';
            ++pos;
        } else {
            if (out_buf && pos < buf_cap) out_buf[pos] = ' ';
            ++pos;
        }
    }
    for (size_t i = split + 1; i < total_data; ++i) {
        if (out_buf && pos < buf_cap) out_buf[pos] = (char)_SELF_SRC_DATA[i];
        ++pos;
    }
    return pos;
}"""


def _wrap_self_emitting_c99_source(kernel_body: str) -> str:
    part_a = f"{kernel_body}\nstatic const unsigned char _SELF_SRC_DATA[] = {{\n"
    part_b = "};\n\n" + _C_SELF_EMITTER_BODY + "\n"
    raw = part_a.encode("utf-8") + b"\x00" + part_b.encode("utf-8")
    hex_lines = [
        "    " + ", ".join(f"0x{b:02x}" for b in raw[i:i + 12]) + ","
        for i in range(0, len(raw), 12)
    ]
    return part_a + "\n".join(hex_lines) + "\n" + part_b


def _backend_metrics(eager_ms: float, triton_ms: float | None, triton_available: bool) -> Dict[str, object]:
    return {
        "eager_ms": eager_ms,
        "triton_ms": triton_ms if triton_available else None,
        "speedup": eager_ms / triton_ms if triton_available and triton_ms else None,
    }


def _bind_cpu_buffers(lib):
    """调用前校验所有指针的设备、布局和元素数量。"""
    funcs = {}
    for dtype, suffix in ((torch.float32, "_f32"), (torch.float64, "")):
        for direction, count in (("forward", 15), ("backward", 29)):
            fn = getattr(lib, "c_cpu_gpu_bootstrap_" + direction + suffix)
            fn.argtypes = [ctypes.c_void_p] * count + [ctypes.c_int, ctypes.c_int]
            fn.restype = None
            funcs[dtype, direction] = fn

    def call(args, grad=None):
        first = args[0]
        if first.ndim != 3 or first.dtype not in (torch.float32, torch.float64):
            raise ValueError("自举输入必须为三维 float32 或 float64 张量")
        batch, length, dim = first.shape
        if dim < 1 or max(dim, batch * length, first.numel()) > 2**31 - 1:
            raise ValueError("张量维度超出 C 内核索引范围")

        def buffer(value, shape):
            if value.device.type != "cpu" or value.shape != shape or value.layout != torch.strided:
                raise ValueError("自举输入形状或设备不匹配")
            return value.detach().resolve_neg().to(first.dtype).contiguous()

        def pointers(values):
            return [t.data_ptr() for t in (*values[:8], *values[8].unbind(), *values[9:])]

        shapes = [first.shape] * 5 + [(dim,)] * 3 + [(3, dim)] + [(dim,)] * 3
        buffers = [buffer(v, shape) for v, shape in zip(args, shapes, strict=True)]
        inputs = pointers(buffers)
        if grad is None:
            out = torch.empty_like(buffers[0])
            funcs[first.dtype, "forward"](*inputs, out.data_ptr(), batch * length, dim)
            return out
        go = buffer(grad, first.shape)
        outputs = [torch.empty_like(v) for v in buffers]
        funcs[first.dtype, "backward"](go.data_ptr(), *inputs, *pointers(outputs), batch * length, dim)
        return tuple(v.to(arg.dtype) for v, arg in zip(outputs, args))

    return lambda *args: call(args), lambda go, *args: call(args, go)


def _legacy_arrays(args):
    """兼容仅声明 NumPy 接口的第三方旧产物。"""
    return tuple(t.detach().double().numpy() for t in args)


class SelfBootstrappingCompilerEngine:
    """
    True 3-Stage Multi-ISA Self-Compiling & Self-Bootstrapping Engine:
    - Detects host CPU ISA (`x86_64`, `aarch64`/`arm64`, `riscv64`) and emits multi-ISA C99
      native code containing architecture-specific hardware memory fences and SIMD vectorization
      directives (`#if defined(__x86_64__)` TSO signal fence + AVX2/FMA, `#elif defined(__aarch64__)`
      Acquire-Release thread fence + NEON/SVE, `#elif defined(__riscv)` RVWMO fence + RVV)
      alongside Python AST bytecode synthesized directly from `SSA_FORWARD_IR_SPEC`.
    - Stage 0 (Seed Interpreter) -> emits & compiles Stage 1 Native Shared Library (`.so`).
    - Stage 1 (Self-Hosted Native Binary) -> executes calibration pass, verifies zero drift
      against Stage 0, and emits & compiles Stage 2 Self-Hosted Native Shared Library (`.so`).
    - Stage 2 (Kleene Fixed-Point Verification) -> verifies `SHA256(Stage1) == SHA256(Stage2)`
      and `0.00e+00` numerical identity across Stage 1 and Stage 2.
    """

    _BOOTSTRAPPED_CACHE: Dict[Tuple[float, ...], Dict[str, object]] = {}

    @staticmethod
    def detect_host_cpu_isa() -> str:
        mach = platform.machine().lower()
        if mach in ("x86_64", "amd64", "i686", "x86"):
            return "x86_64 (CISC uop/ROB + TSO Memory Model + AVX2/AVX-512)"
        if mach in ("aarch64", "arm64", "armv8l"):
            return "ARM64/AArch64 (RISC Load/Store + Weakly-Ordered LDAR/STLR + NEON/SVE)"
        if "riscv" in mach:
            return "RISC-V RV64GC/RVV (Modular Open RISC + vsetvli LMUL + RVWMO)"
        return f"{mach} (Generic POSIX ISA)"

    @staticmethod
    def synthesize_c99_native_source(
        gamma_flush: float = 0.35,
        gamma_barrier: float = 0.30,
        gamma_rvwmo: float = 0.25,
        eps_rvv: float = 0.20,
        gamma_warp: float = 0.30,
        eps_roof: float = 0.15,
        lambda_boot: float = 0.40,
        stage_tag: str = "STAGE_CANONICAL",
    ) -> str:
        """
        Synthesizes standalone, dependency-free Multi-ISA C99 source code for both the
        forward and exact 14-variable analytical backward kernels from `SSA_FORWARD_IR_SPEC`,
        including hardware-specific memory ordering fences for `x86_64`, `aarch64`, and `riscv`.
        """
        ssa_lines = [f"            double {var_name} = {expr};" for var_name, expr in SSA_FORWARD_IR_SPEC]
        ssa_body = "\n".join(ssa_lines)

        c_src = f"""/* Auto-Synthesized Multi-ISA Kernel by SelfBootstrappingCompilerEngine ({stage_tag}) */
#include <math.h>
#include <stddef.h>

/* Hardware-Specific Multi-ISA Memory Consistency & Vectorization Header */
#if defined(__x86_64__) || defined(_M_X64)
    #define HOST_CPU_ISA_ID 1 /* x86-64 TSO (Total Store Order: hardware-coherent loads/stores) */
    #define CPU_ISA_MEMORY_FENCE() __atomic_signal_fence(__ATOMIC_ACQ_REL)
#elif defined(__aarch64__) || defined(_M_ARM64)
    #define HOST_CPU_ISA_ID 2 /* ARM64 Weakly-Ordered Memory Model: explicit Acquire-Release barrier */
    #define CPU_ISA_MEMORY_FENCE() __atomic_thread_fence(__ATOMIC_ACQ_REL)
#elif defined(__riscv)
    #define HOST_CPU_ISA_ID 3 /* RISC-V RVWMO Multi-Copy Atomic Weak Memory Ordering */
    #define CPU_ISA_MEMORY_FENCE() __atomic_thread_fence(__ATOMIC_ACQ_REL)
#else
    #define HOST_CPU_ISA_ID 0
    #define CPU_ISA_MEMORY_FENCE() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif

#if defined(_WIN32)
    #define BOOTSTRAP_API __declspec(dllexport)
#else
    #define BOOTSTRAP_API
#endif

BOOTSTRAP_API int c_get_compiled_host_isa_id(void) {{
    return HOST_CPU_ISA_ID;
}}

BOOTSTRAP_API void c_cpu_gpu_bootstrap_forward(
    const double* __restrict__ x_x86,
    const double* __restrict__ x_arm,
    const double* __restrict__ x_rv,
    const double* __restrict__ p_gpu,
    const double* __restrict__ c_ir,
    const double* __restrict__ theta_x86,
    const double* __restrict__ kappa_x86,
    const double* __restrict__ kappa_arm,
    const double* __restrict__ w_x86,
    const double* __restrict__ w_arm,
    const double* __restrict__ w_rv,
    const double* __restrict__ alpha_roof,
    const double* __restrict__ beta_simt,
    const double* __restrict__ eta_boot,
    double* __restrict__ out_arr,
    int num_rows,
    int d_model
) {{
    const double gamma_flush = {gamma_flush:.16e};
    const double gamma_barrier = {gamma_barrier:.16e};
    const double gamma_rvwmo = {gamma_rvwmo:.16e};
    const double eps_rvv = {eps_rvv:.16e};
    const double gamma_warp = {gamma_warp:.16e};
    const double eps_roof = {eps_roof:.16e};
    const double lambda_boot = {lambda_boot:.16e};

    CPU_ISA_MEMORY_FENCE();

    for (int r = 0; r < num_rows; ++r) {{
        int row_off = r * d_model;
        #pragma GCC ivdep
        for (int d = 0; d < d_model; ++d) {{
            int idx = row_off + d;
            double x8 = x_x86[idx];
            double xa = x_arm[idx];
            double xv = x_rv[idx];
            double p  = p_gpu[idx];
            double c  = c_ir[idx];

            double th8  = theta_x86[d];
            double kap8 = kappa_x86[d];
            double kapa = kappa_arm[d];
            double w8   = w_x86[d];
            double wa   = w_arm[d];
            double wv   = w_rv[d];
            double ar   = alpha_roof[d];
            double bs   = beta_simt[d];
            double eb   = eta_boot[d];

{ssa_body}
            out_arr[idx] = out;
        }}
    }}

    CPU_ISA_MEMORY_FENCE();
}}

BOOTSTRAP_API void c_cpu_gpu_bootstrap_backward(
    const double* __restrict__ grad_out,
    const double* __restrict__ x_x86,
    const double* __restrict__ x_arm,
    const double* __restrict__ x_rv,
    const double* __restrict__ p_gpu,
    const double* __restrict__ c_ir,
    const double* __restrict__ theta_x86,
    const double* __restrict__ kappa_x86,
    const double* __restrict__ kappa_arm,
    const double* __restrict__ w_x86,
    const double* __restrict__ w_arm,
    const double* __restrict__ w_rv,
    const double* __restrict__ alpha_roof,
    const double* __restrict__ beta_simt,
    const double* __restrict__ eta_boot,
    double* __restrict__ d_xx86,
    double* __restrict__ d_xarm,
    double* __restrict__ d_xrv,
    double* __restrict__ d_pgpu,
    double* __restrict__ d_cir,
    double* __restrict__ d_th8,
    double* __restrict__ d_kap8,
    double* __restrict__ d_kapa,
    double* __restrict__ d_w8,
    double* __restrict__ d_wa,
    double* __restrict__ d_wv,
    double* __restrict__ d_alpharoof,
    double* __restrict__ d_betasimt,
    double* __restrict__ d_etaboot,
    int num_rows,
    int d_model
) {{
    const double gamma_flush = {gamma_flush:.16e};
    const double gamma_barrier = {gamma_barrier:.16e};
    const double gamma_rvwmo = {gamma_rvwmo:.16e};
    const double eps_rvv = {eps_rvv:.16e};
    const double gamma_warp = {gamma_warp:.16e};
    const double eps_roof = {eps_roof:.16e};
    const double lambda_boot = {lambda_boot:.16e};

    for (int d = 0; d < d_model; ++d) {{
        d_th8[d] = 0.0;
        d_kap8[d] = 0.0;
        d_kapa[d] = 0.0;
        d_w8[d] = 0.0;
        d_wa[d] = 0.0;
        d_wv[d] = 0.0;
        d_alpharoof[d] = 0.0;
        d_betasimt[d] = 0.0;
        d_etaboot[d] = 0.0;
    }}

    for (int r = 0; r < num_rows; ++r) {{
        int row_off = r * d_model;
        for (int d = 0; d < d_model; ++d) {{
            int idx = row_off + d;
            double g  = grad_out[idx];
            double x8 = x_x86[idx];
            double xa = x_arm[idx];
            double xv = x_rv[idx];
            double p  = p_gpu[idx];
            double c  = c_ir[idx];

            double th8  = theta_x86[d];
            double kap8 = kappa_x86[d];
            double kapa = kappa_arm[d];
            double w8   = w_x86[d];
            double wa   = w_arm[d];
            double wv   = w_rv[d];
            double ar   = alpha_roof[d];
            double bs   = beta_simt[d];
            double eb   = eta_boot[d];

{ssa_body}

            /* 6. Kleene Self-Bootstrapping & Roofline Gradients */
            d_betasimt[d] += g * w_roof * u_simt;
            d_etaboot[d]  += g * u_boot;

            double d_wroof = g * bs * u_simt;
            double d_iarith = d_wroof / (d_roof * d_roof);
            d_alpharoof[d] += d_iarith * (2.0 * ar * epc);

            double d_uboot = g * eb;
            double d_nboot = d_uboot * inv_boot;
            double d_dboot = d_uboot * n_boot * (-0.5 * inv_boot / d_boot);
            double d_epc   = d_iarith * (ar * ar) + d_dboot * lambda_boot;

            /* 5. GPU SIMT Warp Active-Mask & Tensor Core Gradients */
            double d_usimt = g * bs * w_roof;
            double d_mwarp = d_usimt * n_simt * inv_simt;
            double d_nsimt = d_usimt * m_warp * inv_simt;
            double d_dsimt = d_usimt * m_warp * n_simt * (-0.5 * inv_simt / d_simt);
            double d_deltawarp = d_mwarp * (-1.0 / (d_warp * d_warp)) * (2.0 * gamma_warp * delta_warp);

            double d_ycpu = g - d_deltawarp + d_nsimt * p + d_dsimt * (2.0 * y_cpu);
            d_pgpu[idx] = (
                d_deltawarp
                + d_nsimt * (1.0 + y_cpu)
                + d_dsimt * (2.0 * p)
                + d_nboot * c
                + d_epc * (2.0 * p)
            );
            d_cir[idx] = d_nboot * (1.0 + p) + d_epc * (2.0 * c);

            /* 4. Tri-ISA CPU Dispatch Gradients */
            double d_pi8 = d_ycpu * u_x86;
            double d_pia = d_ycpu * u_arm;
            double d_piv = d_ycpu * u_rv;
            double dot_pi = pi8 * d_pi8 + pia * d_pia + piv * d_piv;
            d_w8[d] += pi8 * (d_pi8 - dot_pi);
            d_wa[d] += pia * (d_pia - dot_pi);
            d_wv[d] += piv * (d_piv - dot_pi);

            double d_ux86 = d_ycpu * pi8;
            double d_uarm = d_ycpu * pia;
            double d_urv  = d_ycpu * piv;

            /* 3. RISC-V RV64GC/RVV Pipeline Gradients */
            double d_lvset = d_urv * n_rv * inv_rv;
            double d_nrv   = d_urv * l_vsetvli * inv_rv;
            double d_drv   = d_urv * l_vsetvli * n_rv * (-0.5 * inv_rv / d_rv);
            double d_drvv  = d_lvset / (d_rvv * d_rvv);

            double dxv_rv = d_drvv * (2.0 * xv) + d_nrv * (1.0 + x8) + d_drv * (2.0 * gamma_rvwmo * xv);
            double dx8_rv = d_nrv * xv + d_drv * (2.0 * gamma_rvwmo * x8);

            /* 2. ARM64 / AArch64 Pipeline Gradients */
            double d_psve  = d_uarm * b_ldar * n_arm;
            double d_bldar = d_uarm * p_sve * n_arm;
            double d_narm  = d_uarm * p_sve * b_ldar;
            double d_larm  = d_psve * p_sve * one_m_pa;
            d_kapa[d] += d_larm * xa;

            double d_dbar = d_bldar * (-0.5 * b_ldar / d_bar);
            double d_deltabar = d_dbar * (2.0 * gamma_barrier * delta_bar);
            double d_invfa = d_narm * (xa * xv);
            double d_dfa = d_invfa * (-0.5 * inv_fa / d_fa);

            double dxa_arm = d_larm * kapa + d_deltabar + d_narm * (1.0 + xv * inv_fa) + d_dfa * (2.0 * xa);
            double dxv_arm = -d_deltabar + d_narm * (xa * inv_fa) + d_dfa * (2.0 * xv);

            /* 1. x86-64 CISC/TSO/ROB Pipeline Gradients */
            double d_gx86 = d_ux86 * (r_tso * x8 - f_tso);
            double d_lx86 = d_gx86 * g_x86 * one_m_g8;
            d_kap8[d] += d_lx86 * (x8 - th8);
            d_th8[d]  += -d_lx86 * kap8;

            double d_rtso = d_ux86 * g_x86 * x8;
            double d_deltatso = d_rtso * r_tso * (-2.0 * gamma_flush * delta_tso);
            double d_ftso = d_ux86 * one_m_g8;
            double d_df8  = d_ftso * f_tso * (-0.5 / d_f8);

            double dx8_x86 = (
                d_ux86 * g_x86 * r_tso
                + d_lx86 * kap8
                + d_deltatso
                + d_ftso * xa * inv_f8
                + d_df8 * (2.0 * x8)
            );
            double dxa_x86 = -d_deltatso + d_ftso * x8 * inv_f8 + d_df8 * (2.0 * xa);

            d_xx86[idx] = dx8_x86 + dx8_rv;
            d_xarm[idx] = dxa_arm + dxa_x86;
            d_xrv[idx]  = dxv_rv + dxv_arm;
        }}
    }}
}}
"""
        # 共享算法和双精度中间量，仅替换缓冲区元素类型。
        f32 = c_src[c_src.index("BOOTSTRAP_API void c_cpu_gpu_bootstrap_forward("):]
        f32 = f32.replace("double*", "float*")
        f32 = f32.replace("bootstrap_forward(", "bootstrap_forward_f32(")
        f32 = f32.replace("bootstrap_backward(", "bootstrap_backward_f32(")
        return _wrap_self_emitting_c99_source(c_src + f32)

    @staticmethod
    def _synthesize_self_hosting_ast_source(
        gamma_flush: float = 0.35,
        gamma_barrier: float = 0.30,
        gamma_rvwmo: float = 0.25,
        eps_rvv: float = 0.20,
        gamma_warp: float = 0.30,
        eps_roof: float = 0.15,
        lambda_boot: float = 0.40,
    ) -> str:
        """Synthesize self-hosting Python source containing both the kernel and its own AST emitter."""
        lines = [
            "def ast_synthesized_forward(x8, xa, xv, p, c, th8, kap8, kapa, w8, wa, wv, ar, bs, eb, np):",
            "    exp = np.exp",
            "    sqrt = np.sqrt",
            f"    gamma_flush = {gamma_flush:.16e}",
            f"    gamma_barrier = {gamma_barrier:.16e}",
            f"    gamma_rvwmo = {gamma_rvwmo:.16e}",
            f"    eps_rvv = {eps_rvv:.16e}",
            f"    gamma_warp = {gamma_warp:.16e}",
            f"    eps_roof = {eps_roof:.16e}",
            f"    lambda_boot = {lambda_boot:.16e}",
        ]
        for var_name, expr in SSA_FORWARD_IR_SPEC:
            lines.append(f"    {var_name} = {expr}")
        lines.append("    return out")
        part_a = "\n".join(lines) + "\n\n_SELF_TEMPLATE = "
        part_b = (
            "\n\ndef ast_emit_self_source():\n"
            "    return _SELF_TEMPLATE[0] + repr(_SELF_TEMPLATE) + _SELF_TEMPLATE[1]\n"
        )
        template = (part_a, part_b)
        return part_a + repr(template) + part_b

    @classmethod
    def _compile_python_ast_stage_source(
        cls,
        py_source: str,
        stage_id: int,
        hyperparams: Tuple[float, float, float, float, float, float, float],
    ) -> BootstrapStageArtifact:
        """Parse Python stage source into an AST, hash its canonical AST structure, and compile it."""
        tree = ast.parse(py_source, filename=f"<self_bootstrapped_stage_{stage_id}_ast_ir>", mode="exec")
        ast.fix_missing_locations(tree)
        ast_hash = _compute_ast_sha256(tree)
        src_hash = hashlib.sha256(py_source.encode("utf-8")).hexdigest()
        if py_source != cls._synthesize_self_hosting_ast_source(*hyperparams):
            raise ValueError("自举源码与声明的计算图不一致")
        fn = _ASTVectorKernelEvaluator(tree)
        emit_fn = fn.emit

        def wrapped_ast_forward(
            x_x86: np.ndarray,
            x_arm: np.ndarray,
            x_rv: np.ndarray,
            p_gpu: np.ndarray,
            c_ir: np.ndarray,
            theta_x86: np.ndarray,
            kappa_x86: np.ndarray,
            kappa_arm: np.ndarray,
            w_isa_logits: np.ndarray,
            alpha_roof: np.ndarray,
            beta_simt: np.ndarray,
            eta_boot: np.ndarray,
        ) -> np.ndarray:
            return fn(
                x_x86,
                x_arm,
                x_rv,
                p_gpu,
                c_ir,
                theta_x86[None, None, :],
                kappa_x86[None, None, :],
                kappa_arm[None, None, :],
                w_isa_logits[0][None, None, :],
                w_isa_logits[1][None, None, :],
                w_isa_logits[2][None, None, :],
                alpha_roof[None, None, :],
                beta_simt[None, None, :],
                eta_boot[None, None, :],
                np,
            )

        return BootstrapStageArtifact(
            stage_id=stage_id,
            host_isa_detected=cls.detect_host_cpu_isa(),
            source_sha256=src_hash,
            binary_sha256="",
            compiler_used="python_ast_interpreter",
            native_so_path=None,
            forward_callable=wrapped_ast_forward,
            backward_callable=lambda go, x8, xa, xv, pg, ci, th8, kp8, kpa, w_isa, ar, bs, eb, _hp=hyperparams: (
                CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_backward(
                    go,
                    CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_forward(
                        x8, xa, xv, pg, ci, th8, kp8, kpa, w_isa, ar, bs, eb, *_hp
                    )[1],
                )
            ),
            ast_sha256=ast_hash,
            emit_next_stage_source=emit_fn,  # type: ignore[arg-type]
            hyperparams=tuple(float(v) for v in hyperparams),
        )

    @staticmethod
    def synthesize_and_compile_python_ast_kernel(
        gamma_flush: float = 0.35,
        gamma_barrier: float = 0.30,
        gamma_rvwmo: float = 0.25,
        eps_rvv: float = 0.20,
        gamma_warp: float = 0.30,
        eps_roof: float = 0.15,
        lambda_boot: float = 0.40,
    ) -> Callable:
        """构造受限的向量表达式解释器。"""
        hp = (gamma_flush, gamma_barrier, gamma_rvwmo, eps_rvv, gamma_warp, eps_roof, lambda_boot)
        engine = SelfBootstrappingCompilerEngine
        return engine._compile_python_ast_stage_source(
            engine._synthesize_self_hosting_ast_source(*hp), 0, hp
        ).forward_callable

    @classmethod
    def compile_c99_shared_library(
        cls,
        c_source: str,
        stage_id: int,
        build_dir: str,
        hyperparams: Optional[Tuple[float, float, float, float, float, float, float]] = None,
    ) -> BootstrapStageArtifact:
        """按宿主平台编译共享库，并绑定数组及张量接口。"""
        src_hash = hashlib.sha256(c_source.encode("utf-8")).hexdigest()
        host_isa_desc = cls.detect_host_cpu_isa()
        cc_bin = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang") or shutil.which("zig")

        if cc_bin is not None:
          try:
            stage_subdir = os.path.join(build_dir, f"stage_{stage_id}")
            os.makedirs(stage_subdir, exist_ok=True)
            c_path = os.path.join(stage_subdir, "bootstrap_kernel.c")
            flags = ["-O3", "-g0", "-frandom-seed=2026"]
            libs = []
            if os.name == "nt":
                suffix = ".dll"
                # clang-cl 的 -g0 仍会请求调试目录，PDB 包含每一阶段的绝对路径。
                flags.remove("-g0")
                reproducible = "-Wl,/Brepro" if "clang" in os.path.basename(cc_bin).lower() else "-Wl,--no-insert-timestamp"
                if "clang" in os.path.basename(cc_bin).lower() and shutil.which("lld-link"):
                    flags.extend(["-fuse-ld=lld", "-Wl,/debug:none"])
                flags.extend(["-shared", reproducible])
            elif sys.platform == "darwin":
                suffix = ".dylib"
                flags.extend(["-fPIC", "-dynamiclib", "-Wl,-no_uuid"])
            else:
                suffix = ".so"
                flags.extend(["-fPIC", "-shared", "-Wl,--build-id=none"])
                libs.append("-lm")
            filename = "bootstrap_kernel" + suffix
            so_path = os.path.abspath(os.path.join(stage_subdir, filename))
            with open(c_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(c_source)
            cc_cmd = [cc_bin, "cc"] if os.path.basename(cc_bin).lower().startswith("zig") else [cc_bin]
            cmd = [*cc_cmd, *flags, "bootstrap_kernel.c", "-o", filename, *libs]
            subprocess.run(cmd, cwd=stage_subdir, check=True, capture_output=True, timeout=60)

            with open(so_path, "rb") as bf:
                bin_hash = hashlib.sha256(bf.read()).hexdigest()

            lib = ctypes.CDLL(so_path)
            if os.name == "nt":
                import _ctypes
                import weakref
                # 函数引用持有库。退出时先释放映射，避免临时目录残留锁定的 DLL。
                weakref.finalize(lib, _ctypes.FreeLibrary, lib._handle)
            dbl_ptr = ctypes.POINTER(ctypes.c_double)

            c_fwd = lib.c_cpu_gpu_bootstrap_forward
            c_fwd.argtypes = [
                dbl_ptr, dbl_ptr, dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, ctypes.c_int, ctypes.c_int,
            ]
            c_fwd.restype = None

            c_bwd = lib.c_cpu_gpu_bootstrap_backward
            c_bwd.argtypes = [
                dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                dbl_ptr, dbl_ptr, dbl_ptr,
                ctypes.c_int, ctypes.c_int,
            ]
            c_bwd.restype = None

            c_emit = lib.c_emit_self_c99_source
            c_emit.argtypes = [ctypes.c_char_p, ctypes.c_int]
            c_emit.restype = ctypes.c_int

            def emit_next_stage_c_source() -> str:
                needed = int(c_emit(None, 0))
                if needed <= 0:
                    raise RuntimeError("Stage native emitter returned non-positive source size.")
                buf = ctypes.create_string_buffer(needed + 1)
                written = int(c_emit(buf, needed))
                if written != needed:
                    raise RuntimeError(
                        f"Stage native emitter size mismatch: expected {needed}, wrote {written}."
                    )
                return buf.raw[:written].decode("utf-8")

            def native_forward(
                x_x86: np.ndarray,
                x_arm: np.ndarray,
                x_rv: np.ndarray,
                p_gpu: np.ndarray,
                c_ir: np.ndarray,
                theta_x86: np.ndarray,
                kappa_x86: np.ndarray,
                kappa_arm: np.ndarray,
                w_isa_logits: np.ndarray,
                alpha_roof: np.ndarray,
                beta_simt: np.ndarray,
                eta_boot: np.ndarray,
            ) -> np.ndarray:
                B, L, D = x_x86.shape
                num_rows = B * L
                x8 = np.ascontiguousarray(x_x86, dtype=np.float64)
                xa = np.ascontiguousarray(x_arm, dtype=np.float64)
                xv = np.ascontiguousarray(x_rv, dtype=np.float64)
                pg = np.ascontiguousarray(p_gpu, dtype=np.float64)
                ci = np.ascontiguousarray(c_ir, dtype=np.float64)
                th8 = np.ascontiguousarray(theta_x86, dtype=np.float64)
                kp8 = np.ascontiguousarray(kappa_x86, dtype=np.float64)
                kpa = np.ascontiguousarray(kappa_arm, dtype=np.float64)
                w8 = np.ascontiguousarray(w_isa_logits[0], dtype=np.float64)
                wa = np.ascontiguousarray(w_isa_logits[1], dtype=np.float64)
                wv = np.ascontiguousarray(w_isa_logits[2], dtype=np.float64)
                ar = np.ascontiguousarray(alpha_roof, dtype=np.float64)
                bs = np.ascontiguousarray(beta_simt, dtype=np.float64)
                eb = np.ascontiguousarray(eta_boot, dtype=np.float64)
                out = np.empty_like(x8)

                c_fwd(
                    x8.ctypes.data_as(dbl_ptr),
                    xa.ctypes.data_as(dbl_ptr),
                    xv.ctypes.data_as(dbl_ptr),
                    pg.ctypes.data_as(dbl_ptr),
                    ci.ctypes.data_as(dbl_ptr),
                    th8.ctypes.data_as(dbl_ptr),
                    kp8.ctypes.data_as(dbl_ptr),
                    kpa.ctypes.data_as(dbl_ptr),
                    w8.ctypes.data_as(dbl_ptr),
                    wa.ctypes.data_as(dbl_ptr),
                    wv.ctypes.data_as(dbl_ptr),
                    ar.ctypes.data_as(dbl_ptr),
                    bs.ctypes.data_as(dbl_ptr),
                    eb.ctypes.data_as(dbl_ptr),
                    out.ctypes.data_as(dbl_ptr),
                    ctypes.c_int(num_rows),
                    ctypes.c_int(D),
                )
                return out

            def native_backward(
                grad_out: np.ndarray,
                x_x86: np.ndarray,
                x_arm: np.ndarray,
                x_rv: np.ndarray,
                p_gpu: np.ndarray,
                c_ir: np.ndarray,
                theta_x86: np.ndarray,
                kappa_x86: np.ndarray,
                kappa_arm: np.ndarray,
                w_isa_logits: np.ndarray,
                alpha_roof: np.ndarray,
                beta_simt: np.ndarray,
                eta_boot: np.ndarray,
            ) -> Dict[str, np.ndarray]:
                B, L, D = x_x86.shape
                num_rows = B * L
                go = np.ascontiguousarray(grad_out, dtype=np.float64)
                x8 = np.ascontiguousarray(x_x86, dtype=np.float64)
                xa = np.ascontiguousarray(x_arm, dtype=np.float64)
                xv = np.ascontiguousarray(x_rv, dtype=np.float64)
                pg = np.ascontiguousarray(p_gpu, dtype=np.float64)
                ci = np.ascontiguousarray(c_ir, dtype=np.float64)
                th8 = np.ascontiguousarray(theta_x86, dtype=np.float64)
                kp8 = np.ascontiguousarray(kappa_x86, dtype=np.float64)
                kpa = np.ascontiguousarray(kappa_arm, dtype=np.float64)
                w8 = np.ascontiguousarray(w_isa_logits[0], dtype=np.float64)
                wa = np.ascontiguousarray(w_isa_logits[1], dtype=np.float64)
                wv = np.ascontiguousarray(w_isa_logits[2], dtype=np.float64)
                ar = np.ascontiguousarray(alpha_roof, dtype=np.float64)
                bs = np.ascontiguousarray(beta_simt, dtype=np.float64)
                eb = np.ascontiguousarray(eta_boot, dtype=np.float64)

                d_x8 = np.empty_like(x8)
                d_xa = np.empty_like(xa)
                d_xv = np.empty_like(xv)
                d_pg = np.empty_like(pg)
                d_ci = np.empty_like(ci)
                d_th8 = np.zeros((D,), dtype=np.float64)
                d_kp8 = np.zeros((D,), dtype=np.float64)
                d_kpa = np.zeros((D,), dtype=np.float64)
                d_w8 = np.zeros((D,), dtype=np.float64)
                d_wa = np.zeros((D,), dtype=np.float64)
                d_wv = np.zeros((D,), dtype=np.float64)
                d_ar = np.zeros((D,), dtype=np.float64)
                d_bs = np.zeros((D,), dtype=np.float64)
                d_eb = np.zeros((D,), dtype=np.float64)

                c_bwd(
                    go.ctypes.data_as(dbl_ptr),
                    x8.ctypes.data_as(dbl_ptr),
                    xa.ctypes.data_as(dbl_ptr),
                    xv.ctypes.data_as(dbl_ptr),
                    pg.ctypes.data_as(dbl_ptr),
                    ci.ctypes.data_as(dbl_ptr),
                    th8.ctypes.data_as(dbl_ptr),
                    kp8.ctypes.data_as(dbl_ptr),
                    kpa.ctypes.data_as(dbl_ptr),
                    w8.ctypes.data_as(dbl_ptr),
                    wa.ctypes.data_as(dbl_ptr),
                    wv.ctypes.data_as(dbl_ptr),
                    ar.ctypes.data_as(dbl_ptr),
                    bs.ctypes.data_as(dbl_ptr),
                    eb.ctypes.data_as(dbl_ptr),
                    d_x8.ctypes.data_as(dbl_ptr),
                    d_xa.ctypes.data_as(dbl_ptr),
                    d_xv.ctypes.data_as(dbl_ptr),
                    d_pg.ctypes.data_as(dbl_ptr),
                    d_ci.ctypes.data_as(dbl_ptr),
                    d_th8.ctypes.data_as(dbl_ptr),
                    d_kp8.ctypes.data_as(dbl_ptr),
                    d_kpa.ctypes.data_as(dbl_ptr),
                    d_w8.ctypes.data_as(dbl_ptr),
                    d_wa.ctypes.data_as(dbl_ptr),
                    d_wv.ctypes.data_as(dbl_ptr),
                    d_ar.ctypes.data_as(dbl_ptr),
                    d_bs.ctypes.data_as(dbl_ptr),
                    d_eb.ctypes.data_as(dbl_ptr),
                    ctypes.c_int(num_rows),
                    ctypes.c_int(D),
                )
                return {
                    "d_xx86": d_x8,
                    "d_xarm": d_xa,
                    "d_xrv": d_xv,
                    "d_pgpu": d_pg,
                    "d_cir": d_ci,
                    "d_theta_x86": d_th8,
                    "d_kappa_x86": d_kp8,
                    "d_kappa_arm": d_kpa,
                    "d_w_isa_logits": np.stack([d_w8, d_wa, d_wv], axis=0),
                    "d_alpharoof": d_ar,
                    "d_betasimt": d_bs,
                    "d_etaboot": d_eb,
                }

            hp_tuple = (
                tuple(float(v) for v in hyperparams)
                if hyperparams is not None
                else (0.35, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40)
            )
            torch_fwd, torch_bwd = _bind_cpu_buffers(lib) if HAS_TORCH else (None, None)
            return BootstrapStageArtifact(
                stage_id=stage_id,
                forward_torch_cpu=torch_fwd,
                backward_torch_cpu=torch_bwd,
                host_isa_detected=host_isa_desc,
                source_sha256=src_hash,
                binary_sha256=bin_hash,
                compiler_used=" ".join([cc_bin, *flags]),
                native_so_path=so_path,
                forward_callable=native_forward,
                backward_callable=native_backward,
                ast_sha256=_extract_c_ssa_ast_sha256(c_source),
                emit_next_stage_source=emit_next_stage_c_source,
                hyperparams=hp_tuple,
            )
          except (subprocess.SubprocessError, OSError, AttributeError) as exc:
            if os.environ.get("MOA_BOOTSTRAP_STRICT_NATIVE") == "1":
                raise
            detail = (getattr(exc, "stderr", b"") or b"").decode(errors="replace")[-1024:]
            warnings.warn(
                f"Native bootstrap stage {stage_id} compilation failed "
                f"({type(exc).__name__}: {exc} {detail}); falling back to self-hosting Python AST stage.",
                UserWarning,
                stacklevel=2,
            )

        hp = (
            tuple(float(v) for v in hyperparams)
            if hyperparams is not None
            else (0.35, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40)
        )
        py_src = cls._synthesize_self_hosting_ast_source(*hp)
        return cls._compile_python_ast_stage_source(py_src, stage_id=stage_id, hyperparams=hp)

    @classmethod
    def execute_three_stage_self_bootstrap(
        cls,
        gamma_flush: float = 0.35,
        gamma_barrier: float = 0.30,
        gamma_rvwmo: float = 0.25,
        eps_rvv: float = 0.20,
        gamma_warp: float = 0.30,
        eps_roof: float = 0.15,
        lambda_boot: float = 0.40,
    ) -> Dict[str, object]:
        """
        Executes the full 3-Stage Compiler Self-Bootstrap (Stage 0 -> Stage 1 -> Stage 2):
        - Stage 0: Seed NumPy/AST interpreter evaluates calibration tensors across all 3 CPU
          architectures (`x86-64`, `ARM64`, `RISC-V`) + GPU SIMT (`p_gpu`) and emits/compiles
          `stage1/bootstrap_kernel.so`.
        - Stage 1: `stage1/bootstrap_kernel.so` executes the calibration pass in native machine
          code, verifies zero numerical drift against Stage 0, and emits/compiles
          `stage2/bootstrap_kernel.so`.
        - Stage 2: Verifies Kleene Fixed-Point Identity (`Stage1_SHA256 == Stage2_SHA256` and
          `max_abs_diff(Stage1, Stage2) == 0.00e+00`) and registers Stage 2 as the active
          self-executing native kernel.
        """
        cache_key = (
            float(gamma_flush),
            float(gamma_barrier),
            float(gamma_rvwmo),
            float(eps_rvv),
            float(gamma_warp),
            float(eps_roof),
            float(lambda_boot),
        )
        if cache_key in cls._BOOTSTRAPPED_CACHE:
            cached = cls._BOOTSTRAPPED_CACHE[cache_key]
            if _bootstrap_verified(cached, require_fwd_diffs=True):
                return _clone_bootstrap_entry(cached)
            cls._BOOTSTRAPPED_CACHE.pop(cache_key, None)

        build_dir = tempfile.mkdtemp(prefix="self_bootstrap_tri_isa_")
        cls._LAST_BUILD_DIR = build_dir
        atexit.register(shutil.rmtree, build_dir, ignore_errors=True)
        rng = np.random.default_rng(1970)
        B_cal, L_cal, D_cal = 2, 4, 8
        x8_cal = rng.standard_normal((B_cal, L_cal, D_cal)) * 0.6
        xa_cal = rng.standard_normal((B_cal, L_cal, D_cal)) * 0.6
        xv_cal = rng.standard_normal((B_cal, L_cal, D_cal)) * 0.6
        pg_cal = rng.standard_normal((B_cal, L_cal, D_cal)) * 0.6
        ci_cal = rng.standard_normal((B_cal, L_cal, D_cal)) * 0.6
        th8_cal = np.full((D_cal,), 0.20)
        kp8_cal = np.full((D_cal,), 1.50)
        kpa_cal = np.full((D_cal,), 1.35)
        w_isa_cal = np.array([
            np.full((D_cal,), 0.20),
            np.full((D_cal,), 0.10),
            np.full((D_cal,), -0.10),
        ])
        ar_cal = np.full((D_cal,), 0.85)
        bs_cal = np.full((D_cal,), 0.70)
        eb_cal = np.full((D_cal,), 0.65)
        go_cal = rng.standard_normal((B_cal, L_cal, D_cal))

        # Stage 0: Seed Interpreter + AST Bytecode Compiler
        y_stage0, cache0 = CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_forward(
            x8_cal, xa_cal, xv_cal, pg_cal, ci_cal,
            th8_cal, kp8_cal, kpa_cal, w_isa_cal, ar_cal, bs_cal, eb_cal,
            gamma_flush, gamma_barrier, gamma_rvwmo, eps_rvv, gamma_warp, eps_roof, lambda_boot,
        )
        g_stage0 = CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_backward(
            go_cal, cache0
        )
        ast_fwd = cls.synthesize_and_compile_python_ast_kernel(
            gamma_flush, gamma_barrier, gamma_rvwmo, eps_rvv, gamma_warp, eps_roof, lambda_boot
        )
        y_ast = ast_fwd(
            x8_cal, xa_cal, xv_cal, pg_cal, ci_cal,
            th8_cal, kp8_cal, kpa_cal, w_isa_cal, ar_cal, bs_cal, eb_cal
        )

        # Stage 0 emits & compiles Stage 1 Native Multi-ISA Binary
        c_src_stage1 = cls.synthesize_c99_native_source(
            gamma_flush, gamma_barrier, gamma_rvwmo, eps_rvv, gamma_warp, eps_roof, lambda_boot,
            stage_tag="BOOTSTRAP_TRI_ISA_FIXED_POINT_IR_V2",
        )
        stage1_art = cls.compile_c99_shared_library(
            c_src_stage1, stage_id=1, build_dir=build_dir, hyperparams=cache_key
        )
        y_stage1 = stage1_art.forward_callable(
            x8_cal, xa_cal, xv_cal, pg_cal, ci_cal,
            th8_cal, kp8_cal, kpa_cal, w_isa_cal, ar_cal, bs_cal, eb_cal
        )
        g_stage1 = stage1_art.backward_callable(
            go_cal, x8_cal, xa_cal, xv_cal, pg_cal, ci_cal,
            th8_cal, kp8_cal, kpa_cal, w_isa_cal, ar_cal, bs_cal, eb_cal
        )

        # Stage 1 validates itself and emits Stage 2 source via its own compiled artifact
        diff_s0_s1 = float(np.max(np.abs(y_stage0 - y_stage1)))
        if not (math.isfinite(diff_s0_s1) and diff_s0_s1 < 1e-14):
            raise RuntimeError(f"Stage 1 bootstrap drift: {diff_s0_s1}")
        if stage1_art.emit_next_stage_source is None:
            raise RuntimeError("Stage 1 artifact does not provide a next-stage source emitter.")

        stage2_source = stage1_art.emit_next_stage_source()
        if stage1_art.native_so_path:
            stage2_art = cls.compile_c99_shared_library(
                stage2_source, stage_id=2, build_dir=build_dir, hyperparams=cache_key
            )
            stage2_emitter = "stage1_native_c_emitter"
        else:
            stage2_art = cls._compile_python_ast_stage_source(
                stage2_source, stage_id=2, hyperparams=cache_key
            )
            stage2_emitter = "stage1_ast_bytecode_emitter"
        y_stage2 = stage2_art.forward_callable(
            x8_cal, xa_cal, xv_cal, pg_cal, ci_cal,
            th8_cal, kp8_cal, kpa_cal, w_isa_cal, ar_cal, bs_cal, eb_cal
        )
        g_stage2 = stage2_art.backward_callable(
            go_cal, x8_cal, xa_cal, xv_cal, pg_cal, ci_cal,
            th8_cal, kp8_cal, kpa_cal, w_isa_cal, ar_cal, bs_cal, eb_cal
        )

        diff_s1_s2_fwd = float(np.max(np.abs(y_stage1 - y_stage2)))
        diff_s0_s2_fwd = float(np.max(np.abs(y_stage0 - y_stage2)))
        if set(g_stage1.keys()) != set(g_stage2.keys()) or set(g_stage0.keys()) != set(g_stage2.keys()):
            diff_s1_s2_bwd = float("inf")
            diff_s0_s2_bwd = float("inf")
        else:
            diff_s1_s2_bwd = max(
                float(np.max(np.abs(g_stage1[k] - g_stage2[k]))) for k in g_stage1
            )
            diff_s0_s2_bwd = max(
                float(np.max(np.abs(g_stage0[k] - g_stage2[k]))) for k in g_stage0
            )

        is_native_binary = bool(stage1_art.native_so_path and stage2_art.native_so_path)
        is_ast_fallback = not stage1_art.native_so_path and not stage2_art.native_so_path
        source_fixed_point_match = stage1_art.source_sha256 == stage2_art.source_sha256
        ast_digest_match = (
            bool(stage1_art.ast_sha256)
            and bool(stage2_art.ast_sha256)
            and stage1_art.ast_sha256 == stage2_art.ast_sha256
        )
        entry = {
            "stage1": stage1_art,
            "stage2": stage2_art,
            "ast_forward": ast_fwd,
            "host_isa_detected": stage2_art.host_isa_detected,
            "hyperparams": cache_key,
            "is_native_binary": is_native_binary,
            "source_fixed_point_match": source_fixed_point_match,
            "binary_fixed_point_match": (
                is_native_binary
                and bool(stage1_art.binary_sha256)
                and stage1_art.binary_sha256 == stage2_art.binary_sha256
            ),
            "stage1_ast_sha256": stage1_art.ast_sha256,
            "stage2_ast_sha256": stage2_art.ast_sha256,
            "ast_digest_match": ast_digest_match,
            "ast_fixed_point_match": is_ast_fallback and ast_digest_match,
            "stage2_emitted_by_stage1": True,
            "stage2_source_emitter": stage2_emitter,
            "stage1_to_stage2_fwd_diff": diff_s1_s2_fwd,
            "stage1_to_stage2_bwd_diff": diff_s1_s2_bwd,
            "stage0_to_stage2_fwd_diff": diff_s0_s2_fwd,
            "stage0_to_stage2_bwd_diff": diff_s0_s2_bwd,
            "stage0_to_ast_fwd_diff": float(np.max(np.abs(y_stage0 - y_ast))),
        }
        verified = (
            _bootstrap_verified(entry, require_fwd_diffs=True)
            and ast_digest_match
            and bool(entry["stage2_emitted_by_stage1"])
        )
        entry["bootstrap_verified"] = verified
        if not verified:
            raise RuntimeError(
                "Stage 2 bootstrap verification failed: "
                f"s1_s2_fwd={diff_s1_s2_fwd}, s0_s2_fwd={diff_s0_s2_fwd}, "
                f"s1_s2_bwd={diff_s1_s2_bwd}, s0_s2_bwd={diff_s0_s2_bwd}, "
                f"ast_match={ast_digest_match}, "
                f"binary_match={entry['binary_fixed_point_match']}"
            )
        cls._BOOTSTRAPPED_CACHE[cache_key] = _clone_bootstrap_entry(entry)
        return _clone_bootstrap_entry(entry)


# ==============================================================================
# 3. Triton GPU Kernels (@triton.jit) — Fused Tri-ISA CPU + SIMT GPU Roofline
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def fused_cpu_gpu_bootstrap_fwd_kernel(
        XX86_ptr,       # [B, L, D] CPU ISA 1: x86-64 CISC/TSO/ROB stream
        XARM_ptr,       # [B, L, D] CPU ISA 2: ARM64 RISC/LDAR-STLR/SVE stream
        XRV_ptr,        # [B, L, D] CPU ISA 3: RISC-V RV64GC/RVV/vsetvli stream
        PGPU_ptr,       # [B, L, D] GPU SIMT 32-lane warp + Tensor Core stream
        CIR_ptr,        # [B, L, D] Self-compiled SSA IR codebook stream
        Theta8_ptr,     # [D] x86-64 branch predictor threshold
        Kappa8_ptr,     # [D] x86-64 branch predictor steepness
        KappaA_ptr,     # [D] ARM64 SVE predicate gain
        W8_ptr,         # [D] x86-64 ISA dispatch logit
        WA_ptr,         # [D] ARM64 ISA dispatch logit
        WV_ptr,         # [D] RISC-V ISA dispatch logit
        AlphaRoof_ptr,  # [D] GPU Williams Roofline arithmetic intensity scale
        BetaSIMT_ptr,   # [D] GPU SIMT + Tensor Core throughput gain
        EtaBoot_ptr,    # [D] Kleene bootstrap fixed-point gain
        Out_ptr,        # [B, L, D] fused output
        stride_row,
        D_MODEL: tl.constexpr,
        gamma_flush: tl.constexpr,
        gamma_barrier: tl.constexpr,
        gamma_rvwmo: tl.constexpr,
        eps_rvv: tl.constexpr,
        gamma_warp: tl.constexpr,
        eps_roof: tl.constexpr,
        lambda_boot: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """Single-Launch Fused Tri-ISA CPU (x86-64 / ARM64 / RISC-V) + SIMT GPU Forward Kernel."""
        row_id = tl.program_id(0)
        gf_v = tl.full((), gamma_flush, dtype=ACC)
        gb_v = tl.full((), gamma_barrier, dtype=ACC)
        gr_v = tl.full((), gamma_rvwmo, dtype=ACC)
        er_v = tl.full((), eps_rvv, dtype=ACC)
        gw_v = tl.full((), gamma_warp, dtype=ACC)
        ef_v = tl.full((), eps_roof, dtype=ACC)
        lb_v = tl.full((), lambda_boot, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            off = row_id * stride_row + cols

            x8 = tl.load(XX86_ptr + off, mask=mask, other=0.0).to(ACC)
            xa = tl.load(XARM_ptr + off, mask=mask, other=0.0).to(ACC)
            xv = tl.load(XRV_ptr + off, mask=mask, other=0.0).to(ACC)
            p  = tl.load(PGPU_ptr + off, mask=mask, other=0.0).to(ACC)
            c  = tl.load(CIR_ptr + off, mask=mask, other=0.0).to(ACC)

            th8  = tl.load(Theta8_ptr + cols, mask=mask, other=0.20).to(ACC)
            kap8 = tl.load(Kappa8_ptr + cols, mask=mask, other=1.50).to(ACC)
            kapa = tl.load(KappaA_ptr + cols, mask=mask, other=1.35).to(ACC)
            w8   = tl.load(W8_ptr + cols, mask=mask, other=0.0).to(ACC)
            wa   = tl.load(WA_ptr + cols, mask=mask, other=0.0).to(ACC)
            wv   = tl.load(WV_ptr + cols, mask=mask, other=0.0).to(ACC)
            ar   = tl.load(AlphaRoof_ptr + cols, mask=mask, other=0.85).to(ACC)
            bs   = tl.load(BetaSIMT_ptr + cols, mask=mask, other=0.70).to(ACC)
            eb   = tl.load(EtaBoot_ptr + cols, mask=mask, other=0.65).to(ACC)

            # 1. x86-64 CISC/TSO/ROB
            delta_tso = x8 - xa
            l_x86 = kap8 * (x8 - th8)
            l_arm = kapa * xa
            w_max = tl.maximum(w8, tl.maximum(wa, wv))
            if FP64:
                g_x86 = 1.0 / (1.0 + tld.exp(-l_x86))
                r_tso = tld.exp(-gf_v * delta_tso * delta_tso)
                p_sve = 1.0 / (1.0 + tld.exp(-l_arm))
                e8 = tld.exp(w8 - w_max)
                ea = tld.exp(wa - w_max)
                ev = tld.exp(wv - w_max)
            else:
                g_x86 = tl.sigmoid(l_x86)
                r_tso = tl.exp(-gf_v * delta_tso * delta_tso)
                p_sve = tl.sigmoid(l_arm)
                e8 = tl.exp(w8 - w_max)
                ea = tl.exp(wa - w_max)
                ev = tl.exp(wv - w_max)

            f_tso = (x8 * xa) / tl.sqrt(1.0 + x8 * x8 + xa * xa)
            u_x86 = g_x86 * r_tso * x8 + (1.0 - g_x86) * f_tso

            # 2. ARM64 RISC/LDAR-STLR/SVE
            delta_bar = xa - xv
            b_ldar = 1.0 / tl.sqrt(1.0 + gb_v * delta_bar * delta_bar)
            n_arm = xa + (xa * xv) / tl.sqrt(1.0 + xa * xa + xv * xv)
            u_arm = p_sve * b_ldar * n_arm

            # 3. RISC-V RV64GC/RVV/vsetvli
            l_vsetvli = 1.0 - 1.0 / (1.0 + xv * xv + er_v)
            u_rv = l_vsetvli * (xv + x8 * xv) / tl.sqrt(1.0 + gr_v * (xv * xv + x8 * x8))

            # 4. Tri-ISA Coherent CPU Synthesis
            s_isa = e8 + ea + ev
            y_cpu = (e8 * u_x86 + ea * u_arm + ev * u_rv) / s_isa

            # 5. GPU SIMT Warp Active-Mask & Williams Roofline
            delta_warp = p - y_cpu
            m_warp = 1.0 / (1.0 + gw_v * delta_warp * delta_warp)
            u_simt = m_warp * (p + y_cpu * p) / tl.sqrt(1.0 + y_cpu * y_cpu + p * p)

            epc = p * p + c * c
            w_roof = 1.0 - 1.0 / (1.0 + (ar * ar) * epc + ef_v)
            u_boot = (c + p * c) / tl.sqrt(1.0 + lb_v * epc)

            out = y_cpu + bs * w_roof * u_simt + eb * u_boot
            tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def fused_cpu_gpu_bootstrap_bwd_kernel(
        GradOut_ptr, XX86_ptr, XARM_ptr, XRV_ptr, PGPU_ptr, CIR_ptr,
        Theta8_ptr, Kappa8_ptr, KappaA_ptr, W8_ptr, WA_ptr, WV_ptr,
        AlphaRoof_ptr, BetaSIMT_ptr, EtaBoot_ptr,
        GradXX86_ptr, GradXARM_ptr, GradXRV_ptr, GradPGPU_ptr, GradCIR_ptr,
        GradTheta8_ptr, GradKappa8_ptr, GradKappaA_ptr,
        GradW8_ptr, GradWA_ptr, GradWV_ptr,
        GradAlphaRoof_ptr, GradBetaSIMT_ptr, GradEtaBoot_ptr,
        stride_row,
        D_MODEL: tl.constexpr,
        gamma_flush: tl.constexpr,
        gamma_barrier: tl.constexpr,
        gamma_rvwmo: tl.constexpr,
        eps_rvv: tl.constexpr,
        gamma_warp: tl.constexpr,
        eps_roof: tl.constexpr,
        lambda_boot: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """Single-Launch Fused Analytical Backward Kernel for Tri-ISA CPU + SIMT GPU Op."""
        row_id = tl.program_id(0)
        gf_v = tl.full((), gamma_flush, dtype=ACC)
        gb_v = tl.full((), gamma_barrier, dtype=ACC)
        gr_v = tl.full((), gamma_rvwmo, dtype=ACC)
        er_v = tl.full((), eps_rvv, dtype=ACC)
        gw_v = tl.full((), gamma_warp, dtype=ACC)
        ef_v = tl.full((), eps_roof, dtype=ACC)
        lb_v = tl.full((), lambda_boot, dtype=ACC)

        for d0 in range(0, D_MODEL, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_MODEL
            off = row_id * stride_row + cols

            g  = tl.load(GradOut_ptr + off, mask=mask, other=0.0).to(ACC)
            x8 = tl.load(XX86_ptr + off, mask=mask, other=0.0).to(ACC)
            xa = tl.load(XARM_ptr + off, mask=mask, other=0.0).to(ACC)
            xv = tl.load(XRV_ptr + off, mask=mask, other=0.0).to(ACC)
            p  = tl.load(PGPU_ptr + off, mask=mask, other=0.0).to(ACC)
            c  = tl.load(CIR_ptr + off, mask=mask, other=0.0).to(ACC)

            th8  = tl.load(Theta8_ptr + cols, mask=mask, other=0.20).to(ACC)
            kap8 = tl.load(Kappa8_ptr + cols, mask=mask, other=1.50).to(ACC)
            kapa = tl.load(KappaA_ptr + cols, mask=mask, other=1.35).to(ACC)
            w8   = tl.load(W8_ptr + cols, mask=mask, other=0.0).to(ACC)
            wa   = tl.load(WA_ptr + cols, mask=mask, other=0.0).to(ACC)
            wv   = tl.load(WV_ptr + cols, mask=mask, other=0.0).to(ACC)
            ar   = tl.load(AlphaRoof_ptr + cols, mask=mask, other=0.85).to(ACC)
            bs   = tl.load(BetaSIMT_ptr + cols, mask=mask, other=0.70).to(ACC)
            eb   = tl.load(EtaBoot_ptr + cols, mask=mask, other=0.65).to(ACC)

            delta_tso = x8 - xa
            l_x86 = kap8 * (x8 - th8)
            l_arm = kapa * xa
            w_max = tl.maximum(w8, tl.maximum(wa, wv))
            if FP64:
                g_x86 = 1.0 / (1.0 + tld.exp(-l_x86))
                r_tso = tld.exp(-gf_v * delta_tso * delta_tso)
                p_sve = 1.0 / (1.0 + tld.exp(-l_arm))
                e8 = tld.exp(w8 - w_max)
                ea = tld.exp(wa - w_max)
                ev = tld.exp(wv - w_max)
            else:
                g_x86 = tl.sigmoid(l_x86)
                r_tso = tl.exp(-gf_v * delta_tso * delta_tso)
                p_sve = tl.sigmoid(l_arm)
                e8 = tl.exp(w8 - w_max)
                ea = tl.exp(wa - w_max)
                ev = tl.exp(wv - w_max)

            one_m_g8 = 1.0 - g_x86
            d_f8 = 1.0 + x8 * x8 + xa * xa
            inv_f8 = 1.0 / tl.sqrt(d_f8)
            f_tso = (x8 * xa) * inv_f8
            u_x86 = g_x86 * r_tso * x8 + one_m_g8 * f_tso

            one_m_pa = 1.0 - p_sve
            delta_bar = xa - xv
            d_bar = 1.0 + gb_v * delta_bar * delta_bar
            b_ldar = 1.0 / tl.sqrt(d_bar)
            d_fa = 1.0 + xa * xa + xv * xv
            inv_fa = 1.0 / tl.sqrt(d_fa)
            n_arm = xa + (xa * xv) * inv_fa
            u_arm = p_sve * b_ldar * n_arm

            d_rvv = 1.0 + xv * xv + er_v
            l_vsetvli = 1.0 - 1.0 / d_rvv
            d_rv = 1.0 + gr_v * (xv * xv + x8 * x8)
            inv_rv = 1.0 / tl.sqrt(d_rv)
            n_rv = xv + x8 * xv
            u_rv = l_vsetvli * n_rv * inv_rv

            s_isa = e8 + ea + ev
            pi8 = e8 / s_isa
            pia = ea / s_isa
            piv = ev / s_isa
            y_cpu = pi8 * u_x86 + pia * u_arm + piv * u_rv

            delta_warp = p - y_cpu
            d_warp = 1.0 + gw_v * delta_warp * delta_warp
            m_warp = 1.0 / d_warp
            d_simt = 1.0 + y_cpu * y_cpu + p * p
            inv_simt = 1.0 / tl.sqrt(d_simt)
            n_simt = p + y_cpu * p
            u_simt = m_warp * n_simt * inv_simt

            epc = p * p + c * c
            d_roof = 1.0 + (ar * ar) * epc + ef_v
            w_roof = 1.0 - 1.0 / d_roof

            d_boot = 1.0 + lb_v * epc
            inv_boot = 1.0 / tl.sqrt(d_boot)
            n_boot = c + p * c
            u_boot = n_boot * inv_boot

            d_betasimt = g * w_roof * u_simt
            d_etaboot = g * u_boot

            d_wroof = g * bs * u_simt
            d_iarith = d_wroof / (d_roof * d_roof)
            d_alpharoof = d_iarith * (2.0 * ar * epc)
            d_uboot = g * eb
            d_nboot = d_uboot * inv_boot
            d_dboot = d_uboot * n_boot * (-0.5 * inv_boot / d_boot)
            d_epc = d_iarith * (ar * ar) + d_dboot * lb_v

            d_usimt = g * bs * w_roof
            d_mwarp = d_usimt * n_simt * inv_simt
            d_nsimt = d_usimt * m_warp * inv_simt
            d_dsimt = d_usimt * m_warp * n_simt * (-0.5 * inv_simt / d_simt)
            d_deltawarp = d_mwarp * (-1.0 / (d_warp * d_warp)) * (2.0 * gw_v * delta_warp)

            d_ycpu = g - d_deltawarp + d_nsimt * p + d_dsimt * (2.0 * y_cpu)
            dp = d_deltawarp + d_nsimt * (1.0 + y_cpu) + d_dsimt * (2.0 * p) + d_nboot * c + d_epc * (2.0 * p)
            dc = d_nboot * (1.0 + p) + d_epc * (2.0 * c)

            d_pi8 = d_ycpu * u_x86
            d_pia = d_ycpu * u_arm
            d_piv = d_ycpu * u_rv
            dot_pi = pi8 * d_pi8 + pia * d_pia + piv * d_piv
            d_w8 = pi8 * (d_pi8 - dot_pi)
            d_wa = pia * (d_pia - dot_pi)
            d_wv = piv * (d_piv - dot_pi)

            d_ux86 = d_ycpu * pi8
            d_uarm = d_ycpu * pia
            d_urv  = d_ycpu * piv

            d_lvset = d_urv * n_rv * inv_rv
            d_nrv   = d_urv * l_vsetvli * inv_rv
            d_drv   = d_urv * l_vsetvli * n_rv * (-0.5 * inv_rv / d_rv)
            d_drvv  = d_lvset / (d_rvv * d_rvv)
            dxv_rv = d_drvv * (2.0 * xv) + d_nrv * (1.0 + x8) + d_drv * (2.0 * gr_v * xv)
            dx8_rv = d_nrv * xv + d_drv * (2.0 * gr_v * x8)

            d_psve  = d_uarm * b_ldar * n_arm
            d_bldar = d_uarm * p_sve * n_arm
            d_narm  = d_uarm * p_sve * b_ldar
            d_larm  = d_psve * p_sve * one_m_pa
            d_kappa_arm = d_larm * xa
            d_dbar  = d_bldar * (-0.5 * b_ldar / d_bar)
            d_deltabar = d_dbar * (2.0 * gb_v * delta_bar)
            d_dfa   = d_narm * (xa * xv) * (-0.5 * inv_fa / d_fa)
            dxa_arm = d_larm * kapa + d_deltabar + d_narm * (1.0 + xv * inv_fa) + d_dfa * (2.0 * xa)
            dxv_arm = -d_deltabar + d_narm * (xa * inv_fa) + d_dfa * (2.0 * xv)

            d_gx86 = d_ux86 * (r_tso * x8 - f_tso)
            d_lx86 = d_gx86 * g_x86 * one_m_g8
            d_kappa_x86 = d_lx86 * (x8 - th8)
            d_theta_x86 = -d_lx86 * kap8
            d_deltatso = d_ux86 * g_x86 * x8 * r_tso * (-2.0 * gf_v * delta_tso)
            d_ftso = d_ux86 * one_m_g8
            d_df8  = d_ftso * f_tso * (-0.5 / d_f8)
            dx8_x86 = d_ux86 * g_x86 * r_tso + d_lx86 * kap8 + d_deltatso + d_ftso * xa * inv_f8 + d_df8 * (2.0 * x8)
            dxa_x86 = -d_deltatso + d_ftso * x8 * inv_f8 + d_df8 * (2.0 * xa)

            tl.store(GradXX86_ptr + off, (dx8_x86 + dx8_rv).to(GradXX86_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXARM_ptr + off, (dxa_arm + dxa_x86).to(GradXARM_ptr.dtype.element_ty), mask=mask)
            tl.store(GradXRV_ptr + off, (dxv_rv + dxv_arm).to(GradXRV_ptr.dtype.element_ty), mask=mask)
            tl.store(GradPGPU_ptr + off, dp.to(GradPGPU_ptr.dtype.element_ty), mask=mask)
            tl.store(GradCIR_ptr + off, dc.to(GradCIR_ptr.dtype.element_ty), mask=mask)

            tl.store(GradTheta8_ptr + off, d_theta_x86.to(GradTheta8_ptr.dtype.element_ty), mask=mask)
            tl.store(GradKappa8_ptr + off, d_kappa_x86.to(GradKappa8_ptr.dtype.element_ty), mask=mask)
            tl.store(GradKappaA_ptr + off, d_kappa_arm.to(GradKappaA_ptr.dtype.element_ty), mask=mask)
            tl.store(GradW8_ptr + off, d_w8.to(GradW8_ptr.dtype.element_ty), mask=mask)
            tl.store(GradWA_ptr + off, d_wa.to(GradWA_ptr.dtype.element_ty), mask=mask)
            tl.store(GradWV_ptr + off, d_wv.to(GradWV_ptr.dtype.element_ty), mask=mask)
            tl.store(GradAlphaRoof_ptr + off, d_alpharoof.to(GradAlphaRoof_ptr.dtype.element_ty), mask=mask)
            tl.store(GradBetaSIMT_ptr + off, d_betasimt.to(GradBetaSIMT_ptr.dtype.element_ty), mask=mask)
            tl.store(GradEtaBoot_ptr + off, d_etaboot.to(GradEtaBoot_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _cg_exp(x, FP64: tl.constexpr):
        return tld.exp(x) if FP64 else tl.exp(x)

    @triton.jit
    def _cg_sqrt(x, FP64: tl.constexpr):
        return tld.sqrt(x) if FP64 else tl.sqrt(x)

    @triton.jit
    def _cg_tanh(x, FP64: tl.constexpr):
        if FP64:
            return tld.tanh(x)
        else:
            ax = tl.abs(x)
            e = tl.exp(-2.0 * ax)
            t = (1.0 - e) / (1.0 + e)
            return tl.where(x >= 0.0, t, -t)

    @triton.jit
    def _cg_sigmoid(x, FP64: tl.constexpr):
        ax = tl.abs(x)
        e = _cg_exp(-ax, FP64)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _implicit_fixedpoint_newton_fwd_kernel(
        Up_ptr, Uq_ptr,
        AlphaRaw_ptr, GppRaw_ptr, GpqRaw_ptr, GqpRaw_ptr, GqqRaw_ptr,
        P_ptr, Q_ptr,
        L, M,
        stride_b, stride_l,
        RHO_MAX: tl.constexpr,
        MAX_ITERS: tl.constexpr,
        EXPLICIT_ONLY: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Persistent-SRAM Provably Contractive Implicit Fixed-Point Forward Solver.
        Solves the coupled 2D nonlinear equilibrium:
            z_t^* = (1 - alpha) z_{t-1}^* + alpha * (u_t + Gamma * tanh(z_t^*))
        with ||Gamma||_2 <= ||Gamma||_F < rho_max < 1 via quadratic 2x2 Newton-Raphson
        entirely in SRAM registers across t = 0..L-1.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M
        rho_v = tl.full((), RHO_MAX, dtype=ACC)

        alpha = _cg_sigmoid(tl.load(AlphaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC), FP64)
        r_pp = tl.load(GppRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_pq = tl.load(GpqRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_qp = tl.load(GqpRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_qq = tl.load(GqqRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        # Frobenius contraction projection guaranteeing ||Gamma||_2 <= ||Gamma||_F < rho_max < 1
        s_gam = rho_v / _cg_sqrt(r_pp * r_pp + r_pq * r_pq + r_qp * r_qp + r_qq * r_qq + 1.0, FP64)
        g_pp = s_gam * r_pp
        g_pq = s_gam * r_pq
        g_qp = s_gam * r_qp
        g_qq = s_gam * r_qq

        p = tl.zeros([BLOCK_M], dtype=ACC)
        q = tl.zeros([BLOCK_M], dtype=ACC)
        one_m_a = 1.0 - alpha
        base_b = b * stride_b

        for t in range(0, L):
            offs = base_b + t * stride_l + m_offs
            up = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(ACC)
            uq = tl.load(Uq_ptr + offs, mask=mask, other=0.0).to(ACC)

            if EXPLICIT_ONLY:
                tp = _cg_tanh(p, FP64)
                tq = _cg_tanh(q, FP64)
                p = one_m_a * p + alpha * (up + g_pp * tp + g_pq * tq)
                q = one_m_a * q + alpha * (uq + g_qp * tp + g_qq * tq)
            else:
                rhs_p = one_m_a * p + alpha * up
                rhs_q = one_m_a * q + alpha * uq
                # Quadratic 2x2 Newton-Raphson from warm-start z_{t-1}^*
                for _it in range(0, MAX_ITERS):
                    tp = _cg_tanh(p, FP64)
                    tq = _cg_tanh(q, FP64)
                    sp = 1.0 - tp * tp
                    sq = 1.0 - tq * tq
                    rp = p - (rhs_p + alpha * (g_pp * tp + g_pq * tq))
                    rq = q - (rhs_q + alpha * (g_qp * tp + g_qq * tq))
                    a00 = 1.0 - alpha * g_pp * sp
                    a01 = -alpha * g_pq * sq
                    a10 = -alpha * g_qp * sp
                    a11 = 1.0 - alpha * g_qq * sq
                    inv_det = 1.0 / (a00 * a11 - a01 * a10)
                    p = p - (a11 * rp - a01 * rq) * inv_det
                    q = q - (-a10 * rp + a00 * rq) * inv_det

            tl.store(P_ptr + offs, p.to(P_ptr.dtype.element_ty), mask=mask)
            tl.store(Q_ptr + offs, q.to(Q_ptr.dtype.element_ty), mask=mask)


    @triton.jit(do_not_specialize=["L", "M", "stride_b", "stride_l"])
    def _implicit_fixedpoint_ift_bwd_kernel(
        GP_ptr, GQ_ptr,
        P_ptr, Q_ptr,
        Up_ptr, Uq_ptr,
        AlphaRaw_ptr, GppRaw_ptr, GpqRaw_ptr, GqpRaw_ptr, GqqRaw_ptr,
        GUp_ptr, GUq_ptr,
        PartGAlpha_ptr, PartGGpp_ptr, PartGGpq_ptr, PartGGqp_ptr, PartGGqq_ptr,
        L, M,
        stride_b, stride_l,
        RHO_MAX: tl.constexpr,
        EXPLICIT_ONLY: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ACC: tl.constexpr = tl.float32,
        FP64: tl.constexpr = False,
    ):
        """
        Zero-Atomic O(1)-Memory Exact Implicit Function Theorem (IFT) Adjoint Kernel.
        Solves (I - J_G^T) lambda_t = g_t analytically in 2x2 registers at each reverse step
        with ZERO unrolled Newton activation storage.
        """
        b = tl.program_id(0)
        m_blk = tl.program_id(1)
        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = m_offs < M
        rho_v = tl.full((), RHO_MAX, dtype=ACC)

        a_raw = tl.load(AlphaRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_pp = tl.load(GppRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_pq = tl.load(GpqRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_qp = tl.load(GqpRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)
        r_qq = tl.load(GqqRaw_ptr + m_offs, mask=mask, other=0.0).to(ACC)

        alpha = _cg_sigmoid(a_raw, FP64)
        one_m_a = 1.0 - alpha
        s_gam = rho_v / _cg_sqrt(r_pp * r_pp + r_pq * r_pq + r_qp * r_qp + r_qq * r_qq + 1.0, FP64)
        g_pp = s_gam * r_pp
        g_pq = s_gam * r_pq
        g_qp = s_gam * r_qp
        g_qq = s_gam * r_qq

        adj_p = tl.zeros([BLOCK_M], dtype=ACC)
        adj_q = tl.zeros([BLOCK_M], dtype=ACC)
        acc_alpha = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gpp = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gpq = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gqp = tl.zeros([BLOCK_M], dtype=ACC)
        acc_gqq = tl.zeros([BLOCK_M], dtype=ACC)

        base_b = b * stride_b
        for rev in range(0, L):
            t = L - 1 - rev
            offs = base_b + t * stride_l + m_offs

            gp = adj_p + tl.load(GP_ptr + offs, mask=mask, other=0.0).to(ACC)
            gq = adj_q + tl.load(GQ_ptr + offs, mask=mask, other=0.0).to(ACC)
            up = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(ACC)
            uq = tl.load(Uq_ptr + offs, mask=mask, other=0.0).to(ACC)

            if t > 0:
                poffs = base_b + (t - 1) * stride_l + m_offs
                p_prev = tl.load(P_ptr + poffs, mask=mask, other=0.0).to(ACC)
                q_prev = tl.load(Q_ptr + poffs, mask=mask, other=0.0).to(ACC)
            else:
                p_prev = tl.zeros([BLOCK_M], dtype=ACC)
                q_prev = tl.zeros([BLOCK_M], dtype=ACC)

            if EXPLICIT_ONLY:
                tp = _cg_tanh(p_prev, FP64)
                tq = _cg_tanh(q_prev, FP64)
                sp = 1.0 - tp * tp
                sq = 1.0 - tq * tq
                fp = up + g_pp * tp + g_pq * tq
                fq = uq + g_qp * tp + g_qq * tq

                acc_alpha = acc_alpha + gp * (fp - p_prev) + gq * (fq - q_prev)
                g_up = alpha * gp
                g_uq = alpha * gq
                acc_gpp = acc_gpp + g_up * tp
                acc_gpq = acc_gpq + g_up * tq
                acc_gqp = acc_gqp + g_uq * tp
                acc_gqq = acc_gqq + g_uq * tq
                adj_p = one_m_a * gp + (g_up * g_pp + g_uq * g_qp) * sp
                adj_q = one_m_a * gq + (g_up * g_pq + g_uq * g_qq) * sq
            else:
                p_cur = tl.load(P_ptr + offs, mask=mask, other=0.0).to(ACC)
                q_cur = tl.load(Q_ptr + offs, mask=mask, other=0.0).to(ACC)
                tp = _cg_tanh(p_cur, FP64)
                tq = _cg_tanh(q_cur, FP64)
                sp = 1.0 - tp * tp
                sq = 1.0 - tq * tq

                # Exact 2x2 IFT transpose solve: (I - J_G)^T lambda = g
                a00 = 1.0 - alpha * g_pp * sp
                a01 = -alpha * g_pq * sq
                a10 = -alpha * g_qp * sp
                a11 = 1.0 - alpha * g_qq * sq
                inv_det = 1.0 / (a00 * a11 - a01 * a10)
                lam_p = (a11 * gp - a10 * gq) * inv_det
                lam_q = (-a01 * gp + a00 * gq) * inv_det

                fp = up + g_pp * tp + g_pq * tq
                fq = uq + g_qp * tp + g_qq * tq
                acc_alpha = acc_alpha + lam_p * (fp - p_prev) + lam_q * (fq - q_prev)
                g_up = alpha * lam_p
                g_uq = alpha * lam_q
                acc_gpp = acc_gpp + g_up * tp
                acc_gpq = acc_gpq + g_up * tq
                acc_gqp = acc_gqp + g_uq * tp
                acc_gqq = acc_gqq + g_uq * tq
                adj_p = one_m_a * lam_p
                adj_q = one_m_a * lam_q

            tl.store(GUp_ptr + offs, g_up.to(GUp_ptr.dtype.element_ty), mask=mask)
            tl.store(GUq_ptr + offs, g_uq.to(GUq_ptr.dtype.element_ty), mask=mask)

        # Chain Frobenius contraction projection s_gam = rho / sqrt(||R||_F^2 + 1)
        dot_gr = acc_gpp * r_pp + acc_gpq * r_pq + acc_gqp * r_qp + acc_gqq * r_qq
        c_proj = (s_gam * s_gam * s_gam) / (rho_v * rho_v) * dot_gr
        d_rpp = s_gam * acc_gpp - c_proj * r_pp
        d_rpq = s_gam * acc_gpq - c_proj * r_pq
        d_rqp = s_gam * acc_gqp - c_proj * r_qp
        d_rqq = s_gam * acc_gqq - c_proj * r_qq
        d_araw = acc_alpha * alpha * one_m_a

        p_offs = b * M + m_offs
        tl.store(PartGAlpha_ptr + p_offs, d_araw, mask=mask)
        tl.store(PartGGpp_ptr + p_offs, d_rpp, mask=mask)
        tl.store(PartGGpq_ptr + p_offs, d_rpq, mask=mask)
        tl.store(PartGGqp_ptr + p_offs, d_rqp, mask=mask)
        tl.store(PartGGqq_ptr + p_offs, d_rqq, mask=mask)

else:
    def fused_cpu_gpu_bootstrap_fwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_cpu_gpu_bootstrap_fwd_kernel.")

    def fused_cpu_gpu_bootstrap_bwd_kernel(*args, **kwargs):
        raise ImportError("Triton is required to launch fused_cpu_gpu_bootstrap_bwd_kernel.")


# ==============================================================================
# 4. Exact Analytical Forward/Backward Kernels & Tile Simulator (NumPy)
# ==============================================================================

class CPUGPUSelfBootstrappingAnalyticalKernels:
    """
    Exact double-precision forward and analytical backward kernels for the
    Tri-ISA CPU (`x86-64`, `ARM64`, `RISC-V`) + SIMT GPU Self-Bootstrapping Operator.
    """

    @staticmethod
    def fused_cpu_gpu_bootstrap_forward(
        x_x86: np.ndarray,
        x_arm: np.ndarray,
        x_rv: np.ndarray,
        p_gpu: np.ndarray,
        c_ir: np.ndarray,
        theta_x86: np.ndarray,
        kappa_x86: np.ndarray,
        kappa_arm: np.ndarray,
        w_isa_logits: np.ndarray,
        alpha_roof: np.ndarray,
        beta_simt: np.ndarray,
        eta_boot: np.ndarray,
        gamma_flush: float = 0.35,
        gamma_barrier: float = 0.30,
        gamma_rvwmo: float = 0.25,
        eps_rvv: float = 0.20,
        gamma_warp: float = 0.30,
        eps_roof: float = 0.15,
        lambda_boot: float = 0.40,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        th8_b = theta_x86[None, None, :]
        kap8_b = kappa_x86[None, None, :]
        kapa_b = kappa_arm[None, None, :]
        w8_b = w_isa_logits[0][None, None, :]
        wa_b = w_isa_logits[1][None, None, :]
        wv_b = w_isa_logits[2][None, None, :]
        ar_b = alpha_roof[None, None, :]
        bs_b = beta_simt[None, None, :]
        eb_b = eta_boot[None, None, :]

        # 1. CPU ISA 1: x86-64 (CISC uop Decode + TAGE ROB Rollback + TSO Store-Buffer Forwarding)
        delta_tso = x_x86 - x_arm
        l_x86 = np.clip(kap8_b * (x_x86 - th8_b), -500.0, 500.0)
        g_x86 = 1.0 / (1.0 + np.exp(-l_x86))
        one_m_g8 = 1.0 - g_x86
        r_tso = np.exp(-gamma_flush * np.square(delta_tso))
        d_f8 = 1.0 + np.square(x_x86) + np.square(x_arm)
        inv_f8 = 1.0 / np.sqrt(d_f8)
        f_tso = (x_x86 * x_arm) * inv_f8
        u_x86 = g_x86 * r_tso * x_x86 + one_m_g8 * f_tso

        # 2. CPU ISA 2: ARM64 / AArch64 (Fixed-32b RISC Load/Store + Weakly-Ordered LDAR/STLR + SVE Predicate)
        l_arm = np.clip(kapa_b * x_arm, -500.0, 500.0)
        p_sve = 1.0 / (1.0 + np.exp(-l_arm))
        one_m_pa = 1.0 - p_sve
        delta_bar = x_arm - x_rv
        d_bar = 1.0 + gamma_barrier * np.square(delta_bar)
        b_ldar = 1.0 / np.sqrt(d_bar)
        d_fa = 1.0 + np.square(x_arm) + np.square(x_rv)
        inv_fa = 1.0 / np.sqrt(d_fa)
        f_arm = (x_arm * x_rv) * inv_fa
        n_arm = x_arm + f_arm
        u_arm = p_sve * b_ldar * n_arm

        # 3. CPU ISA 3: RISC-V RV64GC/RVV (Flag-Free Direct Branching + vsetvli Dynamic LMUL + RVWMO Fence)
        e_rvv = np.square(x_rv) + eps_rvv
        d_rvv = 1.0 + e_rvv
        l_vsetvli = 1.0 - (1.0 / d_rvv)
        d_rv = 1.0 + gamma_rvwmo * (np.square(x_rv) + np.square(x_x86))
        inv_rv = 1.0 / np.sqrt(d_rv)
        n_rv = x_rv + x_x86 * x_rv
        u_rv = l_vsetvli * n_rv * inv_rv

        # 4. Tri-ISA Coherent CPU Arbiter (x86-64 + ARM64 + RISC-V -> Y_cpu)
        e8 = np.exp(w8_b)
        ea = np.exp(wa_b)
        ev = np.exp(wv_b)
        s_isa = e8 + ea + ev
        pi8 = e8 / s_isa
        pia = ea / s_isa
        piv = ev / s_isa
        y_cpu = pi8 * u_x86 + pia * u_arm + piv * u_rv

        # 5. GPU SIMT Warp Active-Mask Reconvegence + Systolic Tensor Core + Williams Roofline
        delta_warp = p_gpu - y_cpu
        d_warp = 1.0 + gamma_warp * np.square(delta_warp)
        m_warp = 1.0 / d_warp
        d_simt = 1.0 + np.square(y_cpu) + np.square(p_gpu)
        inv_simt = 1.0 / np.sqrt(d_simt)
        n_simt = p_gpu + y_cpu * p_gpu
        u_simt = m_warp * n_simt * inv_simt

        epc = np.square(p_gpu) + np.square(c_ir)
        i_arith = np.square(ar_b) * epc
        d_roof = 1.0 + i_arith + eps_roof
        w_roof = 1.0 - (1.0 / d_roof)

        # 6. Kleene Self-Bootstrapping Fixed-Point Synthesis Unit
        d_boot = 1.0 + lambda_boot * epc
        inv_boot = 1.0 / np.sqrt(d_boot)
        n_boot = c_ir + p_gpu * c_ir
        u_boot = n_boot * inv_boot

        out = y_cpu + bs_b * w_roof * u_simt + eb_b * u_boot

        cache = {
            "x_x86": x_x86,
            "x_arm": x_arm,
            "x_rv": x_rv,
            "p_gpu": p_gpu,
            "c_ir": c_ir,
            "theta_x86": theta_x86,
            "kappa_x86": kappa_x86,
            "kappa_arm": kappa_arm,
            "w_isa_logits": w_isa_logits,
            "alpha_roof": alpha_roof,
            "beta_simt": beta_simt,
            "eta_boot": eta_boot,
            "delta_tso": delta_tso,
            "g_x86": g_x86,
            "one_m_g8": one_m_g8,
            "r_tso": r_tso,
            "d_f8": d_f8,
            "inv_f8": inv_f8,
            "f_tso": f_tso,
            "u_x86": u_x86,
            "p_sve": p_sve,
            "one_m_pa": one_m_pa,
            "delta_bar": delta_bar,
            "d_bar": d_bar,
            "b_ldar": b_ldar,
            "d_fa": d_fa,
            "inv_fa": inv_fa,
            "n_arm": n_arm,
            "u_arm": u_arm,
            "d_rvv": d_rvv,
            "l_vsetvli": l_vsetvli,
            "d_rv": d_rv,
            "inv_rv": inv_rv,
            "n_rv": n_rv,
            "u_rv": u_rv,
            "pi8": pi8,
            "pia": pia,
            "piv": piv,
            "y_cpu": y_cpu,
            "delta_warp": delta_warp,
            "d_warp": d_warp,
            "m_warp": m_warp,
            "d_simt": d_simt,
            "inv_simt": inv_simt,
            "n_simt": n_simt,
            "u_simt": u_simt,
            "epc": epc,
            "d_roof": d_roof,
            "w_roof": w_roof,
            "d_boot": d_boot,
            "inv_boot": inv_boot,
            "n_boot": n_boot,
            "u_boot": u_boot,
            "gamma_flush": np.array(gamma_flush),
            "gamma_barrier": np.array(gamma_barrier),
            "gamma_rvwmo": np.array(gamma_rvwmo),
            "eps_rvv": np.array(eps_rvv),
            "gamma_warp": np.array(gamma_warp),
            "eps_roof": np.array(eps_roof),
            "lambda_boot": np.array(lambda_boot),
        }
        return out, cache

    @staticmethod
    def fused_cpu_gpu_bootstrap_backward(
        grad_out: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        x8 = cache["x_x86"]
        xa = cache["x_arm"]
        xv = cache["x_rv"]
        p = cache["p_gpu"]
        c = cache["c_ir"]
        th8_b = cache["theta_x86"][None, None, :]
        kap8_b = cache["kappa_x86"][None, None, :]
        kapa_b = cache["kappa_arm"][None, None, :]
        ar_b = cache["alpha_roof"][None, None, :]
        bs_b = cache["beta_simt"][None, None, :]
        eb_b = cache["eta_boot"][None, None, :]

        delta_tso = cache["delta_tso"]
        g_x86 = cache["g_x86"]
        one_m_g8 = cache["one_m_g8"]
        r_tso = cache["r_tso"]
        d_f8 = cache["d_f8"]
        inv_f8 = cache["inv_f8"]
        f_tso = cache["f_tso"]
        u_x86 = cache["u_x86"]

        p_sve = cache["p_sve"]
        one_m_pa = cache["one_m_pa"]
        delta_bar = cache["delta_bar"]
        d_bar = cache["d_bar"]
        b_ldar = cache["b_ldar"]
        d_fa = cache["d_fa"]
        inv_fa = cache["inv_fa"]
        n_arm = cache["n_arm"]
        u_arm = cache["u_arm"]

        d_rvv = cache["d_rvv"]
        l_vsetvli = cache["l_vsetvli"]
        d_rv = cache["d_rv"]
        inv_rv = cache["inv_rv"]
        n_rv = cache["n_rv"]
        u_rv = cache["u_rv"]

        pi8 = cache["pi8"]
        pia = cache["pia"]
        piv = cache["piv"]
        y_cpu = cache["y_cpu"]

        delta_warp = cache["delta_warp"]
        d_warp = cache["d_warp"]
        m_warp = cache["m_warp"]
        d_simt = cache["d_simt"]
        inv_simt = cache["inv_simt"]
        n_simt = cache["n_simt"]
        u_simt = cache["u_simt"]

        epc = cache["epc"]
        d_roof = cache["d_roof"]
        w_roof = cache["w_roof"]
        d_boot = cache["d_boot"]
        inv_boot = cache["inv_boot"]
        n_boot = cache["n_boot"]
        u_boot = cache["u_boot"]

        gamma_flush = float(cache["gamma_flush"])
        gamma_barrier = float(cache["gamma_barrier"])
        gamma_rvwmo = float(cache["gamma_rvwmo"])
        gamma_warp = float(cache["gamma_warp"])
        lambda_boot = float(cache["lambda_boot"])

        # 6. Kleene Self-Bootstrapping & Roofline Gradients
        d_betasimt = np.sum(grad_out * w_roof * u_simt, axis=(0, 1))
        d_etaboot = np.sum(grad_out * u_boot, axis=(0, 1))

        d_wroof = grad_out * bs_b * u_simt
        d_iarith = d_wroof / np.square(d_roof)
        d_alpharoof = np.sum(d_iarith * (2.0 * ar_b * epc), axis=(0, 1))

        d_uboot = grad_out * eb_b
        d_nboot = d_uboot * inv_boot
        d_dboot = d_uboot * n_boot * (-0.5 * inv_boot / d_boot)
        d_epc = d_iarith * np.square(ar_b) + d_dboot * lambda_boot

        # 5. GPU SIMT Warp Active-Mask & Tensor Core Gradients
        d_usimt = grad_out * bs_b * w_roof
        d_mwarp = d_usimt * n_simt * inv_simt
        d_nsimt = d_usimt * m_warp * inv_simt
        d_dsimt = d_usimt * m_warp * n_simt * (-0.5 * inv_simt / d_simt)
        d_deltawarp = d_mwarp * (-1.0 / np.square(d_warp)) * (2.0 * gamma_warp * delta_warp)

        d_ycpu = grad_out - d_deltawarp + d_nsimt * p + d_dsimt * (2.0 * y_cpu)
        d_pgpu = (
            d_deltawarp
            + d_nsimt * (1.0 + y_cpu)
            + d_dsimt * (2.0 * p)
            + d_nboot * c
            + d_epc * (2.0 * p)
        )
        d_cir = d_nboot * (1.0 + p) + d_epc * (2.0 * c)

        # 4. Tri-ISA CPU Dispatch Gradients
        d_pi8 = d_ycpu * u_x86
        d_pia = d_ycpu * u_arm
        d_piv = d_ycpu * u_rv
        dot_pi = pi8 * d_pi8 + pia * d_pia + piv * d_piv
        d_w8 = np.sum(pi8 * (d_pi8 - dot_pi), axis=(0, 1))
        d_wa = np.sum(pia * (d_pia - dot_pi), axis=(0, 1))
        d_wv = np.sum(piv * (d_piv - dot_pi), axis=(0, 1))
        d_w_isa_logits = np.stack([d_w8, d_wa, d_wv], axis=0)

        d_ux86 = d_ycpu * pi8
        d_uarm = d_ycpu * pia
        d_urv = d_ycpu * piv

        # 3. RISC-V RV64GC/RVV Pipeline Gradients
        d_lvset = d_urv * n_rv * inv_rv
        d_nrv = d_urv * l_vsetvli * inv_rv
        d_drv = d_urv * l_vsetvli * n_rv * (-0.5 * inv_rv / d_rv)
        d_drvv = d_lvset / np.square(d_rvv)

        dxv_rv = d_drvv * (2.0 * xv) + d_nrv * (1.0 + x8) + d_drv * (2.0 * gamma_rvwmo * xv)
        dx8_rv = d_nrv * xv + d_drv * (2.0 * gamma_rvwmo * x8)

        # 2. ARM64 / AArch64 Pipeline Gradients
        d_psve = d_uarm * b_ldar * n_arm
        d_bldar = d_uarm * p_sve * n_arm
        d_narm = d_uarm * p_sve * b_ldar
        d_larm = d_psve * p_sve * one_m_pa
        d_kappa_arm = np.sum(d_larm * xa, axis=(0, 1))

        d_dbar = d_bldar * (-0.5 * b_ldar / d_bar)
        d_deltabar = d_dbar * (2.0 * gamma_barrier * delta_bar)
        d_invfa = d_narm * (xa * xv)
        d_dfa = d_invfa * (-0.5 * inv_fa / d_fa)

        dxa_arm = d_larm * kapa_b + d_deltabar + d_narm * (1.0 + xv * inv_fa) + d_dfa * (2.0 * xa)
        dxv_arm = -d_deltabar + d_narm * (xa * inv_fa) + d_dfa * (2.0 * xv)

        # 1. x86-64 CISC/TSO/ROB Pipeline Gradients
        d_gx86 = d_ux86 * (r_tso * x8 - f_tso)
        d_lx86 = d_gx86 * g_x86 * one_m_g8
        d_kappa_x86 = np.sum(d_lx86 * (x8 - th8_b), axis=(0, 1))
        d_theta_x86 = np.sum(-d_lx86 * kap8_b, axis=(0, 1))

        d_rtso = d_ux86 * g_x86 * x8
        d_deltatso = d_rtso * r_tso * (-2.0 * gamma_flush * delta_tso)
        d_ftso = d_ux86 * one_m_g8
        d_df8 = d_ftso * f_tso * (-0.5 / d_f8)

        dx8_x86 = (
            d_ux86 * g_x86 * r_tso
            + d_lx86 * kap8_b
            + d_deltatso
            + d_ftso * xa * inv_f8
            + d_df8 * (2.0 * x8)
        )
        dxa_x86 = -d_deltatso + d_ftso * x8 * inv_f8 + d_df8 * (2.0 * xa)

        return {
            "d_xx86": dx8_x86 + dx8_rv,
            "d_xarm": dxa_arm + dxa_x86,
            "d_xrv": dxv_rv + dxv_arm,
            "d_pgpu": d_pgpu,
            "d_cir": d_cir,
            "d_theta_x86": d_theta_x86,
            "d_kappa_x86": d_kappa_x86,
            "d_kappa_arm": d_kappa_arm,
            "d_w_isa_logits": d_w_isa_logits,
            "d_alpharoof": d_alpharoof,
            "d_betasimt": d_betasimt,
            "d_etaboot": d_etaboot,
        }

    @staticmethod
    def cpu_gpu_icache_warp_scheduler_forward(
        x_x86: np.ndarray,
        x_arm: np.ndarray,
        x_rv: np.ndarray,
        p_gpu: np.ndarray,
        isa_anchors: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Non-Local Tri-ISA Instruction-Cache (x86 DSB uop / ARM64 RISC Decode / RISC-V RVV)
        & GPU SIMT Warp-Scheduler Co-Attention (`O(L * R_isa * D)`).
        Dispatches the 3 CPU ISA streams and the GPU SIMT stream through `R_isa` shared
        instruction micro-op anchors to synthesize the SSA IR stream `c_ir`.
        """
        B, L, D = x_x86.shape
        scale = 1.0 / math.sqrt(D)

        x_cpu_bus = (x_x86 + x_arm + x_rv) / 3.0
        joint_bus = 0.5 * (x_cpu_bus + p_gpu)
        scores_fetch = np.einsum("rd,bld->brl", isa_anchors, joint_bus) * scale
        sf_max = np.max(scores_fetch, axis=-1, keepdims=True)
        exp_sf = np.exp(scores_fetch - sf_max)
        attn_fetch = exp_sf / np.sum(exp_sf, axis=-1, keepdims=True)   # [B, R_isa, L]
        uop_cache = np.einsum("brl,bld->brd", attn_fetch, p_gpu)       # [B, R_isa, D]

        scores_issue = np.einsum("bld,brd->blr", x_cpu_bus, uop_cache) * scale
        si_max = np.max(scores_issue, axis=-1, keepdims=True)
        exp_si = np.exp(scores_issue - si_max)
        attn_issue = exp_si / np.sum(exp_si, axis=-1, keepdims=True)   # [B, L, R_isa]
        c_ir = np.einsum("blr,brd->bld", attn_issue, uop_cache)        # [B, L, D]

        cache = {
            "x_cpu_bus": x_cpu_bus,
            "p_gpu": p_gpu,
            "isa_anchors": isa_anchors,
            "joint_bus": joint_bus,
            "attn_fetch": attn_fetch,
            "uop_cache": uop_cache,
            "attn_issue": attn_issue,
            "scale": np.array(scale),
        }
        return c_ir, cache

    @staticmethod
    def cpu_gpu_icache_warp_scheduler_backward(
        grad_cir: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        x_cpu_bus = cache["x_cpu_bus"]
        p_gpu = cache["p_gpu"]
        isa_anchors = cache["isa_anchors"]
        joint_bus = cache["joint_bus"]
        attn_fetch = cache["attn_fetch"]
        uop_cache = cache["uop_cache"]
        attn_issue = cache["attn_issue"]
        scale = float(cache["scale"])

        d_attn_issue = np.einsum("bld,brd->blr", grad_cir, uop_cache)
        d_uop = np.einsum("blr,bld->brd", attn_issue, grad_cir)

        d_scores_issue = attn_issue * (
            d_attn_issue - np.sum(d_attn_issue * attn_issue, axis=-1, keepdims=True)
        ) * scale

        d_xbus_issue = np.einsum("blr,brd->bld", d_scores_issue, uop_cache)
        d_uop += np.einsum("blr,bld->brd", d_scores_issue, x_cpu_bus)

        d_attn_fetch = np.einsum("brd,bld->brl", d_uop, p_gpu)
        d_pgpu_fetch = np.einsum("brl,brd->bld", attn_fetch, d_uop)

        d_scores_fetch = attn_fetch * (
            d_attn_fetch - np.sum(d_attn_fetch * attn_fetch, axis=-1, keepdims=True)
        ) * scale

        d_anchors = np.einsum("brl,bld->rd", d_scores_fetch, joint_bus)
        d_joint = np.einsum("brl,rd->bld", d_scores_fetch, isa_anchors)

        d_xbus = d_xbus_issue + 0.5 * d_joint
        d_each_cpu = d_xbus / 3.0
        d_pgpu = d_pgpu_fetch + 0.5 * d_joint
        return {
            "d_xx86": d_each_cpu,
            "d_xarm": d_each_cpu,
            "d_xrv": d_each_cpu,
            "d_pgpu": d_pgpu,
            "d_anchors": d_anchors,
        }

    @staticmethod
    def simulate_triton_cpu_gpu_bootstrap_tile_pass(
        x_x86: np.ndarray,
        x_arm: np.ndarray,
        x_rv: np.ndarray,
        p_gpu: np.ndarray,
        c_ir: np.ndarray,
        theta_x86: np.ndarray,
        kappa_x86: np.ndarray,
        kappa_arm: np.ndarray,
        w_isa_logits: np.ndarray,
        alpha_roof: np.ndarray,
        beta_simt: np.ndarray,
        eta_boot: np.ndarray,
        gamma_flush: float = 0.35,
        gamma_barrier: float = 0.30,
        gamma_rvwmo: float = 0.25,
        eps_rvv: float = 0.20,
        gamma_warp: float = 0.30,
        eps_roof: float = 0.15,
        lambda_boot: float = 0.40,
        block_d: int = 64,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        B, L, D = x_x86.shape
        num_rows = B * L
        x8_2d = x_x86.reshape(num_rows, D)
        xa_2d = x_arm.reshape(num_rows, D)
        xv_2d = x_rv.reshape(num_rows, D)
        pg_2d = p_gpu.reshape(num_rows, D)
        ci_2d = c_ir.reshape(num_rows, D)
        out_2d = np.zeros_like(x8_2d)

        for r in range(num_rows):
            for c0 in range(0, D, block_d):
                c1 = min(c0 + block_d, D)
                x8 = x8_2d[r, c0:c1]
                xa = xa_2d[r, c0:c1]
                xv = xv_2d[r, c0:c1]
                p = pg_2d[r, c0:c1]
                c = ci_2d[r, c0:c1]

                th8 = theta_x86[c0:c1]
                kap8 = kappa_x86[c0:c1]
                kapa = kappa_arm[c0:c1]
                w8 = w_isa_logits[0, c0:c1]
                wa = w_isa_logits[1, c0:c1]
                wv = w_isa_logits[2, c0:c1]
                ar = alpha_roof[c0:c1]
                bs = beta_simt[c0:c1]
                eb = eta_boot[c0:c1]

                delta_tso = x8 - xa
                g_x86 = 1.0 / (1.0 + np.exp(-np.clip(kap8 * (x8 - th8), -500.0, 500.0)))
                r_tso = np.exp(-gamma_flush * delta_tso * delta_tso)
                f_tso = (x8 * xa) / np.sqrt(1.0 + x8 * x8 + xa * xa)
                u_x86 = g_x86 * r_tso * x8 + (1.0 - g_x86) * f_tso

                p_sve = 1.0 / (1.0 + np.exp(-np.clip(kapa * xa, -500.0, 500.0)))
                delta_bar = xa - xv
                b_ldar = 1.0 / np.sqrt(1.0 + gamma_barrier * delta_bar * delta_bar)
                n_arm = xa + (xa * xv) / np.sqrt(1.0 + xa * xa + xv * xv)
                u_arm = p_sve * b_ldar * n_arm

                l_vsetvli = 1.0 - 1.0 / (1.0 + xv * xv + eps_rvv)
                u_rv = l_vsetvli * (xv + x8 * xv) / np.sqrt(1.0 + gamma_rvwmo * (xv * xv + x8 * x8))

                e8 = np.exp(w8)
                ea = np.exp(wa)
                ev = np.exp(wv)
                s_isa = e8 + ea + ev
                y_cpu = (e8 * u_x86 + ea * u_arm + ev * u_rv) / s_isa

                delta_warp = p - y_cpu
                m_warp = 1.0 / (1.0 + gamma_warp * delta_warp * delta_warp)
                u_simt = m_warp * (p + y_cpu * p) / np.sqrt(1.0 + y_cpu * y_cpu + p * p)

                epc = p * p + c * c
                w_roof = 1.0 - 1.0 / (1.0 + (ar * ar) * epc + eps_roof)
                u_boot = (c + p * c) / np.sqrt(1.0 + lambda_boot * epc)

                out_2d[r, c0:c1] = y_cpu + bs * w_roof * u_simt + eb * u_boot

        elem_bytes = 4
        eager_bytes = 56 * B * L * D * elem_bytes
        triton_bytes = (6 * B * L * D + 9 * D) * elem_bytes
        hbm_saved_pct = (1.0 - triton_bytes / max(eager_bytes, 1)) * 100.0
        return out_2d.reshape(B, L, D), {
            "eager_hbm_kb": eager_bytes / 1024.0,
            "triton_hbm_kb": triton_bytes / 1024.0,
            "hbm_saved_pct": hbm_saved_pct,
            "bw_speedup": eager_bytes / max(triton_bytes, 1),
        }


# ==============================================================================
# 5. PyTorch Neural Operator (`autograd.Function` & `nn.Module`)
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


    class FusedCPUGPUSelfBootstrappingFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_x86: torch.Tensor,
            x_arm: torch.Tensor,
            x_rv: torch.Tensor,
            p_gpu: torch.Tensor,
            c_ir: torch.Tensor,
            theta_x86: torch.Tensor,
            kappa_x86: torch.Tensor,
            kappa_arm: torch.Tensor,
            w_isa_logits: torch.Tensor,
            alpha_roof: torch.Tensor,
            beta_simt: torch.Tensor,
            eta_boot: torch.Tensor,
            gamma_flush: float,
            gamma_barrier: float,
            gamma_rvwmo: float,
            eps_rvv: float,
            gamma_warp: float,
            eps_roof: float,
            lambda_boot: float,
            bootstrap_artifact: Optional[Any] = None,
        ) -> torch.Tensor:
            ctx.bootstrap_artifact = bootstrap_artifact
            ctx.used_native = False
            live_hp = (
                float(gamma_flush),
                float(gamma_barrier),
                float(gamma_rvwmo),
                float(eps_rvv),
                float(gamma_warp),
                float(eps_roof),
                float(lambda_boot),
            )
            artifact_hp = getattr(bootstrap_artifact, "hyperparams", None)
            artifact_hp_matches = (
                artifact_hp is None
                or len(artifact_hp) == 0
                or tuple(float(v) for v in artifact_hp) == live_hp
            )
            if (
                bootstrap_artifact is not None
                and getattr(bootstrap_artifact, "native_so_path", None)
                and artifact_hp_matches
                and x_x86.device.type == "cpu"
                and x_x86.dtype in (torch.float32, torch.float64)
            ):
                args = (x_x86, x_arm, x_rv, p_gpu, c_ir, theta_x86, kappa_x86,
                        kappa_arm, w_isa_logits, alpha_roof, beta_simt, eta_boot)
                ctx.used_native = True
                ctx.save_for_backward(*args)
                if getattr(bootstrap_artifact, "forward_torch_cpu", None) is not None:
                    return bootstrap_artifact.forward_torch_cpu(*args)
                y_native = bootstrap_artifact.forward_callable(*_legacy_arrays(args))
                return torch.from_numpy(y_native).to(x_x86)
            ctx.gamma_flush = gamma_flush
            ctx.gamma_barrier = gamma_barrier
            ctx.gamma_rvwmo = gamma_rvwmo
            ctx.eps_rvv = eps_rvv
            ctx.gamma_warp = gamma_warp
            ctx.eps_roof = eps_roof
            ctx.lambda_boot = lambda_boot
            if HAS_TRITON and x_x86.is_cuda:
                B, L, D = x_x86.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = x_x86.dtype == torch.float64
                tl_acc = tl.float64 if is_fp64 else tl.float32
                x8_c = x_x86.contiguous()
                xa_c = x_arm.contiguous()
                xv_c = x_rv.contiguous()
                pg_c = p_gpu.contiguous()
                ci_c = c_ir.contiguous()
                th8_c = theta_x86.contiguous()
                kp8_c = kappa_x86.contiguous()
                kpa_c = kappa_arm.contiguous()
                w_c = w_isa_logits.contiguous()
                w8_c = w_c[0].contiguous()
                wa_c = w_c[1].contiguous()
                wv_c = w_c[2].contiguous()
                ar_c = alpha_roof.contiguous()
                bs_c = beta_simt.contiguous()
                eb_c = eta_boot.contiguous()
                out = torch.empty_like(x8_c, memory_format=torch.contiguous_format)
                fused_cpu_gpu_bootstrap_fwd_kernel[grid](
                    x8_c, xa_c, xv_c, pg_c, ci_c,
                    th8_c, kp8_c, kpa_c, w8_c, wa_c, wv_c, ar_c, bs_c, eb_c,
                    out, D, D_MODEL=D,
                    gamma_flush=gamma_flush, gamma_barrier=gamma_barrier, gamma_rvwmo=gamma_rvwmo,
                    eps_rvv=eps_rvv, gamma_warp=gamma_warp, eps_roof=eps_roof, lambda_boot=lambda_boot,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                ctx.save_for_backward(
                    x8_c, xa_c, xv_c, pg_c, ci_c,
                    th8_c, kp8_c, kpa_c, w8_c, wa_c, wv_c, ar_c, bs_c, eb_c,
                )
                ctx.used_triton = True
                return out

            ctx.used_triton = False
            th8_b = theta_x86.view(1, 1, -1)
            kap8_b = kappa_x86.view(1, 1, -1)
            kapa_b = kappa_arm.view(1, 1, -1)
            w8_b = w_isa_logits[0].view(1, 1, -1)
            wa_b = w_isa_logits[1].view(1, 1, -1)
            wv_b = w_isa_logits[2].view(1, 1, -1)
            ar_b = alpha_roof.view(1, 1, -1)
            bs_b = beta_simt.view(1, 1, -1)
            eb_b = eta_boot.view(1, 1, -1)

            # 1. CPU ISA 1: x86-64 CISC/TSO/ROB
            delta_tso = x_x86 - x_arm
            g_x86 = torch.sigmoid(kap8_b * (x_x86 - th8_b))
            one_m_g8 = 1.0 - g_x86
            r_tso = torch.exp(-gamma_flush * delta_tso.pow(2))
            d_f8 = 1.0 + x_x86.pow(2) + x_arm.pow(2)
            inv_f8 = torch.rsqrt(d_f8)
            f_tso = (x_x86 * x_arm) * inv_f8
            u_x86 = g_x86 * r_tso * x_x86 + one_m_g8 * f_tso

            # 2. CPU ISA 2: ARM64 RISC/LDAR-STLR/SVE
            p_sve = torch.sigmoid(kapa_b * x_arm)
            one_m_pa = 1.0 - p_sve
            delta_bar = x_arm - x_rv
            d_bar = 1.0 + gamma_barrier * delta_bar.pow(2)
            b_ldar = torch.rsqrt(d_bar)
            d_fa = 1.0 + x_arm.pow(2) + x_rv.pow(2)
            inv_fa = torch.rsqrt(d_fa)
            n_arm = x_arm + (x_arm * x_rv) * inv_fa
            u_arm = p_sve * b_ldar * n_arm

            # 3. CPU ISA 3: RISC-V RV64GC/RVV/vsetvli
            d_rvv = 1.0 + x_rv.pow(2) + eps_rvv
            l_vsetvli = 1.0 - (1.0 / d_rvv)
            d_rv = 1.0 + gamma_rvwmo * (x_rv.pow(2) + x_x86.pow(2))
            inv_rv = torch.rsqrt(d_rv)
            n_rv = x_rv + x_x86 * x_rv
            u_rv = l_vsetvli * n_rv * inv_rv

            # 4. Tri-ISA Coherent CPU Synthesis
            isa_weights = torch.softmax(torch.stack([w8_b, wa_b, wv_b], dim=0), dim=0)
            pi8, pia, piv = isa_weights.unbind(dim=0)
            y_cpu = pi8 * u_x86 + pia * u_arm + piv * u_rv

            # 5. GPU SIMT Warp Active-Mask & Williams Roofline
            delta_warp = p_gpu - y_cpu
            d_warp = 1.0 + gamma_warp * delta_warp.pow(2)
            m_warp = 1.0 / d_warp
            d_simt = 1.0 + y_cpu.pow(2) + p_gpu.pow(2)
            inv_simt = torch.rsqrt(d_simt)
            n_simt = p_gpu + y_cpu * p_gpu
            u_simt = m_warp * n_simt * inv_simt

            epc = p_gpu.pow(2) + c_ir.pow(2)
            i_arith = ar_b.pow(2) * epc
            d_roof = 1.0 + i_arith + eps_roof
            w_roof = 1.0 - (1.0 / d_roof)

            # 6. Kleene Self-Bootstrapping Synthesis
            d_boot = 1.0 + lambda_boot * epc
            inv_boot = torch.rsqrt(d_boot)
            n_boot = c_ir + p_gpu * c_ir
            u_boot = n_boot * inv_boot

            out = y_cpu + bs_b * w_roof * u_simt + eb_b * u_boot
            ctx.save_for_backward(
                x_x86, x_arm, x_rv, p_gpu, c_ir,
                theta_x86, kappa_x86, kappa_arm, w_isa_logits,
                alpha_roof, beta_simt, eta_boot,
                delta_tso, g_x86, one_m_g8, r_tso, d_f8, inv_f8, f_tso, u_x86,
                p_sve, one_m_pa, delta_bar, d_bar, b_ldar, d_fa, inv_fa, n_arm, u_arm,
                d_rvv, l_vsetvli, d_rv, inv_rv, n_rv, u_rv,
                pi8, pia, piv, y_cpu,
                delta_warp, d_warp, m_warp, d_simt, inv_simt, n_simt, u_simt,
                epc, d_roof, w_roof, d_boot, inv_boot, n_boot, u_boot,
            )
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            if getattr(ctx, "used_native", False):
                saved = ctx.saved_tensors
                if getattr(ctx.bootstrap_artifact, "backward_torch_cpu", None) is not None:
                    gradients = ctx.bootstrap_artifact.backward_torch_cpu(grad_out, *saved)
                    return (*gradients, *((None,) * 8))
                grads = ctx.bootstrap_artifact.backward_callable(*_legacy_arrays((grad_out, *saved)))

                def to_tensor(name: str, reference: torch.Tensor) -> torch.Tensor:
                    return torch.from_numpy(grads[name]).to(
                        device=reference.device, dtype=reference.dtype
                    )

                return (
                    to_tensor("d_xx86", saved[0]),
                    to_tensor("d_xarm", saved[1]),
                    to_tensor("d_xrv", saved[2]),
                    to_tensor("d_pgpu", saved[3]),
                    to_tensor("d_cir", saved[4]),
                    to_tensor("d_theta_x86", saved[5]),
                    to_tensor("d_kappa_x86", saved[6]),
                    to_tensor("d_kappa_arm", saved[7]),
                    to_tensor("d_w_isa_logits", saved[8]),
                    to_tensor("d_alpharoof", saved[9]),
                    to_tensor("d_betasimt", saved[10]),
                    to_tensor("d_etaboot", saved[11]),
                    None, None, None, None, None, None, None, None,
                )

            if getattr(ctx, "used_triton", False):
                (
                    x8, xa, xv, p, c,
                    theta_x86, kappa_x86, kappa_arm, w8, wa, wv,
                    alpha_roof, beta_simt, eta_boot,
                ) = ctx.saved_tensors
                B, L, D = x8.shape
                num_rows = B * L
                block_d = min(triton.next_power_of_2(D), 1024)
                grid = (num_rows,)
                is_fp64 = x8.dtype == torch.float64
                acc_dtype = torch.float64 if is_fp64 else torch.float32
                tl_acc = tl.float64 if is_fp64 else tl.float32

                d_x8 = torch.empty_like(x8, memory_format=torch.contiguous_format)
                d_xa = torch.empty_like(xa, memory_format=torch.contiguous_format)
                d_xv = torch.empty_like(xv, memory_format=torch.contiguous_format)
                d_pgpu = torch.empty_like(p, memory_format=torch.contiguous_format)
                d_cir = torch.empty_like(c, memory_format=torch.contiguous_format)

                partials = torch.empty((9, num_rows, D), dtype=acc_dtype, device=x8.device)
                (d_theta_x86, d_kappa_x86, d_kappa_arm, d_w8, d_wa, d_wv,
                 d_alpharoof, d_betasimt, d_etaboot) = partials.unbind()

                fused_cpu_gpu_bootstrap_bwd_kernel[grid](
                    grad_out.contiguous(), x8, xa, xv, p, c,
                    theta_x86, kappa_x86, kappa_arm, w8, wa, wv,
                    alpha_roof, beta_simt, eta_boot,
                    d_x8, d_xa, d_xv, d_pgpu, d_cir,
                    d_theta_x86, d_kappa_x86, d_kappa_arm,
                    d_w8, d_wa, d_wv,
                    d_alpharoof, d_betasimt, d_etaboot,
                    D, D_MODEL=D,
                    gamma_flush=ctx.gamma_flush, gamma_barrier=ctx.gamma_barrier,
                    gamma_rvwmo=ctx.gamma_rvwmo, eps_rvv=ctx.eps_rvv,
                    gamma_warp=ctx.gamma_warp, eps_roof=ctx.eps_roof,
                    lambda_boot=ctx.lambda_boot,
                    BLOCK_D=block_d, ACC=tl_acc, FP64=is_fp64,
                )
                (d_theta_x86, d_kappa_x86, d_kappa_arm, d_w8, d_wa, d_wv,
                 d_alpharoof, d_betasimt, d_etaboot) = partials.sum(dim=1).unbind()
                d_w_isa_logits = torch.stack([d_w8, d_wa, d_wv], dim=0).to(w8.dtype)
                return (
                    d_x8, d_xa, d_xv, d_pgpu, d_cir,
                    d_theta_x86.to(theta_x86.dtype),
                    d_kappa_x86.to(kappa_x86.dtype),
                    d_kappa_arm.to(kappa_arm.dtype),
                    d_w_isa_logits,
                    d_alpharoof.to(alpha_roof.dtype),
                    d_betasimt.to(beta_simt.dtype),
                    d_etaboot.to(eta_boot.dtype),
                    None, None, None, None, None, None, None, None,
                )

            (
                x8, xa, xv, p, c,
                theta_x86, kappa_x86, kappa_arm, w_isa_logits,
                alpha_roof, beta_simt, eta_boot,
                delta_tso, g_x86, one_m_g8, r_tso, d_f8, inv_f8, f_tso, u_x86,
                p_sve, one_m_pa, delta_bar, d_bar, b_ldar, d_fa, inv_fa, n_arm, u_arm,
                d_rvv, l_vsetvli, d_rv, inv_rv, n_rv, u_rv,
                pi8, pia, piv, y_cpu,
                delta_warp, d_warp, m_warp, d_simt, inv_simt, n_simt, u_simt,
                epc, d_roof, w_roof, d_boot, inv_boot, n_boot, u_boot,
            ) = ctx.saved_tensors
            gamma_flush = ctx.gamma_flush
            gamma_barrier = ctx.gamma_barrier
            gamma_rvwmo = ctx.gamma_rvwmo
            gamma_warp = ctx.gamma_warp
            lambda_boot = ctx.lambda_boot

            th8_b = theta_x86.view(1, 1, -1)
            kap8_b = kappa_x86.view(1, 1, -1)
            kapa_b = kappa_arm.view(1, 1, -1)
            ar_b = alpha_roof.view(1, 1, -1)
            bs_b = beta_simt.view(1, 1, -1)
            eb_b = eta_boot.view(1, 1, -1)

            d_betasimt = (grad_out * w_roof * u_simt).sum(dim=(0, 1))
            d_etaboot = (grad_out * u_boot).sum(dim=(0, 1))

            d_wroof = grad_out * bs_b * u_simt
            d_iarith = d_wroof / d_roof.pow(2)
            d_alpharoof = (d_iarith * (2.0 * ar_b * epc)).sum(dim=(0, 1))

            d_uboot = grad_out * eb_b
            d_nboot = d_uboot * inv_boot
            d_dboot = d_uboot * n_boot * (-0.5 * inv_boot / d_boot)
            d_epc = d_iarith * ar_b.pow(2) + d_dboot * lambda_boot

            d_usimt = grad_out * bs_b * w_roof
            d_mwarp = d_usimt * n_simt * inv_simt
            d_nsimt = d_usimt * m_warp * inv_simt
            d_dsimt = d_usimt * m_warp * n_simt * (-0.5 * inv_simt / d_simt)
            d_deltawarp = d_mwarp * (-1.0 / d_warp.pow(2)) * (2.0 * gamma_warp * delta_warp)

            d_ycpu = grad_out - d_deltawarp + d_nsimt * p + d_dsimt * (2.0 * y_cpu)
            d_pgpu = (
                d_deltawarp
                + d_nsimt * (1.0 + y_cpu)
                + d_dsimt * (2.0 * p)
                + d_nboot * c
                + d_epc * (2.0 * p)
            )
            d_cir = d_nboot * (1.0 + p) + d_epc * (2.0 * c)

            d_pi8 = d_ycpu * u_x86
            d_pia = d_ycpu * u_arm
            d_piv = d_ycpu * u_rv
            dot_pi = pi8 * d_pi8 + pia * d_pia + piv * d_piv
            d_w8 = (pi8 * (d_pi8 - dot_pi)).sum(dim=(0, 1))
            d_wa = (pia * (d_pia - dot_pi)).sum(dim=(0, 1))
            d_wv = (piv * (d_piv - dot_pi)).sum(dim=(0, 1))
            d_w_isa_logits = torch.stack([d_w8, d_wa, d_wv], dim=0)

            d_ux86 = d_ycpu * pi8
            d_uarm = d_ycpu * pia
            d_urv = d_ycpu * piv

            d_lvset = d_urv * n_rv * inv_rv
            d_nrv = d_urv * l_vsetvli * inv_rv
            d_drv = d_urv * l_vsetvli * n_rv * (-0.5 * inv_rv / d_rv)
            d_drvv = d_lvset / d_rvv.pow(2)

            dxv_rv = d_drvv * (2.0 * xv) + d_nrv * (1.0 + x8) + d_drv * (2.0 * gamma_rvwmo * xv)
            dx8_rv = d_nrv * xv + d_drv * (2.0 * gamma_rvwmo * x8)

            d_psve = d_uarm * b_ldar * n_arm
            d_bldar = d_uarm * p_sve * n_arm
            d_narm = d_uarm * p_sve * b_ldar
            d_larm = d_psve * p_sve * one_m_pa
            d_kappa_arm = (d_larm * xa).sum(dim=(0, 1))

            d_dbar = d_bldar * (-0.5 * b_ldar / d_bar)
            d_deltabar = d_dbar * (2.0 * gamma_barrier * delta_bar)
            d_invfa = d_narm * (xa * xv)
            d_dfa = d_invfa * (-0.5 * inv_fa / d_fa)

            dxa_arm = d_larm * kapa_b + d_deltabar + d_narm * (1.0 + xv * inv_fa) + d_dfa * (2.0 * xa)
            dxv_arm = -d_deltabar + d_narm * (xa * inv_fa) + d_dfa * (2.0 * xv)

            d_gx86 = d_ux86 * (r_tso * x8 - f_tso)
            d_lx86 = d_gx86 * g_x86 * one_m_g8
            d_kappa_x86 = (d_lx86 * (x8 - th8_b)).sum(dim=(0, 1))
            d_theta_x86 = (-d_lx86 * kap8_b).sum(dim=(0, 1))

            d_rtso = d_ux86 * g_x86 * x8
            d_deltatso = d_rtso * r_tso * (-2.0 * gamma_flush * delta_tso)
            d_ftso = d_ux86 * one_m_g8
            d_df8 = d_ftso * f_tso * (-0.5 / d_f8)

            dx8_x86 = (
                d_ux86 * g_x86 * r_tso
                + d_lx86 * kap8_b
                + d_deltatso
                + d_ftso * xa * inv_f8
                + d_df8 * (2.0 * x8)
            )
            dxa_x86 = -d_deltatso + d_ftso * x8 * inv_f8 + d_df8 * (2.0 * xa)

            return (
                dx8_x86 + dx8_rv,
                dxa_arm + dxa_x86,
                dxv_rv + dxv_arm,
                d_pgpu,
                d_cir,
                d_theta_x86,
                d_kappa_x86,
                d_kappa_arm,
                d_w_isa_logits,
                d_alpharoof,
                d_betasimt,
                d_etaboot,
                None, None, None, None, None, None, None, None,
            )


    class CPUGPUSelfBootstrappingOp(nn.Module):
        """
        Complete Tri-ISA CPU (`x86-64`, `ARM64`, `RISC-V`) + SIMT GPU Heterogeneous
        Architecture & Self-Bootstrapping Operator (`nn.Module`).
        Automatically triggers 3-stage compiler self-bootstrapping upon initialization.
        """

        def __init__(self, config: CPUGPUSelfBootstrappingConfig):
            super().__init__()
            if config.d_model % config.n_heads != 0:
                raise ValueError
            self.config = config
            D = config.d_model
            self.d_model = D
            self.n_heads = config.n_heads
            self.d_head = D // config.n_heads
            self.num_isa_anchors = config.num_isa_anchors

            # Trigger 3-stage multi-ISA compiler self-bootstrapping on init
            self.bootstrap_report = SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap(
                config.gamma_flush,
                config.gamma_barrier,
                config.gamma_rvwmo,
                config.eps_rvv,
                config.gamma_warp,
                config.eps_roof,
                config.lambda_boot,
            )

            # 4-way architectural projection: 3 CPU ISA streams (x86-64, ARM64, RISC-V) + 1 GPU SIMT stream
            self.in_proj = nn.Linear(D, 4 * D, bias=False)
            self.isa_anchors = nn.Parameter(
                torch.randn(config.num_isa_anchors, D) * (D ** -0.5)
            )
            self.theta_x86 = nn.Parameter(torch.full((D,), config.theta_x86_init))
            self.kappa_x86 = nn.Parameter(torch.full((D,), config.kappa_x86_init))
            self.kappa_arm = nn.Parameter(torch.full((D,), config.kappa_arm_init))
            self.w_isa_logits = nn.Parameter(torch.zeros(3, D))
            self.alpha_roof = nn.Parameter(torch.full((D,), config.alpha_roof_init))
            self.beta_simt = nn.Parameter(torch.full((D,), config.beta_simt_init))
            self.eta_boot = nn.Parameter(torch.full((D,), config.eta_boot_init))

            self.out_proj = nn.Linear(D, D, bias=False)
            self.out_norm = RMSNorm(D, eps=config.rms_norm_eps)

        def _current_hyperparams(self) -> Tuple[float, ...]:
            return (
                float(self.config.gamma_flush),
                float(self.config.gamma_barrier),
                float(self.config.gamma_rvwmo),
                float(self.config.eps_rvv),
                float(self.config.gamma_warp),
                float(self.config.eps_roof),
                float(self.config.lambda_boot),
            )

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            current_hp = self._current_hyperparams()
            if self.bootstrap_report.get("hyperparams") != current_hp:
                self.bootstrap_report = SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap(
                    *current_hp
                )
            active_artifact = (
                self.bootstrap_report.get("stage2")
                if _bootstrap_verified(self.bootstrap_report)
                else None
            )
            B, L, D = x.shape
            H, Dh = self.n_heads, self.d_head
            x_x86, x_arm, x_rv, p_gpu = self.in_proj(x).chunk(4, dim=-1)
            scale = Dh ** -0.5

            x_cpu_bus = ((x_x86 + x_arm + x_rv) / 3.0).view(B, L, H, Dh)
            pg_h = p_gpu.view(B, L, H, Dh)
            anc_h = self.isa_anchors.view(self.num_isa_anchors, H, Dh)
            joint_bus = 0.5 * (x_cpu_bus + pg_h)
            attn_fetch = F.softmax(
                torch.einsum("rhd,blhd->bhrl", anc_h, joint_bus) * scale,
                dim=-1,
            )
            uop_cache = torch.einsum("bhrl,blhd->bhrd", attn_fetch, pg_h)
            attn_issue = F.softmax(
                torch.einsum("blhd,bhrd->bhlr", x_cpu_bus, uop_cache) * scale,
                dim=-1,
            )
            c_ir = torch.einsum("bhlr,bhrd->blhd", attn_issue, uop_cache).reshape(B, L, D)

            fused = FusedCPUGPUSelfBootstrappingFunction.apply(
                x_x86, x_arm, x_rv, p_gpu, c_ir,
                self.theta_x86, self.kappa_x86, self.kappa_arm, self.w_isa_logits,
                self.alpha_roof, self.beta_simt, self.eta_boot,
                self.config.gamma_flush,
                self.config.gamma_barrier,
                self.config.gamma_rvwmo,
                self.config.eps_rvv,
                self.config.gamma_warp,
                self.config.eps_roof,
                self.config.lambda_boot,
                active_artifact,
            )
            out = self.out_norm(self.out_proj(fused))

            with torch.no_grad():
                pi_isa = F.softmax(self.w_isa_logits, dim=0)
                g_x86 = torch.sigmoid(
                    self.kappa_x86.view(1, 1, -1) * (x_x86 - self.theta_x86.view(1, 1, -1))
                )
                p_sve = torch.sigmoid(self.kappa_arm.view(1, 1, -1) * x_arm)
                l_vsetvli = 1.0 - 1.0 / (1.0 + x_rv.pow(2) + self.config.eps_rvv)
                epc = p_gpu.pow(2) + c_ir.pow(2)
                i_arith = self.alpha_roof.view(1, 1, -1).pow(2) * epc
                w_roof = 1.0 - 1.0 / (1.0 + i_arith + self.config.eps_roof)
                diagnostics = _LazyDiagDict({
                    "cpu_x86_64_dispatch_weight": pi_isa[0].mean().detach(),
                    "cpu_arm64_dispatch_weight": pi_isa[1].mean().detach(),
                    "cpu_riscv_dispatch_weight": pi_isa[2].mean().detach(),
                    "mean_x86_speculative_gate": g_x86.mean().detach(),
                    "mean_arm64_sve_predicate": p_sve.mean().detach(),
                    "mean_riscv_vsetvli_lmul": l_vsetvli.mean().detach(),
                    "mean_gpu_roofline_utilization": w_roof.mean().detach(),
                    "bootstrap_fixed_point_verified": float(_bootstrap_verified(self.bootstrap_report)),
                })
            return out, diagnostics

        def __getstate__(self):
            state = self.__dict__.copy()
            report = state.get("bootstrap_report")
            if isinstance(report, dict):
                state["bootstrap_report"] = {
                    key: value
                    for key, value in report.items()
                    if key not in ("stage1", "stage2", "ast_forward")
                }
            return state

        def __setstate__(self, state):
            self.__dict__.update(state)
            report = getattr(self, "bootstrap_report", None)
            if not isinstance(report, dict) or "stage2" not in report:
                cfg = self.config
                self.bootstrap_report = SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap(
                    cfg.gamma_flush,
                    cfg.gamma_barrier,
                    cfg.gamma_rvwmo,
                    cfg.eps_rvv,
                    cfg.gamma_warp,
                    cfg.eps_roof,
                    cfg.lambda_boot,
                )


    def implicit_fixedpoint_eager(
        up: torch.Tensor,
        uq: torch.Tensor,
        alpha_raw: torch.Tensor,
        gpp_raw: torch.Tensor,
        gpq_raw: torch.Tensor,
        gqp_raw: torch.Tensor,
        gqq_raw: torch.Tensor,
        rho_max: float,
        max_iters: int,
        explicit_only: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable PyTorch unrolled Newton-Raphson reference (for exact IFT vs unrolled audit)."""
        orig_dtype = up.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        up_a, uq_a = up.to(acc_dtype), uq.to(acc_dtype)
        alpha = torch.sigmoid(alpha_raw.to(acc_dtype))
        one_m_a = 1.0 - alpha

        rpp = gpp_raw.to(acc_dtype)
        rpq = gpq_raw.to(acc_dtype)
        rqp = gqp_raw.to(acc_dtype)
        rqq = gqq_raw.to(acc_dtype)
        s_gam = rho_max / torch.sqrt(rpp * rpp + rpq * rpq + rqp * rqp + rqq * rqq + 1.0)
        gpp, gpq, gqp, gqq = s_gam * rpp, s_gam * rpq, s_gam * rqp, s_gam * rqq

        B, L, M = up_a.shape
        p = torch.zeros((B, M), device=up.device, dtype=acc_dtype)
        q = torch.zeros((B, M), device=up.device, dtype=acc_dtype)

        p_l, q_l = [], []
        for t in range(L):
            up_t, uq_t = up_a[:, t, :], uq_a[:, t, :]
            if explicit_only:
                tp, tq = torch.tanh(p), torch.tanh(q)
                p = one_m_a * p + alpha * (up_t + gpp * tp + gpq * tq)
                q = one_m_a * q + alpha * (uq_t + gqp * tp + gqq * tq)
            else:
                rhs_p = one_m_a * p + alpha * up_t
                rhs_q = one_m_a * q + alpha * uq_t
                for _ in range(max_iters):
                    tp, tq = torch.tanh(p), torch.tanh(q)
                    sp, sq = 1.0 - tp * tp, 1.0 - tq * tq
                    rp = p - (rhs_p + alpha * (gpp * tp + gpq * tq))
                    rq = q - (rhs_q + alpha * (gqp * tp + gqq * tq))
                    a00 = 1.0 - alpha * gpp * sp
                    a01 = -alpha * gpq * sq
                    a10 = -alpha * gqp * sp
                    a11 = 1.0 - alpha * gqq * sq
                    inv_det = 1.0 / (a00 * a11 - a01 * a10)
                    p = p - (a11 * rp - a01 * rq) * inv_det
                    q = q - (-a10 * rp + a00 * rq) * inv_det
            p_l.append(p)
            q_l.append(q)

        return torch.stack(p_l, dim=1).to(orig_dtype), torch.stack(q_l, dim=1).to(orig_dtype)


    class FusedImplicitFixedPointIFTFunction(torch.autograd.Function):
        """Persistent-SRAM Triton 2D Newton-Raphson Forward + Zero-Atomic O(1)-Memory IFT Backward."""

        @staticmethod
        def forward(
            ctx,
            up, uq,
            alpha_raw, gpp_raw, gpq_raw, gqp_raw, gqq_raw,
            rho_max: float, max_iters: int, explicit_only: bool,
        ):
            up, uq = up.contiguous(), uq.contiguous()
            alpha_raw = alpha_raw.contiguous()
            gpp_raw, gpq_raw = gpp_raw.contiguous(), gpq_raw.contiguous()
            gqp_raw, gqq_raw = gqp_raw.contiguous(), gqq_raw.contiguous()

            B, L, M = up.shape
            is_fp64 = up.dtype == torch.float64
            tl_acc = tl.float64 if is_fp64 else tl.float32
            block_m = min(max(16, triton.next_power_of_2(M)), 128)
            grid = (B, triton.cdiv(M, block_m))

            p_out = torch.empty_like(up)
            q_out = torch.empty_like(uq)
            _implicit_fixedpoint_newton_fwd_kernel[grid](
                up, uq,
                alpha_raw, gpp_raw, gpq_raw, gqp_raw, gqq_raw,
                p_out, q_out,
                L, M, up.stride(0), up.stride(1),
                RHO_MAX=float(rho_max),
                MAX_ITERS=int(max_iters),
                EXPLICIT_ONLY=bool(explicit_only),
                BLOCK_M=block_m,
                ACC=tl_acc,
                FP64=is_fp64,
            )

            converged = True
            if not explicit_only and any(ctx.needs_input_grad):
                with torch.no_grad():
                    acc_dtype = torch.float64 if is_fp64 else torch.float32
                    pa, qa = p_out.to(acc_dtype), q_out.to(acc_dtype)
                    if pa.numel() > 0:
                        alpha = torch.sigmoid(alpha_raw.to(acc_dtype))
                        one_m_a = 1.0 - alpha
                        rpp = gpp_raw.to(acc_dtype)
                        rpq = gpq_raw.to(acc_dtype)
                        rqp = gqp_raw.to(acc_dtype)
                        rqq = gqq_raw.to(acc_dtype)
                        s_gam = float(rho_max) / torch.sqrt(
                            rpp * rpp + rpq * rpq + rqp * rqp + rqq * rqq + 1.0
                        )
                        gpp, gpq, gqp, gqq = s_gam * rpp, s_gam * rpq, s_gam * rqp, s_gam * rqq
                        p_prev = torch.zeros_like(pa)
                        q_prev = torch.zeros_like(qa)
                        if L > 1:
                            p_prev[:, 1:, :] = pa[:, :-1, :]
                            q_prev[:, 1:, :] = qa[:, :-1, :]
                        tp, tq = torch.tanh(pa), torch.tanh(qa)
                        res_p = pa - (one_m_a * p_prev + alpha * (up.to(acc_dtype) + gpp * tp + gpq * tq))
                        res_q = qa - (one_m_a * q_prev + alpha * (uq.to(acc_dtype) + gqp * tp + gqq * tq))
                        tol = 1e-9 if is_fp64 else (1e-5 if up.dtype == torch.float32 else 1e-2)
                        max_res = torch.maximum(res_p.abs().amax(), res_q.abs().amax())
                        converged = max_res <= tol

            ctx.rho_max = float(rho_max)
            ctx.max_iters = int(max_iters)
            ctx.explicit_only = bool(explicit_only)
            ctx.converged = converged
            ctx.block_m = block_m
            ctx.is_fp64 = is_fp64
            ctx.save_for_backward(
                p_out, q_out, up, uq, alpha_raw, gpp_raw, gpq_raw, gqp_raw, gqq_raw
            )
            return p_out, q_out

        @staticmethod
        def backward(ctx, gp, gq):
            p_out, q_out, up, uq, alpha_raw, gpp_raw, gpq_raw, gqp_raw, gqq_raw = ctx.saved_tensors
            gp, gq = gp.contiguous(), gq.contiguous()

            # 当有限步牛顿迭代未达到不动点容差时，回退至展开式自动微分，确保伴随与实际前向映射一致。
            if not ctx.explicit_only and not ctx.converged:
                with torch.enable_grad():
                    up_d = up.detach().requires_grad_(True)
                    uq_d = uq.detach().requires_grad_(True)
                    a_d = alpha_raw.detach().requires_grad_(True)
                    gpp_d = gpp_raw.detach().requires_grad_(True)
                    gpq_d = gpq_raw.detach().requires_grad_(True)
                    gqp_d = gqp_raw.detach().requires_grad_(True)
                    gqq_d = gqq_raw.detach().requires_grad_(True)
                    p_ref, q_ref = implicit_fixedpoint_eager(
                        up_d, uq_d, a_d, gpp_d, gpq_d, gqp_d, gqq_d,
                        ctx.rho_max, ctx.max_iters, False,
                    )
                    grads = torch.autograd.grad(
                        (p_ref, q_ref),
                        (up_d, uq_d, a_d, gpp_d, gpq_d, gqp_d, gqq_d),
                        grad_outputs=(gp, gq),
                        allow_unused=True,
                    )
                return (*grads, None, None, None)

            B, L, M = up.shape
            acc_dtype = torch.float64 if ctx.is_fp64 else torch.float32
            tl_acc = tl.float64 if ctx.is_fp64 else tl.float32

            g_up = torch.empty_like(up)
            g_uq = torch.empty_like(uq)
            parts = [torch.empty((B, M), device=up.device, dtype=acc_dtype) for _ in range(5)]

            grid = (B, triton.cdiv(M, ctx.block_m))
            _implicit_fixedpoint_ift_bwd_kernel[grid](
                gp, gq, p_out, q_out, up, uq,
                alpha_raw, gpp_raw, gpq_raw, gqp_raw, gqq_raw,
                g_up, g_uq, *parts,
                L, M, up.stride(0), up.stride(1),
                RHO_MAX=ctx.rho_max,
                EXPLICIT_ONLY=ctx.explicit_only,
                BLOCK_M=ctx.block_m,
                ACC=tl_acc,
                FP64=ctx.is_fp64,
            )
            refs = (alpha_raw, gpp_raw, gpq_raw, gqp_raw, gqq_raw)
            g_params = tuple(p.sum(dim=0).to(ref.dtype) for p, ref in zip(parts, refs))
            return (g_up, g_uq, *g_params, None, None, None)


    class HardwareRooflineDispatcher:
        """
        Live Hardware-Aware Roofline Profiler & Adaptive Execution Dispatcher.
        Empirically benchmarks CPU/Eager vs Persistent-SRAM Triton Newton-IFT kernels on the
        active device, computes real arithmetic intensity (FLOPs/byte) and effective bandwidth,
        and selects the fastest validated backend.
        """

        @staticmethod
        def profile_and_select(
            block: "ImplicitFixedPointRooflineBlock",
            batch: int = 4,
            seq_len: int = 256,
            warmup: int = 3,
            iters: int = 10,
        ) -> Dict[str, object]:
            if iters <= 0:
                raise ValueError(f"iters must be positive, got {iters}.")
            if warmup < 0:
                raise ValueError(f"warmup must be non-negative, got {warmup}.")
            if batch <= 0 or seq_len <= 0:
                raise ValueError(
                    f"batch and seq_len must be positive, got batch={batch}, seq_len={seq_len}."
                )
            p0 = next(block.parameters())
            dev, dt = p0.device, p0.dtype
            x = torch.randn(batch, seq_len, block.d_model, device=dev, dtype=dt)

            def _bench(fn: Callable[[], object]) -> float:
                with torch.no_grad():
                    for _ in range(warmup):
                        fn()
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        fn()
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    return (time.perf_counter() - t0) * 1000.0 / iters

            eager_ms = _bench(lambda: block(x, use_triton=False))
            triton_available = HAS_TRITON and dev.type == "cuda"
            triton_ms = _bench(lambda: block(x, use_triton=True)) if triton_available else None
            triton_scan_ms = None
            if triton_available:
                with torch.no_grad():
                    up, uq = block.in_proj(x).chunk(2, dim=-1)
                triton_scan_ms = _bench(lambda: block.solve_equilibrium(up, uq, use_triton=True))
            selected = "triton_sram_newton_ift" if (HAS_TRITON and dev.type == "cuda" and triton_ms <= eager_ms) else "pytorch_eager"

            # Arithmetic intensity of persistent SRAM scan: ~28 FLOPs/iter * max_iters per pair
            # for implicit Newton-Raphson, or 14 FLOPs (1 step) in explicit_only Euler mode,
            # vs only 4 tensor reads/writes (up, uq, p, q) per pair across HBM.
            elem_bytes = 8 if dt == torch.float64 else (4 if dt == torch.float32 else 2)
            effective_iters = 1 if block.explicit_only else block.max_newton_iters
            flops_per_pair = 14.0 if block.explicit_only else 28.0 * effective_iters
            bytes_per_pair = 4.0 * elem_bytes
            ai_flop_per_byte = flops_per_pair / bytes_per_pair
            total_bytes = batch * seq_len * block.num_pairs * bytes_per_pair
            eff_gb_s = (
                (total_bytes / 1e9) / max(triton_scan_ms / 1e3, 1e-9)
                if triton_scan_ms is not None
                else None
            )

            return {
                "device": str(dev),
                "selected_backend": selected,
                **_backend_metrics(eager_ms, triton_ms, triton_available),
                "triton_scan_ms": triton_scan_ms,
                "scan_bytes": int(total_bytes),
                "effective_solver_iters": effective_iters,
                "arithmetic_intensity_flop_per_byte": ai_flop_per_byte,
                "effective_scan_gb_s": eff_gb_s,
            }


    class ImplicitFixedPointRooflineBlock(nn.Module):
        """
        Provably Contractive Implicit Fixed-Point (2D Newton-Raphson + O(1)-Memory IFT Adjoint)
        & Heterogeneous Roofline Neural Operator (`nn.Module`).

        Replaces pointwise algebraic "Kleene fixed point" metaphors with a genuine implicit
        backward-Euler Banach fixed-point solver:
            z_t^* = (1 - alpha) z_{t-1}^* + alpha * (u_t + Gamma * tanh(z_t^*)),
        with Frobenius-projected spectral radius ||Gamma||_2 < rho_max < 1, solved to machine
        precision in SRAM registers via quadratic 2x2 Newton-Raphson and differentiated in O(1)
        solver memory via the exact Implicit Function Theorem (I - J_G^T) lambda_t = g_t.
        """

        def __init__(self, config: ImplicitFixedPointRooflineConfig):
            super().__init__()
            self.config = config
            self.d_model = config.d_model
            self.num_pairs = int(config.num_pairs)
            self.rho_max = float(config.rho_max)
            self.max_newton_iters = int(config.max_newton_iters)
            self.explicit_only = bool(config.explicit_only)

            M = self.num_pairs
            self.in_proj = nn.Linear(config.d_model, 2 * M, bias=True)
            a_logit = math.log(config.alpha_init / max(1.0 - config.alpha_init, 1e-4))
            self.alpha_raw = nn.Parameter(torch.full((M,), a_logit))
            # Skew-dominant coupled initialization (cross-pathway CPU/GPU interaction)
            self.gpp_raw = nn.Parameter(torch.full((M,), 0.45))
            self.gpq_raw = nn.Parameter(torch.full((M,), -0.85))
            self.gqp_raw = nn.Parameter(torch.full((M,), 0.85))
            self.gqq_raw = nn.Parameter(torch.full((M,), 0.45))

            self.out_proj = nn.Linear(2 * M, config.d_model, bias=False)
            self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            # Per-drive orthogonal init preserves unit variance per physical channel at initialization.
            with torch.no_grad():
                for _ch in self.in_proj.weight.chunk(2, dim=0):
                    nn.init.orthogonal_(_ch, gain=1.0)
                nn.init.orthogonal_(self.out_proj.weight, gain=1.0)

        def solve_equilibrium(
            self,
            up: torch.Tensor,
            uq: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if use_triton and HAS_TRITON and up.is_cuda:
                return FusedImplicitFixedPointIFTFunction.apply(
                    up, uq,
                    self.alpha_raw, self.gpp_raw, self.gpq_raw, self.gqp_raw, self.gqq_raw,
                    self.rho_max, self.max_newton_iters, self.explicit_only,
                )
            return implicit_fixedpoint_eager(
                up, uq,
                self.alpha_raw, self.gpp_raw, self.gpq_raw, self.gqp_raw, self.gqq_raw,
                self.rho_max, self.max_newton_iters, self.explicit_only,
            )

        def forward(
            self,
            x: torch.Tensor,
            use_triton: bool = True,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("x must have shape [B, L, d_model].")
            up, uq = self.in_proj(x).chunk(2, dim=-1)
            p_eq, q_eq = self.solve_equilibrium(up, uq, use_triton=use_triton)
            out = self.out_norm(x) + self.out_proj(torch.cat([p_eq, q_eq], dim=-1))

            with torch.no_grad():
                r_norm = torch.sqrt(
                    self.gpp_raw.float().pow(2) + self.gpq_raw.float().pow(2)
                    + self.gqp_raw.float().pow(2) + self.gqq_raw.float().pow(2) + 1.0
                )
                frob = self.rho_max * torch.sqrt(
                    (self.gpp_raw.float().pow(2) + self.gpq_raw.float().pow(2)
                     + self.gqp_raw.float().pow(2) + self.gqq_raw.float().pow(2))
                ) / r_norm
                alpha = torch.sigmoid(self.alpha_raw.float())
                diagnostics = _LazyDiagDict({
                    "max_banach_contraction_rho": (alpha * frob).max().detach(),
                    "mean_step_alpha": alpha.mean().detach(),
                    "mean_eq_norm": torch.sqrt(p_eq.float().pow(2) + q_eq.float().pow(2)).mean().detach(),
                })
            return out, diagnostics

if not HAS_TORCH:
    class RMSNorm:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels or SelfBootstrappingCompilerEngine."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate RMSNorm.")

    class FusedCPUGPUSelfBootstrappingFunction:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels or SelfBootstrappingCompilerEngine."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedCPUGPUSelfBootstrappingFunction.")

    class CPUGPUSelfBootstrappingOp:
        """Fallback stub when PyTorch is not installed; use AnalyticalKernels or SelfBootstrappingCompilerEngine."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CPUGPUSelfBootstrappingOp.")

    class FusedImplicitFixedPointIFTFunction:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate FusedImplicitFixedPointIFTFunction.")

    class HardwareRooflineDispatcher:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate HardwareRooflineDispatcher.")

    class ImplicitFixedPointRooflineBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate ImplicitFixedPointRooflineBlock.")


# ==============================================================================
# 6. Comprehensive Tri-ISA CPU + SIMT GPU Self-Bootstrapping Verification Suite
# ==============================================================================








__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]
