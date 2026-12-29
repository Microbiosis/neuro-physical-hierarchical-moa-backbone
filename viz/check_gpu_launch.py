#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU launch 回归检查：把 14 个领域算子逐个在 CUDA 上跑前向 + 反向。

存在的理由：v12 的包里有一类「Triton launch 传参与内核签名不一致」的缺陷
（baryogenesis 的 delta_mass_sq、neuro 的 kappa_sq3、quantum_tidal 的 M_HARMONICS、
supermembrane 的 tau_sq/beta_sq）。这类缺陷在 CPU（numpy 路径）上完全测不出来，
必须真跑 CUDA 才能发现。

用法：
    python3 check_gpu_launch.py            # 全 14 个算子 fwd+bwd + 与 numpy 路径对拍
    python3 check_gpu_launch.py --quick    # 只跑 fwd+bwd，不对拍
退出码 0 = 全过。
"""
from __future__ import annotations

import os
import sys
import traceback
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

OPS = [
    ("VacuumZPE", "vacuum_zpe_fluctuation_operators", "VacuumZPEFluctuationConfig",
     "VacuumZPEFluctuationOp"),
    ("ParityBaryogenesis", "baryogenesis_parity_operators", "ParityBaryogenesisConfig",
     "ParityBaryogenesisAsymmetryOp"),
    ("Supermembrane", "supermembrane_spacetime_operators", "SupermembraneSpacetimeConfig",
     "SupermembraneSpacetimeOp"),
    ("QuantumTidal", "quantum_tidal_operators", "QuantumTidalConfig", "QuantumTidalFluctuationOp"),
    ("QuantumResource", "quantum_resource_phasing_operators", "QuantumResourcePhasingConfig",
     "QuantumResourcePhasingOp"),
    ("SpinalCord", "spinal_cord_pathway_operators", "SpinalCordPathwayConfig",
     "SpinalCordPathwayOp"),
    ("CorticospinalChaos", "corticospinal_chaotic_operators", "CorticospinalChaoticConfig",
     "CorticospinalChaoticPathwayOp"),
    ("DissociativeTrauma", "dissociative_trauma_neuro_operators", "DissociativeTraumaConfig",
     "DissociativeTraumaNeuroOp"),
    ("CrossModalVL", "moa_operators", None, "CrossModalVisionLanguageFusionSubOp"),
    ("CorticalDendritic", "neuro_nonlinear_operators", "NeuroNonlinearConfig",
     "NonlinearDendriticNeuroOp"),
    ("SynapticDeltaOja", "local_self_modifying_operators", "LocalSelfModConfig",
     "LocalNonlinearSelfModifyingOp"),
    ("Tulpa", "tulpa_neuro_operators", "TulpaNeuroConfig", "TulpaNeuroCognitiveOp"),
    ("Sleep", "sleep_subconscious_neuro_operators", "SleepSubconsciousConfig",
     "SleepSubconsciousNeuroOp"),
    ("CPUGPU", "cpu_gpu_self_bootstrapping_operators", "CPUGPUSelfBootstrappingConfig",
     "CPUGPUSelfBootstrappingOp"),
]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _finite_output_and_gradients(module, x, out) -> bool:
    import torch

    if not bool(torch.isfinite(out).all()):
        return False
    if x.grad is None or not bool(torch.isfinite(x.grad).all()):
        return False
    return all(
        p.grad is not None and bool(torch.isfinite(p.grad).all())
        for p in module.parameters()
        if p.requires_grad
    )


def _rel_diff(actual, reference) -> tuple[float, float]:
    diff = float((actual - reference).abs().max())
    denom = max(float(reference.abs().max()), 1e-9)
    return diff, diff / denom


def _check_cpu_gpu_parity(
    op_gpu, op_cpu, x_gpu, out_gpu, grad_probe_cpu=None, rel_tol: float = 1e-4
) -> str:
    import torch

    xc = x_gpu.detach().cpu().clone().requires_grad_(True)
    rc = op_cpu(xc)
    outc = rc[0] if isinstance(rc, tuple) else rc
    if grad_probe_cpu is None:
        outc.float().pow(2).mean().backward()
    else:
        (outc.float() * grad_probe_cpu).mean().backward()
    if not _finite_output_and_gradients(op_cpu, xc, outc):
        raise AssertionError("CPU 参考输出或梯度缺失/非有限")

    fwd_diff, fwd_rel = _rel_diff(out_gpu.detach().cpu(), outc.detach())
    _require(math.isfinite(fwd_rel) and fwd_rel < rel_tol, f"CPU/GPU 前向结果不一致 rel={fwd_rel:.2e}")

    in_diff, in_rel = _rel_diff(x_gpu.grad.detach().cpu(), xc.grad.detach())
    _require(math.isfinite(in_rel) and in_rel < rel_tol, f"CPU/GPU 输入梯度不一致 rel={in_rel:.2e}")

    worst_param_name = ""
    worst_param_rel = 0.0
    cpu_params = dict(op_cpu.named_parameters())
    for pname, pg in op_gpu.named_parameters():
        if not pg.requires_grad:
            continue
        pc = cpu_params[pname]
        _require(pg.grad is not None and pc.grad is not None, f"参数 {pname} 梯度缺失")
        _, p_rel = _rel_diff(pg.grad.detach().cpu(), pc.grad.detach())
        if not math.isfinite(p_rel) or p_rel >= rel_tol:
            raise AssertionError(f"CPU/GPU 参数梯度不一致 {pname}: rel={p_rel:.2e}")
        if p_rel >= worst_param_rel:
            worst_param_rel = p_rel
            worst_param_name = pname

    return (
        f" | 与 CPU 对拍 fwd_max={fwd_diff:.2e} (rel {fwd_rel:.1e}), "
        f"dx_rel={in_rel:.1e}, dp_max_rel={worst_param_rel:.1e} ({worst_param_name})"
    )
CFGK = dict(d_model=64, n_heads=4, num_vacuum_modes=16, num_dream_anchors=16,
            num_isa_anchors=16, num_local_groups=4, local_rank=2, num_extra_dims=3,
            num_tulpas=2)


def cfg_kwargs(mod, cfg_name):
    if cfg_name is None:
        return {}
    flds = mod.__dict__[cfg_name].__dataclass_fields__
    kw = {k: v for k, v in CFGK.items() if k in flds}
    return kw


def build(idx, dev):
    import importlib

    _n, mod_name, cfg_name, op_name = OPS[idx]
    mod = importlib.import_module(f"hybrid_moa_vl_operator_suite.{mod_name}.{mod_name}")
    if cfg_name is None:
        op = getattr(mod, op_name)(d_model=CFGK["d_model"], num_anchors=16)
    else:
        op = getattr(mod, op_name)(getattr(mod, cfg_name)(**cfg_kwargs(mod, cfg_name)))
    return op.to(dev) if hasattr(op, "to") else op


def main():
    import torch

    if not torch.cuda.is_available():
        print("需要 CUDA")
        return 2
    dev = "cuda"
    B, L, D = 2, 24, 64
    quick = "--quick" in sys.argv
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    print(f"逐算子 CUDA 前向 + 反向检查（{len(OPS)} 个）")
    ok = 0
    fails = []
    for i, (name, *_r) in enumerate(OPS):
        try:
            op = build(i, dev)
            x = torch.randn(B, L, D, device=dev, requires_grad=True)
            r = op(x)
            out = r[0] if isinstance(r, tuple) else r
            # Non-radial probe avoids RMSNorm(z)^2 == const cancelling gradients to O(eps).
            gen = torch.Generator(device="cpu").manual_seed(1000 + i)
            grad_probe_cpu = torch.randn(out.shape, generator=gen, dtype=torch.float32)
            grad_probe = grad_probe_cpu.to(dev)
            (out.float() * grad_probe).mean().backward()
            if not _finite_output_and_gradients(op, x, out):
                raise AssertionError("输出或梯度缺失/非有限")
            g = float(x.grad.norm().cpu())
            if not math.isfinite(g) or g <= 0.0:
                raise AssertionError("梯度为零或非有限")
            extra = ""
            if not quick:
                # 与 numpy/CPU 路径对拍：同一权重、同一输入（前向 + 输入/参数反向梯度）
                op_cpu = build(i, "cpu")
                op_cpu.load_state_dict({k: v.detach().cpu() for k, v in op.state_dict().items()})
                extra = _check_cpu_gpu_parity(
                    op, op_cpu, x, out, grad_probe_cpu=grad_probe_cpu, rel_tol=1e-4
                )
            ok += 1
            print(f"  PASS  {name:22s} out={tuple(out.shape)} |grad|={g:.4f}{extra}")
        except Exception as exc:  # noqa: BLE001
            fails.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  FAIL  {name:22s} {type(exc).__name__}: {str(exc)[:160]}")
            traceback.print_exc(limit=2)
    print("-" * 70)
    print(f"{ok}/{len(OPS)} 算子 CUDA 前向+反向通过")
    for n, e in fails:
        print(f"  FAILED {n}: {e}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
