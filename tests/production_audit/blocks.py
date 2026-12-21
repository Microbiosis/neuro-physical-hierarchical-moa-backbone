"""交叉核对 12 个领域块及 5 个基础设施模块，保留每个出口及梯度的误差。"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
from pathlib import Path
import sys
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hybrid_moa_vl_operator_suite as pkg

D = 32
SPECS = [
    ("DelayedCorticospinalODEConfig", "DelayedCorticospinalChaoticODEBlock"),
    ("ChiralBoltzmannConfig", "ChiralBoltzmannBaryogenesisBlock"),
    ("SplitStepSchrodingerConfig", "SplitStepSchrodingerTidalBlock"),
    ("SymplecticRelativisticBraneConfig", "SymplecticRelativisticBraneBlock"),
    ("GaussianQuantumOpticsConfig", "GaussianQuantumOpticsZPEBlock"),
    ("LindbladBlochResourceConfig", "LindbladBlochResourceBlock"),
    ("SpinalCPGReflexODEConfig", "SpinalCPGReflexODEBlock"),
    ("CorticolimbicBistableMemoryConfig", "CorticolimbicBistableMemoryBlock"),
    ("ImplicitFixedPointRooflineConfig", "ImplicitFixedPointRooflineBlock"),
    ("TwoCompartmentDendriticFHNConfig", "TwoCompartmentDendriticFHNBlock"),
    ("ActiveInferenceMultiAgentConfig", "ActiveInferenceMultiAgentBlock"),
    ("WakeSleepCLSConfig", "WakeSleepConsolidationOp"),
    ("PhysicalWaveDynamicsConfig", "UnifiedPhysicalWaveDynamicsModule"),
    (None, "UnifiedHighOrderPhysicsMegakernelModule"),
    (None, "CheckpointedAdaptiveStormerVerletModule"),
    (None, "DistributedSequenceParallelModule"),
    (None, "HybridPhysicalMoABlock"),
]


def build(config, block):
    impl = getattr(pkg, block)
    if config == "WakeSleepCLSConfig":
        return impl(pkg.WakeSleepCLSConfig(d_in=D, d_out=D, d_neo=64, d_dg=64,
                                            n_dream_anchors=8, n_ca3_slots=8))
    if block == "DistributedSequenceParallelModule":
        return impl(d_model=D, num_ranks=2, num_groups=2)
    if config is None:
        return impl(d_model=D)
    return impl(getattr(pkg, config)(d_model=D))


def output(module, x):
    y = module(x)
    return y[0] if isinstance(y, tuple) else y


def vjp(module, x, dy):
    x = x.detach().requires_grad_()
    y = output(module, x)
    if x.shape != y.shape:
        raise ValueError(f"输入 {x.shape} 与输出 {y.shape} 不同")
    y.backward(dy)
    tensors = {"y": y.detach().cpu(), "dx": x.grad.detach().cpu()}
    missing = []
    for name, param in module.named_parameters():
        if param.requires_grad and param.grad is None:
            missing.append(name)
        elif param.grad is not None:
            tensors[name] = param.grad.detach().cpu()
    if not all(bool(torch.isfinite(v).all()) for v in tensors.values()):
        raise ArithmeticError("输出、输入梯度或参数梯度存在非有限值")
    return tensors, missing


def scaled_error(x, y):
    scale = max(1., float(x.abs().max()), float(y.abs().max()))
    return float((x - y).abs().max()) / scale


def norm_control(module, x, dy, direction):
    """只替换对照副本的归一化，保持权重、投影、求解器与差分方向一致。"""
    def high_precision(layer, inputs, original):
        z = inputs[0]
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + layer.eps) * layer.weight

    result = {}
    modes = ("original", "double_out", "double_norm") if hasattr(module, "in_norm") else ("original", "double_norm")
    for mode in modes:
        candidate = copy.deepcopy(module)
        if mode != "original":
            candidate.out_norm.register_forward_hook(high_precision)
        if mode == "double_norm" and hasattr(candidate, "in_norm"):
            candidate.in_norm.register_forward_hook(high_precision)
        values, _ = vjp(copy.deepcopy(candidate), x, dy)
        ad = float((direction * values["dx"]).sum())
        errors = {}
        with torch.no_grad():
            for step in (1e-2, 1e-3, 1e-4, 1e-5):
                plus = output(copy.deepcopy(candidate), x + step * direction)
                minus = output(copy.deepcopy(candidate), x - step * direction)
                fd = float(((plus - minus) * dy).sum()) / (2 * step)
                errors[str(step)] = abs(fd - ad) / max(1., abs(ad), abs(fd))
        result[mode] = errors
    return result


def test(config, block, length, cuda, counter):
    torch.manual_seed(20261220)
    module = build(config, block).double().eval()
    shape = (2, D) if block == "WakeSleepConsolidationOp" else (2, D, length)
    # 保留转置步长，覆盖装载器给出的非连续序列和上游梯度。
    x, dy, direction = [torch.randn(shape, dtype=torch.double).transpose(-1, -2)
                        if len(shape) == 3 else torch.randn(shape, dtype=torch.double)
                        for _ in range(3)]
    direction /= direction.norm()
    a, absent = vjp(copy.deepcopy(module), x, dy)
    reverse = float((direction * a["dx"]).sum())
    with torch.no_grad():
        def score(v):
            return float((output(copy.deepcopy(module), v) * dy).sum())
        eps = 1e-5
        finite_diff = (score(x + eps * direction) - score(x - eps * direction)) / (2 * eps)
        single = output(copy.deepcopy(module), x[:1])
    err = abs(reverse - finite_diff) / max(1., abs(finite_diff), abs(reverse))
    row = {"name": block, "module": type(module).__module__.split(".")[-1],
           "shape": list(x.shape), "fd": finite_diff, "vjp": reverse,
           "fd_error": err, "alone_error": scaled_error(single, a["y"][:1]),
           "unused": absent, "parameter_grads": len(a) - 2}
    ok = math.isfinite(err) and err < 1e-5 and row["alone_error"] < 1e-8
    if block in {name for _, name in SPECS[:5]}:
        row["control"] = norm_control(module, x, dy, direction)
    if cuda:
        for dtype in (torch.float64, torch.float32):
            cpu = copy.deepcopy(module).to(dtype=dtype)
            gpu = copy.deepcopy(cpu).cuda()
            ref, absent_cpu = vjp(cpu, x.to(dtype), dy.to(dtype))
            counter.clear()
            other, absent_gpu = vjp(gpu, x.to("cuda", dtype), dy.to("cuda", dtype))
            torch.cuda.synchronize()
            errmap = {k: scaled_error(ref[k], other[k]) for k in sorted(ref.keys() & other.keys())}
            worst = max(errmap, key=errmap.get)
            mismatch = sorted(set(absent_cpu) ^ set(absent_gpu))
            row[str(dtype).split(".")[-1]] = {
                "max": errmap[worst], "key": worst, "y": errmap["y"], "dx": errmap["dx"],
                "mismatch": mismatch, "kernels": dict(sorted(counter.items())),
            }
            ok &= not mismatch and errmap[worst] < (1e-8 if dtype == torch.float64 else 1e-4)
    row["pass"] = ok
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--length", type=int, default=17)
    parser.add_argument("--only", nargs="+", choices=[n for _, n in SPECS])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    counter = collections.Counter()
    if args.cuda:
        from triton.runtime.jit import JITFunction
        original = JITFunction.run

        def observed(self, *a, **kw):
            result = original(self, *a, **kw)
            if not kw.get("warmup", False):
                counter[self.fn.__name__] += 1
            return result

        JITFunction.run = observed
    rows = []
    try:
        for config, block in SPECS:
            if args.only and block not in args.only:
                continue
            try:
                row = test(config, block, args.length, args.cuda, counter)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                row = {"name": block, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
            print(json.dumps(row, allow_nan=False, ensure_ascii=False), flush=True)
    finally:
        if args.cuda:
            JITFunction.run = original
    if any("error" in r for r in rows):
        return 2
    return int(not rows or not all(r["pass"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
