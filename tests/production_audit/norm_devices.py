"""以同一组输入检查双精度归一化对跨设备误差的影响。"""
import copy
import json
import sys

import torch

from blocks import D, SPECS, build, scaled_error, vjp


def keep_double(layer, inputs, output):
    x = inputs[0]
    if x.dtype != torch.float64 or layer.weight.dtype != x.dtype:
        raise TypeError("对照需要双精度输入和权重")
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.eps) * layer.weight


def compare(model, x, dy, mode):
    cpu = copy.deepcopy(model)
    if mode != "original":
        cpu.out_norm.register_forward_hook(keep_double)
    if mode == "double_norm" and hasattr(cpu, "in_norm"):
        cpu.in_norm.register_forward_hook(keep_double)
    gpu = copy.deepcopy(cpu).cuda()
    ref, unused_cpu = vjp(cpu, x, dy)
    other, unused_gpu = vjp(gpu, x.cuda(), dy.cuda())
    torch.cuda.synchronize()
    if ref.keys() != other.keys() or set(unused_cpu) != set(unused_gpu):
        raise ValueError("两端参与求导的参数不同")
    errors = {k: scaled_error(v, other[k]) for k, v in ref.items()}
    worst = max(errors, key=errors.get)
    return {"max": errors[worst], "key": worst, "y": errors["y"], "dx": errors["dx"],
            "parameters": len(errors) - 2, "unused": unused_cpu}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("本项需要 CUDA")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    for length in (17, 32):
        for config, block in SPECS[:5]:
            torch.manual_seed(20261220)
            model = build(config, block).double().eval()
            x, dy = [torch.randn(2, D, length, dtype=torch.double).transpose(-1, -2)
                     for _ in range(2)]
            modes = ["original", "double_norm"]
            if hasattr(model, "in_norm"):
                modes.insert(1, "double_out")
            scores = {mode: compare(model, x, dy, mode) for mode in modes}
            if any(r["unused"] != scores["original"]["unused"] for r in scores.values()):
                raise ValueError("对照改变了参与求导的参数")
            rows.append({"name": block, "length": length, **scores})
    print(json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2))
    return int(any(r["double_norm"]["max"] >= 1e-8 for r in rows))


if __name__ == "__main__":
    sys.exit(main())
