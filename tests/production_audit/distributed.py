"""本机双进程 Gloo 验证。只使用本仓库插件、临时文件会合和小张量。"""
from datetime import timedelta
import json
import math
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import deepspeed_megatron_physics_plugin as plug
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import distributed_sequence_parallel_adjoint as ring


def maximum(xs):
    vals = [float(v.detach().abs().max()) for v in xs if v.numel()]
    if not vals or not all(math.isfinite(v) for v in vals):
        raise ValueError("差值为空或出现非有限值")
    return max(vals)


def eval_between_steps(rank, kind):
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3)
    wrapper.partition_parameters_across_ranks()
    optimizer = torch.optim.SGD(block.parameters(), lr=.01)
    g = torch.Generator().manual_seed(2100 + rank)
    x = torch.randn(2, 7, 8, dtype=torch.double, generator=g)
    wrapper(x).sum().backward()
    saved = {n: grad.clone() for n, grad in wrapper.reduce_scatter_gradients().items()}
    initial = {n: p.detach().clone() for n, p in block.named_parameters()}
    with torch.no_grad():
        if kind == "numpy":
            wrapper(x.numpy())
        elif kind == "torch":
            wrapper(x)
    live = sum(p.grad is not None for p in block.parameters())
    optimizer.step()
    delta = maximum(p - initial[n] for n, p in block.named_parameters())
    error = maximum(p - (initial[n] - .01 * saved[n]) for n, p in block.named_parameters())
    return {"id": "read-" + kind, "pass": error < 1e-12 and len(saved) == live == 14,
            "retained": live, "step_size": delta, "error": error}


def disjoint(rank):
    """各进程有一个等长的活跃参数，缺失梯度的全量参照按零补齐。"""
    block = plug.HybridPhysicalMoABlock(8, seed=101)
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(block)
    wrapper.partition_parameters_across_ranks()
    wrapper.all_gather_parameters()
    names = ["s0_omega_raw", "s0_m_gap_raw"]
    params = dict(block.named_parameters())
    for p in params.values():
        p.grad = None
    params[names[rank]].grad = torch.full_like(params[names[rank]], rank + 1.)
    expected = {}
    for name in names:
        p = params[name]
        g = torch.zeros_like(p) if p.grad is None else p.grad.clone()
        dist.all_reduce(g)
        expected[name] = g.chunk(2)[rank]
    # 两个进程的归约次数和尺寸一致。此处只检查参数名是否仍一一对应。
    local = wrapper.reduce_scatter_gradients()
    errors = [local.get(k, torch.zeros_like(v)) - v for k, v in expected.items()]
    gap = maximum(errors)
    return {"id": "disjoint", "pass": gap < 1e-12, "error": gap,
            "got": {k: t.tolist() for k, t in local.items() if k in names},
            "expected": {k: v.tolist() for k, v in expected.items()}}


def compare_ring(rank, a, b):
    start, end = (0, a) if rank == 0 else (a, a + b)
    rng = torch.Generator().manual_seed(1011)
    x = torch.randn(2, a + b, 8, dtype=torch.double, generator=rng, requires_grad=True)
    dy = torch.randn(x.shape, dtype=x.dtype, generator=rng)
    dy[:, :a].zero_()
    ref = ring.DistributedSequenceParallelModule(8, num_ranks=1).double()
    expected = ref(x)
    expected.backward(dy)
    local = x[:, start:end].detach().clone().requires_grad_()
    module = ring.DistributedSequenceParallelModule(8, num_ranks=2, process_group=dist.group.WORLD).double()
    actual = module(local)
    actual.backward(dy[:, start:end].contiguous())
    p0 = dict(ref.named_parameters())
    gap = maximum([actual - expected[:, start:end], local.grad - x.grad[:, start:end],
                   *(p.grad - p0[n].grad for n, p in module.named_parameters())])
    return {"id": f"ring-{a}-{b}", "pass": gap < 1e-10, "error": gap,
            "local_dx_norm": float(local.grad.norm())}


def worker(rank, tmp):
    torch.set_num_threads(1)
    base = Path(tmp)
    dist.init_process_group("gloo", init_method=(base / "store").as_uri(), world_size=2,
                            rank=rank, timeout=timedelta(seconds=60))
    try:
        rows = [eval_between_steps(rank, kind) for kind in ("none", "numpy", "torch")]
        rows.append(disjoint(rank))
        rows.extend(compare_ring(rank, a, b) for a, b in ((4, 4), (3, 4)))
        (base / f"{rank}.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main():
    with tempfile.TemporaryDirectory(prefix="moa-check-") as tmp:
        mp.spawn(worker, args=(tmp,), nprocs=2, join=True)
        results = [json.loads((Path(tmp) / f"{i}.json").read_text(encoding="utf-8")) for i in range(2)]
    print(json.dumps({"ranks": results}, ensure_ascii=False, indent=2))
    return int(any(not r["pass"] for group in results for r in group))


if __name__ == "__main__":
    sys.exit(main())
