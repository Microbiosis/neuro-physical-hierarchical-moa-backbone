"""两个进程切分同一序列，逐项对照完整序列的边界、输出和梯度。"""
import argparse
from datetime import timedelta
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from worker_zero3_gloo import _load_plugin


def _case(plugin, rank, device, sizes, downstream_only):
    # 两个进程生成同一个完整样本，各自只用所负责的片段做并行计算。
    a, b = sizes
    start, end = (0, a) if rank == 0 else (a, a + b)
    rng = torch.Generator().manual_seed(1234)
    x = torch.randn(2, a + b, 8, generator=rng, dtype=torch.float64).requires_grad_()
    dy = torch.randn(x.shape, generator=rng, dtype=x.dtype)
    if downstream_only:
        dy[:, :a].zero_()

    reference = plugin.HybridPhysicalMoABlock(8, seed=101).double()
    expected = reference(x)
    expected.backward(dy)
    with torch.no_grad():
        _, q, p = reference.forward_with_boundary(x[:, :end])

    block = plugin.HybridPhysicalMoABlock(8, seed=101).to(device=device, dtype=x.dtype)
    sp = plugin.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)
    local = x.detach()[:, start:end].clone().to(device).requires_grad_()
    y, boundary = sp.forward_distributed_step(local, rank=rank)
    y.backward(dy[:, start:end].contiguous().to(device))
    # 插件内部已对各进程的参数梯度求和。这里不能再归约一次。
    values = {
        "y": (y, expected[:, start:end]),
        "q": (boundary["q_bound"], q),
        "p": (boundary["p_bound"], p),
        "dx": (local.grad, x.grad[:, start:end]),
    }
    ref_params = dict(reference.named_parameters())
    for name, param in block.named_parameters():
        values[name] = (param.grad, ref_params[name].grad)

    worst = 0.0
    for name, (actual, target) in values.items():
        if actual is None or target is None:
            raise AssertionError(f"进程 {rank} 缺少 {name}")
        actual, target = actual.detach().cpu(), target.detach()
        if not (torch.isfinite(actual).all() and torch.isfinite(target).all()):
            raise AssertionError(f"进程 {rank} 的 {name} 非有限")
        torch.testing.assert_close(actual, target, atol=1e-10, rtol=0,
                                   msg=lambda detail: f"进程 {rank} 的 {name} 偏差超限\n{detail}")
        if actual.numel():
            worst = max(worst, float((actual - target).abs().max()))
    norm = float(local.grad.norm())
    if downstream_only and rank == 0 and norm == 0:
        raise AssertionError("后段损失未传回前段")
    print(f"进程 {rank} 分段 {a}+{b} 仅后段损失={downstream_only} "
          f"最大绝对差={worst:.3e} 输入梯度范数={norm:.6g}", flush=True)


def _worker(rank, backend, init_method):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(backend, init_method=init_method, rank=rank, world_size=2,
                            timeout=timedelta(seconds=120))
    try:
        plugin = _load_plugin()
        for sizes, downstream_only in [((4, 4), False), ((3, 4), True),
                                       ((0, 7), False), ((7, 0), False)]:
            _case(plugin, rank, device, sizes, downstream_only)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()
    if args.backend == "nccl" and (not dist.is_nccl_available() or torch.cuda.device_count() < 2):
        parser.error("NCCL 对照需要支持 NCCL 的 PyTorch 和至少两张显卡")
    with tempfile.TemporaryDirectory(prefix="sequence-parallel-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_worker, args=(args.backend, init_method), nprocs=2, join=True)


if __name__ == "__main__":
    main()
