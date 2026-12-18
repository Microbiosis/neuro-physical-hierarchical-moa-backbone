import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _load_plugin():
    _here = os.path.dirname(os.path.abspath(__file__))
    pkg = os.path.abspath(os.path.join(
        _here, "..", "..", "hybrid_moa_vl_operator_suite",
        "deepspeed_megatron_physics_plugin",
        "deepspeed_megatron_physics_plugin.py",
    ))
    spec = importlib.util.spec_from_file_location("plugin_mod", pkg)
    module = importlib.util.module_from_spec(spec)
    sys.modules["plugin_mod"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(rank):
    m = _load_plugin()
    d_model = 8
    block = m.HybridPhysicalMoABlock(d_model=d_model, seed=101)
    zero3 = m.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3)
    total_full = sum(p.numel() for _, p in block.named_parameters())

    zero3.partition_parameters_across_ranks()
    live = sum(p.data.numel() for _, p in block.named_parameters())
    print("[r%d] 1.SHRINK %d -> %d (%.1f%%) status=%s" % (
        rank, total_full, live, 100.0 * live / total_full,
        sorted({p.ds_status for _, p in block.named_parameters()}),
    ), flush=True)

    torch.manual_seed(2000 + rank)
    x = torch.randn(2, 8, d_model, dtype=torch.float64)
    y = zero3.forward(x)
    y.sum().backward()
    ngrads = sum(1 for _, p in block.named_parameters() if p.grad is not None)
    print("[r%d] 2.TRAIN OK ngrads=%d" % (rank, ngrads), flush=True)

    local_grads = {
        n: p.grad.detach().clone()
        for n, p in block.named_parameters()
        if p.grad is not None
    }
    ref_sum = {}
    for name, grad in local_grads.items():
        reduced = grad.flatten().clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        ref_sum[name] = reduced

    shards = zero3.reduce_scatter_gradients()
    worst, checked = 0.0, 0
    for name, shard in shards.items():
        meta = zero3._param_partitions[name]
        chunk, total = meta["chunk_size"], meta["numel"]
        start, end = rank * chunk, min(rank * chunk + chunk, total)
        if end <= start:
            continue
        got = shard.flatten()[:end - start]
        expected = ref_sum[name][start:end]
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-12)
        worst = max(worst, float((got.double() - expected.double()).abs().max()))
        checked += 1
    print("[r%d] 3.REDUCE_SCATTER %d shards worst=%.3e %s" % (
        rank, checked, worst, "OK" if worst < 1e-12 else "MISMATCH",
    ), flush=True)

    shard_sum = torch.tensor(
        [sum(float(s.sum()) for s in shards.values())], dtype=torch.float64,
    )
    grad_sum = torch.tensor(
        [sum(float(g.sum()) for g in local_grads.values())], dtype=torch.float64,
    )
    dist.all_reduce(shard_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM)
    if rank == 0:
        print("  4.SUM shards=%.8f grads=%.8f diff=%.3e" % (
            float(shard_sum[0]), float(grad_sum[0]), float((shard_sum - grad_sum).abs().item()),
        ), flush=True)

    if worst >= 1e-12:
        raise RuntimeError("reduce-scatter mismatch: worst=%.3e" % worst)
    torch.testing.assert_close(shard_sum, grad_sum, rtol=1e-12, atol=1e-12)

    # 独立的全量模型使用同一批数据，梯度按进程求和。复用第一轮已归约的分片。
    reference = m.HybridPhysicalMoABlock(d_model=d_model, seed=101)
    opt = torch.optim.SGD(block.parameters(), lr=0.01)
    full_opt = torch.optim.SGD(reference.parameters(), lr=0.01)
    for step in range(2):
        if step:
            opt.zero_grad(set_to_none=True)
            x = torch.randn_like(x)
            zero3(x).sum().backward()
            zero3.reduce_scatter_gradients()
        full_opt.zero_grad(set_to_none=True)
        expected_y = reference(x)
        expected_y.sum().backward()
        # 所有进程一起读当前参数的快照。更新前的复核不能破坏分片和已归约梯度。
        torch.testing.assert_close(torch.from_numpy(zero3(x.numpy())), expected_y.detach(),
                                   rtol=0, atol=1e-10)
        for name, p in block.named_parameters():
            if p.ds_status != "PARTITIONED" or p.grad is not p.ds_grad_shard:
                raise RuntimeError(f"读取 {name} 后丢失局部分片或梯度")
        for p in reference.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        full_opt.step()
        opt.step()
        for name, p in block.named_parameters():
            valid = max(0, p.ds_numel - rank * p.numel())
            if torch.count_nonzero(p[valid:]):
                raise RuntimeError(f"{name} 的分片补齐位被更新")
        zero3.all_gather_parameters()
        max_error = 0.0
        for name, p in block.named_parameters():
            expected = reference.get_parameter(name)
            torch.testing.assert_close(p, expected, rtol=0, atol=1e-12)
            max_error = max(max_error, float((p - expected).detach().abs().max()))
        zero3.release_partitioned_parameters()
        print(f"[r{rank}] SGD step={step+1} worst={max_error:.3e}", flush=True)


def _worker(rank, world_size, init_method=None):
    if init_method is None:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
    else:
        dist.init_process_group(
            "gloo", init_method=init_method, rank=rank, world_size=world_size,
        )
    try:
        _run_checks(rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the 2-rank Gloo ZeRO-3 acceptance test.",
    )
    parser.add_argument("--nproc-per-node", type=int, default=2)
    args = parser.parse_args(argv)
    if args.nproc_per_node < 2:
        parser.error("--nproc-per-node must be at least 2")

    # Preserve the torch.distributed.run entry point for environments whose
    # PyTorch build supports libuv. Direct execution uses a FileStore instead,
    # so the same acceptance test also runs on builds without libuv.
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        _worker(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
        return

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="zero3-gloo-") as tmp:
        init_file = Path(tmp) / "store"
        mp.spawn(
            _worker,
            args=(args.nproc_per_node, init_file.as_uri()),
            nprocs=args.nproc_per_node,
            join=True,
        )


if __name__ == "__main__":
    main()
