"""Regression tests for ZeRO-3 read-only forward and sparse gradient fixes (R01/R02)."""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import (  # noqa: E402
    deepspeed_megatron_physics_plugin as plug,
)


class _TupleOutputModule(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-0.5, 0.5, dim, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = x * self.weight
        return out, {"norm": out.norm()}


def _check_r01_two_steps(rank: int, zero_grad_none: bool) -> None:
    ref = plug.HybridPhysicalMoABlock(8, seed=101).double()
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3)
    wrapper.partition_parameters_across_ranks()

    opt = torch.optim.SGD(block.parameters(), lr=0.01)
    ref_opt = torch.optim.SGD(ref.parameters(), lr=0.01)

    for step in range(2):
        opt.zero_grad(set_to_none=zero_grad_none)
        ref_opt.zero_grad(set_to_none=zero_grad_none)
        gen = torch.Generator().manual_seed(3100 + step * 10 + rank)
        x = torch.randn(2, 7, 8, dtype=torch.double, generator=gen)
        x_val = torch.randn(2, 5, 8, dtype=torch.double, generator=gen)

        wrapper(x).sum().backward()
        wrapper.reduce_scatter_gradients()
        ref(x).sum().backward()
        for p in ref.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        # Insert 1 read-only forward on step 0, and 2 back-to-back on step 1.
        with torch.no_grad():
            for _ in range(step + 1):
                y_val = wrapper(x_val)
                assert torch.isfinite(y_val).all()
        for name, p in block.named_parameters():
            assert p.ds_status == "PARTITIONED", (zero_grad_none, step, name)
            assert p.grad is p.ds_grad_shard, (zero_grad_none, step, name)

        opt.step()
        ref_opt.step()

        wrapper.all_gather_parameters()
        for name, p in block.named_parameters():
            expected = ref.get_parameter(name)
            torch.testing.assert_close(p, expected, rtol=0.0, atol=1e-12)
        wrapper.release_partitioned_parameters()


def _check_r02_sparse(rank: int) -> None:
    scenarios = {
        "disjoint": ({"s0_omega_raw": 1.0}, {"s0_m_gap_raw": 2.0}),
        "overlap": (
            {"s0_omega_raw": 1.0, "s0_m_gap_raw": 3.0},
            {"s0_m_gap_raw": 4.0, "s0_alpha_raw": 5.0},
        ),
        "empty": ({}, {}),
        "full": ({"__all__": 1.0}, {"__all__": 2.0}),
    }
    for label, per_rank in scenarios.items():
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        wrapper = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3)
        wrapper.partition_parameters_across_ranks()
        wrapper.all_gather_parameters()
        params = dict(block.named_parameters())
        for p in params.values():
            p.grad = None
        spec = per_rank[rank]
        if "__all__" in spec:
            for p in params.values():
                p.grad = torch.full_like(p, spec["__all__"])
        else:
            for name, val in spec.items():
                params[name].grad = torch.full_like(params[name], val)

        expected = {}
        for name, p in params.items():
            any_active = torch.tensor(
                [1 if p.grad is not None else 0], dtype=torch.int64
            )
            dist.all_reduce(any_active, op=dist.ReduceOp.SUM)
            if any_active.item() == 0:
                continue
            g = torch.zeros_like(p) if p.grad is None else p.grad.clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            meta = wrapper._param_partitions[name]
            padded = torch.zeros(meta["padded_total"], dtype=p.dtype)
            padded[: meta["numel"]].copy_(g.flatten())
            chunk = meta["chunk_size"]
            expected[name] = padded[rank * chunk : (rank + 1) * chunk]

        got = wrapper.reduce_scatter_gradients()
        assert set(got.keys()) == set(expected.keys()), (
            label,
            rank,
            got.keys(),
            expected.keys(),
        )
        for name, exp_shard in expected.items():
            torch.testing.assert_close(got[name], exp_shard, rtol=0.0, atol=1e-12)
            assert params[name].grad is params[name].ds_grad_shard
        for name, p in params.items():
            if name not in expected:
                assert p.grad is None, (label, rank, name)


def _worker(rank: int, tmp: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    base = Path(tmp)
    dist.init_process_group(
        "gloo",
        init_method=(base / "store").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        _check_r01_two_steps(rank, zero_grad_none=True)
        _check_r01_two_steps(rank, zero_grad_none=False)
        _check_r02_sparse(rank)
    finally:
        dist.destroy_process_group()


def test_r01_tuple_output_readonly_forward() -> None:
    mod = _TupleOutputModule(8)
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(mod, num_ranks=2, rank=0, zero_stage=3)
    wrapper.partition_parameters_across_ranks()
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    y, _ = wrapper(x)
    y.sum().backward()
    wrapper.reduce_scatter_gradients()
    with torch.no_grad():
        wrapper(x)
    assert mod.weight.ds_status == "PARTITIONED"
    assert mod.weight.grad is mod.weight.ds_grad_shard


def test_r01_and_r02_zero3_gloo() -> None:
    with tempfile.TemporaryDirectory(prefix="zero3-r01-r02-") as tmp:
        mp.spawn(_worker, args=(tmp,), nprocs=2, join=True)


if __name__ == "__main__":
    test_r01_tuple_output_readonly_forward()
    print("PASS: test_r01_tuple_output_readonly_forward")
    test_r01_and_r02_zero3_gloo()
    print("PASS: test_r01_and_r02_zero3_gloo")
