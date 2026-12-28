"""剩余分布式梯度、边界与部分反向回归。"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import (  # noqa: E402
    deepspeed_megatron_physics_plugin as plug,
)


def _init(rank: int, init_method: str, world_size: int = 2) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=15),
    )


def _stage_update_worker(rank: int, init_method: str, stage: int) -> None:
    _init(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        wrapper = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=stage)
        wrapper.partition_parameters_across_ranks()
        x = torch.full((1, 2, 8), float(rank + 1), dtype=torch.float64)
        wrapper(x).sum().backward()
        wrapper.reduce_scatter_gradients()
        torch.optim.SGD(block.parameters(), lr=0.1).step()

        name, param = next(block.named_parameters())
        gathered = [torch.empty_like(param) for _ in range(2)]
        dist.all_gather(gathered, param.detach())
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0.0, atol=1e-12)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("stage", [1, 2])
def test_issue_001_zero_stage_updates_keep_replicas_consistent(stage: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="b10-zero-stage-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_stage_update_worker, args=(init_method, stage), nprocs=2, join=True)


def _readonly_boundary_worker(rank: int, init_method: str) -> None:
    _init(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        wrapper = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3)
        wrapper.partition_parameters_across_ranks()
        x = torch.randn(1, 2, 8, dtype=torch.float64)
        wrapper(x).sum().backward()
        wrapper.reduce_scatter_gradients()
        plugin = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)
        boundary = {
            "q_bound": torch.zeros(1, 4, dtype=torch.float64),
            "p_bound": torch.zeros(1, 4, dtype=torch.float64),
        }
        with torch.no_grad():
            plugin.forward_distributed_step(
                x,
                rank=rank,
                prev_boundary=boundary,
                allow_dist_p2p=False,
            )
        for _, param in block.named_parameters():
            assert param.grad is param.ds_grad_shard
    finally:
        dist.destroy_process_group()


def test_issue_002_readonly_boundary_preserves_reduced_gradients() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="b10-readonly-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_readonly_boundary_worker, args=(init_method,), nprocs=2, join=True)


def _explicit_boundary_worker(rank: int, init_method: str) -> None:
    _init(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        plugin = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)
        boundary = {
            "q_bound": torch.zeros(1, 4, dtype=torch.float64),
            "p_bound": torch.zeros(1, 4, dtype=torch.float64),
        }
        with pytest.raises(ValueError, match="prev_boundary|P2P|explicit"):
            plugin.forward_distributed_step(
                torch.randn(1, 2, 8, dtype=torch.float64),
                rank=rank,
                prev_boundary=boundary,
                allow_dist_p2p=True,
            )
    finally:
        dist.destroy_process_group()


def test_issue_007_explicit_boundary_is_rejected_with_p2p() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="b10-boundary-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_explicit_boundary_worker, args=(init_method,), nprocs=2, join=True)


def _last_rank_backward_worker(rank: int, init_method: str) -> None:
    _init(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        plugin = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)
        x = torch.randn(1, 2, 8, dtype=torch.float64)
        y, _ = plugin.forward_distributed_step(
            x, rank=rank, allow_dist_p2p=True, sync_param_grads=False
        )
        if rank == 1:
            y.sum().backward()
    finally:
        dist.destroy_process_group()


def test_issue_008_last_rank_backward_does_not_wait_for_missing_peer() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="b10-last-backward-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_last_rank_backward_worker, args=(init_method,), nprocs=2, join=True)
