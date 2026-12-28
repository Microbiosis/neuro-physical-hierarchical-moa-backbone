"""B1 分布式训练与序列并行存量问题回归。"""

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
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import (  # noqa: E402
    distributed_sequence_parallel_adjoint as ring,
)


def _simulated_wrapper():
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(
        block, zero_stage=3, num_ranks=2, rank=0
    )
    wrapper.partition_parameters_across_ranks()
    return block, wrapper


def _reduce_once(block, wrapper):
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    wrapper(x).sum().backward()
    wrapper.reduce_scatter_gradients()
    return x


def test_issue_003_forward_before_reduce_fails_fast() -> None:
    _, wrapper = _simulated_wrapper()
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    wrapper(x).sum().backward()

    with pytest.raises(RuntimeError, match="reduce_scatter_gradients"):
        with torch.no_grad():
            wrapper(x)


def test_issue_004_repeated_reduce_is_rejected() -> None:
    _, wrapper = _simulated_wrapper()
    _reduce_once(None, wrapper)

    with pytest.raises(RuntimeError, match="already|once|重复"):
        wrapper.reduce_scatter_gradients()


def test_issue_006_rank_must_be_in_range() -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    with pytest.raises(ValueError, match="rank"):
        plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=2, rank=2)


def test_issue_009_local_numpy_read_does_not_gather(monkeypatch) -> None:
    block, wrapper = _simulated_wrapper()

    def fail_gather(*_args, **_kwargs):
        raise AssertionError("local parameter read triggered a collective")

    monkeypatch.setattr(wrapper, "_gather_shards", fail_gather)
    params = block._params
    assert set(params) == set(dict(block.named_parameters()))
    assert params["s0_omega_raw"].shape == (4,)


@pytest.mark.parametrize(
    ("d_model", "num_groups"),
    [(9, 3), (8, 3), (8, 0)],
)
def test_issue_012_013_sequence_geometry_is_validated(
    d_model: int, num_groups: int
) -> None:
    with pytest.raises(ValueError, match="d_model|num_groups|divisible|positive"):
        ring.DistributedSequenceParallelEngine(
            d_model=d_model, num_ranks=2, num_groups=num_groups
        )


def test_issue_015_uneven_tensor_sequence_is_rejected() -> None:
    module = ring.DistributedSequenceParallelModule(
        d_model=8, num_ranks=4, num_groups=2
    ).double()
    x = torch.randn(1, 7, 8, dtype=torch.float64)

    with pytest.raises(ValueError, match="divisible|sequence"):
        module(x)


def test_issue_016_boundary_shapes_are_validated() -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    plugin = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    bad_boundary = {
        "q_bound": torch.zeros(1, 4, dtype=torch.float64),
        "p_bound": torch.zeros(2, 4, dtype=torch.float64),
    }

    with pytest.raises(ValueError, match="boundary|shape|batch"):
        plugin.forward_distributed_step(
            x, rank=1, prev_boundary=bad_boundary, allow_dist_p2p=False
        )


def _world_size_mismatch_worker(rank: int, init_method: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        with pytest.raises(ValueError, match="world size|world_size|进程"):
            plug.DeepSpeedZeROCompatibleWrapper(
                block, zero_stage=3, num_ranks=3, rank=rank
            )
    finally:
        dist.destroy_process_group()


def test_issue_005_configured_world_size_must_match_runtime() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="b1-world-size-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_world_size_mismatch_worker, args=(init_method,), nprocs=2, join=True)


def _p2p_boundary_worker(rank: int, init_method: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        module = ring.DistributedSequenceParallelModule(
            d_model=8,
            num_ranks=2,
            num_groups=2,
            process_group=dist.group.WORLD,
        ).double()
        x = torch.randn(1, 2, 8, dtype=torch.float64)
        y, boundaries = module(x, return_boundaries=True)
        assert y.shape == x.shape
        assert len(boundaries) == 1
        q_bound, p_bound, w_bound = boundaries[0]
        assert q_bound.shape == (1, 4)
        assert p_bound.shape == (1, 4)
        assert w_bound.shape == (1, 2, 4, 4)
        y.sum().backward()
        assert all(param.grad is not None for param in module.parameters())
    finally:
        dist.destroy_process_group()


def test_issue_014_p2p_forward_returns_requested_boundaries() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="b1-boundaries-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(_p2p_boundary_worker, args=(init_method,), nprocs=2, join=True)
