#!/usr/bin/env python3
"""Multi-GPU NCCL acceptance worker for DistributedSequenceParallelAdjointBlock."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import (
    distributed_sequence_parallel_adjoint as dsp,
)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("NCCL sequence-parallel worker requires CUDA GPUs")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", local_rank)
        torch.manual_seed(42)
        d_model, num_groups, seq_local = 16, 2, 8
        block = dsp.DistributedSequenceParallelAdjointBlock(
            d_model=d_model, num_ranks=world_size, num_groups=num_groups, seed=101
        ).to(device=device, dtype=torch.float32)
        x_local = torch.randn(2, seq_local, d_model, device=device, dtype=torch.float32, requires_grad=True)
        y_local = block.forward_distributed(x_local, process_group=dist.group.WORLD)
        loss = y_local.pow(2).mean()
        loss.backward()
        assert torch.isfinite(y_local).all(), "Non-finite forward output under NCCL"
        assert x_local.grad is not None and torch.isfinite(x_local.grad).all(), "Non-finite input grad under NCCL"
        if rank == 0:
            print(f"[NCCL SP PASS] world_size={world_size} loss={loss.item():.6f}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
