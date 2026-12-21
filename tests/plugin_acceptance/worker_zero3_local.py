import os, sys
from pathlib import Path
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import (
    deepspeed_megatron_physics_plugin as m,
)

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("gloo", rank=rank, world_size=world)   # CPU / gloo

D = 8
blk = m.HybridPhysicalMoABlock(d_model=D, seed=101)
z = m.DeepSpeedZeROCompatibleWrapper(blk, zero_stage=3)
ref_full = {n: p.detach().clone() for n, p in blk.named_parameters()}
total_full = sum(v.numel() for v in ref_full.values())

z.partition_parameters_across_ranks()
live = sum(p.data.numel() for _, p in blk.named_parameters())
print("[r%d] 1.SHRINK %d -> %d (%.1f%%) status=%s" % (
    rank, total_full, live, 100.0 * live / total_full,
    sorted({p.ds_status for _, p in blk.named_parameters()})), flush=True)

torch.manual_seed(2000 + rank)
x = torch.randn(2, 8, D, dtype=torch.float64)      # 不需要梯度（上轮崩的场景）
try:
    y = z.forward(x)
    y.sum().backward()
    ng = sum(1 for _, p in blk.named_parameters() if p.grad is not None)
    gn = sum(float(p.grad.norm()) ** 2 for _, p in blk.named_parameters() if p.grad is not None) ** 0.5
    print("[r%d] 2.TRAIN OK ngrads=%d |g|=%.6f" % (rank, ng, gn), flush=True)
except Exception as e:
    print("[r%d] 2.TRAIN FAIL %s: %s" % (rank, type(e).__name__, str(e)[:300]), flush=True)
    dist.barrier(); dist.destroy_process_group(); sys.exit(1)

local_grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
ref_sum = {}
for n, g in local_grads.items():
    t = g.flatten().clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    ref_sum[n] = t

shards = z.reduce_scatter_gradients()
worst, checked = 0.0, 0
for n, sh in shards.items():
    meta = z._param_partitions[n]
    chunk, total = meta["chunk_size"], meta["numel"]
    st, en = rank * chunk, min(rank * chunk + chunk, total)
    if en <= st:
        continue
    got = sh.flatten()[: en - st]
    expect = ref_sum[n][st:en]
    d = float((got.double() - expect.double()).abs().max())
    worst = max(worst, d); checked += 1
print("[r%d] 3.REDUCE_SCATTER %d shards worst=%.3e %s" % (
    rank, checked, worst, "OK" if worst < 1e-12 else "MISMATCH"), flush=True)

a = torch.tensor([sum(float(s.sum()) for s in shards.values())], dtype=torch.float64)
b = torch.tensor([sum(float(g.sum()) for g in local_grads.values())], dtype=torch.float64)
dist.all_reduce(a, op=dist.ReduceOp.SUM); dist.all_reduce(b, op=dist.ReduceOp.SUM)
if rank == 0:
    print("  4.SUM shards=%.8f grads=%.8f ratio=%.8f" % (
        float(a[0]), float(b[0]), float(a[0]) / max(abs(float(b[0])), 1e-12)), flush=True)

dist.barrier(); dist.destroy_process_group()
print("[r%d] done" % rank, flush=True)
