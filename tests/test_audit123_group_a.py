"""Group A regression tests for the 123-item static audit."""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


def _init_gloo(rank: int, init_method: str, world_size: int = 2) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )


def _spawn_gloo(worker, *extra_args, nprocs: int = 2) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="audit123-group-a-") as tmp:
        init_method = (Path(tmp) / "store").as_uri()
        mp.spawn(worker, args=(init_method, *extra_args), nprocs=nprocs, join=True)


# ------------------------------------------------------------------------------
# Item 1: DistributedRingP2PChunkAutogradFn backward with sync_param_grads=False
# ------------------------------------------------------------------------------
def _item1_sync_false_worker(rank: int, init_method: str) -> None:
    _init_gloo(rank, init_method)
    try:
        rng = torch.Generator().manual_seed(12345)
        x_full = torch.randn(2, 8, 8, dtype=torch.float64, generator=rng)
        dy_full = torch.randn(2, 8, 8, dtype=torch.float64, generator=rng)
        dy_full[:, :4, :].zero_()

        ref = ring.DistributedSequenceParallelModule(d_model=8, num_ranks=1, num_groups=2, seed=77).double()
        x_ref = x_full.clone().requires_grad_(True)
        y_ref = ref(x_ref)
        y_ref.backward(dy_full)

        mod = ring.DistributedSequenceParallelModule(
            d_model=8, num_ranks=2, num_groups=2, seed=77, process_group=dist.group.WORLD
        ).double()
        s, e = rank * 4, (rank + 1) * 4
        x_loc = x_full[:, s:e, :].clone().requires_grad_(True)
        y_loc = mod(x_loc, sync_param_grads=False)
        y_loc.backward(dy_full[:, s:e, :].contiguous())

        torch.testing.assert_close(y_loc.detach(), y_ref.detach()[:, s:e, :], rtol=0.0, atol=1e-12)
        torch.testing.assert_close(x_loc.grad, x_ref.grad[:, s:e, :], rtol=0.0, atol=1e-12)
        if rank == 0:
            assert float(x_loc.grad.norm()) > 0.0

        mod.synchronize_parameter_gradients()
        ref_params = dict(ref.named_parameters())
        for name, param in mod.named_parameters():
            torch.testing.assert_close(param.grad, ref_params[name].grad, rtol=0.0, atol=1e-12)
    finally:
        dist.destroy_process_group()


def test_item01_ring_p2p_backward_sync_param_grads_false_no_deadlock() -> None:
    _spawn_gloo(_item1_sync_false_worker)


# ------------------------------------------------------------------------------
# Item 2: Deterministic parameter gradient sync with disjoint None grads
# ------------------------------------------------------------------------------
def _item2_disjoint_sync_worker(rank: int, init_method: str) -> None:
    _init_gloo(rank, init_method)
    try:
        # 2a. DistributedSequenceParallelModule
        mod = ring.DistributedSequenceParallelModule(
            d_model=8, num_ranks=2, num_groups=2, seed=77, process_group=dist.group.WORLD
        ).double()
        params = dict(mod.named_parameters())
        for p in params.values():
            p.grad = None
        if rank == 0:
            base = torch.arange(params["omega_raw"].numel(), dtype=torch.float64).repeat_interleave(2)[::2]
            assert not base.is_contiguous()
            params["omega_raw"].grad = base  # non-contiguous stride=2
            params["dt_raw"].grad = torch.full_like(params["dt_raw"], 3.0)
        else:
            params["oja_eta_raw"].grad = torch.full_like(params["oja_eta_raw"], 5.0)
            params["dt_raw"].grad = torch.full_like(params["dt_raw"], 7.0)

        mod.synchronize_parameter_gradients()
        expected_omega = torch.arange(params["omega_raw"].numel(), dtype=torch.float64)
        torch.testing.assert_close(params["omega_raw"].grad, expected_omega, rtol=0.0, atol=0.0)
        torch.testing.assert_close(params["oja_eta_raw"].grad, torch.full_like(params["oja_eta_raw"], 5.0))
        torch.testing.assert_close(params["dt_raw"].grad, torch.full_like(params["dt_raw"], 10.0))
        assert params["gamma_raw"].grad is None

        # 2b. MegatronSequenceParallelPlugin
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        sp = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2, sp_group=dist.group.WORLD)
        bparams = dict(block.named_parameters())
        for p in bparams.values():
            p.grad = None
        if rank == 0:
            bparams["s0_omega_raw"].grad = torch.full_like(bparams["s0_omega_raw"], 2.0)
        else:
            bparams["s1_omega_raw"].grad = torch.full_like(bparams["s1_omega_raw"], 4.0)

        sp.synchronize_parameter_gradients()
        torch.testing.assert_close(bparams["s0_omega_raw"].grad, torch.full_like(bparams["s0_omega_raw"], 2.0))
        torch.testing.assert_close(bparams["s1_omega_raw"].grad, torch.full_like(bparams["s1_omega_raw"], 4.0))
        assert bparams["gate_stage0"].grad is None
    finally:
        dist.destroy_process_group()


def test_item02_synchronize_parameter_gradients_disjoint_no_deadlock() -> None:
    _spawn_gloo(_item2_disjoint_sync_worker)


# ------------------------------------------------------------------------------
# Item 3: Consistent terminal boundary semantics in single vs distributed mode
# ------------------------------------------------------------------------------
def _item3_boundary_parity_worker(rank: int, init_method: str) -> None:
    _init_gloo(rank, init_method)
    try:
        rng = torch.Generator().manual_seed(303)
        x_full = torch.randn(2, 8, 8, dtype=torch.float64, generator=rng)

        single = ring.DistributedSequenceParallelModule(d_model=8, num_ranks=2, num_groups=2, seed=77).double()
        y_single, b_single = single(x_full, return_boundaries=True)
        assert len(b_single) == 2

        dist_mod = ring.DistributedSequenceParallelModule(
            d_model=8, num_ranks=2, num_groups=2, seed=77, process_group=dist.group.WORLD
        ).double()
        s, e = rank * 4, (rank + 1) * 4
        y_dist, b_dist = dist_mod(x_full[:, s:e, :], return_boundaries=True)
        assert len(b_dist) == 1

        torch.testing.assert_close(y_dist, y_single[:, s:e, :], rtol=0.0, atol=1e-12)
        for got, exp in zip(b_dist[0], b_single[rank]):
            torch.testing.assert_close(got, exp, rtol=0.0, atol=1e-12)
            assert float(got.abs().max()) > 0.0
    finally:
        dist.destroy_process_group()


def test_item03_return_boundaries_terminal_semantics_match() -> None:
    _spawn_gloo(_item3_boundary_parity_worker)


# ------------------------------------------------------------------------------
# Item 4: History memory budget accounts for NumPy fp64 fallback without Triton
# ------------------------------------------------------------------------------
def test_item04_history_budget_cuda_without_triton(monkeypatch) -> None:
    fake_cuda = SimpleNamespace(shape=(2, 4, 8), is_cuda=True, dtype=torch.float32)
    monkeypatch.setattr(ring, "HAS_TRITON", False)
    got_no_triton = ring._history_bytes_for_chunk(fake_cuda, num_groups=2, local_seq_len=4)
    expected_np_fp64 = 2 * (4 + 1) * 2 * 4 * 4 * 8
    assert got_no_triton == expected_np_fp64

    monkeypatch.setattr(ring, "HAS_TRITON", True)
    got_with_triton = ring._history_bytes_for_chunk(fake_cuda, num_groups=2, local_seq_len=4)
    expected_gpu_fp32 = 2 * 4 * 2 * 4 * 4 * 4
    assert got_with_triton == expected_gpu_fp32

    got_empty_chunk = ring._history_bytes_for_chunk(fake_cuda, num_groups=2, local_seq_len=0)
    assert got_empty_chunk == 2 * 1 * 2 * 4 * 4 * 8

    if torch.cuda.is_available():
        monkeypatch.setattr(ring, "HAS_TRITON", False)
        budget = (expected_gpu_fp32 + expected_np_fp64) // 2
        mod = ring.DistributedSequenceParallelModule(
            d_model=8, num_ranks=1, num_groups=2, max_history_bytes=budget
        ).cuda()
        x = torch.randn(2, 4, 8, device="cuda", dtype=torch.float32)
        with pytest.raises(ValueError, match="max_history_bytes"):
            mod(x)


# ------------------------------------------------------------------------------
# Items 5, 6, 7: SP world_size mismatch, rank identity check, NumPy simulation
# ------------------------------------------------------------------------------
def _items567_worker(rank: int, init_method: str) -> None:
    _init_gloo(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        x = torch.randn(2, 4, 8, dtype=torch.float64)

        # Item 5: mismatched world size must raise instead of silently disabling P2P
        bad_sp = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=3, sp_group=dist.group.WORLD)
        with pytest.raises(ValueError, match="world size|num_sp_ranks"):
            bad_sp.forward_distributed_step(x, rank=rank, allow_dist_p2p=True)
        with pytest.raises(ValueError, match="world size|num_sp_ranks"):
            bad_sp.synchronize_parameter_gradients()
        zeros = torch.zeros(2, 4, dtype=torch.float64)
        with pytest.raises(ValueError, match="world size|num_sp_ranks"):
            plug._DistributedSequenceParallelAutogradFn.apply(
                x, zeros, zeros, rank, 3, dist.group.WORLD, True, True,
                block.s0_omega_raw, block.s0_m_gap_raw, block.s0_alpha_raw,
                block.s1_omega_raw, block.s1_gamma_raw, block.s1_dt_raw, block.s1_kappa_inh_raw,
                block.s3_branch_mix_raw, block.s6_tau_raw, block.s6_beta_raw,
                block.gate_stage0, block.gate_stage1, block.gate_stage3, block.gate_stage6,
            )

        # Item 6: wrong rank identity (in-range but not runtime rank) must raise
        sp = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2, sp_group=dist.group.WORLD)
        wrong_rank = 1 - rank
        with pytest.raises(ValueError, match="runtime rank|rank"):
            sp.forward_distributed_step(x, rank=wrong_rank, allow_dist_p2p=True)
        with pytest.raises(ValueError, match="runtime rank|rank"):
            plug._DistributedSequenceParallelAutogradFn.apply(
                x, zeros, zeros, wrong_rank, 2, dist.group.WORLD, True, True,
                block.s0_omega_raw, block.s0_m_gap_raw, block.s0_alpha_raw,
                block.s1_omega_raw, block.s1_gamma_raw, block.s1_dt_raw, block.s1_kappa_inh_raw,
                block.s3_branch_mix_raw, block.s6_tau_raw, block.s6_beta_raw,
                block.gate_stage0, block.gate_stage1, block.gate_stage3, block.gate_stage6,
            )

        # Item 7: NumPy single-machine simulation succeeds inside matching initialized PG
        x_np = np.random.default_rng(707).normal(size=(2, 8, 8))
        y_sp_np, bounds_np = sp.forward_sequence_parallel(x_np)
        y_ref_np = block.forward(x_np)
        assert len(bounds_np) == 2
        np.testing.assert_allclose(y_sp_np, y_ref_np, rtol=0.0, atol=1e-13)
    finally:
        dist.destroy_process_group()


def test_items05_06_07_sp_validation_and_numpy_sim() -> None:
    _spawn_gloo(_items567_worker)


# ------------------------------------------------------------------------------
# Items 8 & 9: ZeRO-3 + SP premature release & direct forward_with_boundary
# ------------------------------------------------------------------------------
def test_item08_zero3_with_sp_keeps_params_gathered_and_hooks_manual_release() -> None:
    x_data = torch.randn(2, 4, 8, dtype=torch.float64)

    ref = plug.HybridPhysicalMoABlock(8, seed=101).double()
    ref_x = x_data.clone().requires_grad_(True)
    ref_y = ref(ref_x)
    ref_y.sum().backward()

    for manual_release in (False, True):
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=2, rank=0)
        zw.partition_parameters_across_ranks()
        sp = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)

        x = x_data.clone().requires_grad_(True)
        y, _ = sp.forward_distributed_step(x, rank=0, allow_dist_p2p=False)
        for p in block.parameters():
            assert p.ds_status == "AVAILABLE"
        if manual_release:
            zw.release_partitioned_parameters()
            assert all(p.ds_status == "PARTITIONED" for p in block.parameters())

        y.sum().backward()
        torch.testing.assert_close(x.grad, ref_x.grad, rtol=0.0, atol=1e-12)
        for name, p in block.named_parameters():
            assert p.grad is not None
            assert p.grad.shape == p.ds_shape == p.shape
            torch.testing.assert_close(p.grad, ref.get_parameter(name).grad, rtol=0.0, atol=1e-12)


def test_item09_direct_forward_with_boundary_restores_and_hooks(monkeypatch) -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=2, rank=0)
    zw.partition_parameters_across_ranks()

    x = torch.randn(2, 4, 8, dtype=torch.float64)
    block(x).sum().backward()
    zw.reduce_scatter_gradients()

    with torch.no_grad():
        block.forward_with_boundary(x)
    for p in block.parameters():
        assert p.ds_status == "PARTITIONED"
        assert p.grad is p.ds_grad_shard

    # Error path during read-only forward_with_boundary must also release & restore
    def boom(*_args, **_kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(plug.HybridPhysicalMoABlockFunction, "apply", boom)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="injected failure"):
            block.forward_with_boundary(x)
    for p in block.parameters():
        assert p.ds_status == "PARTITIONED"
        assert p.grad is p.ds_grad_shard


def test_item09_direct_forward_with_boundary_grad_enabled_manual_release() -> None:
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    ref = plug.HybridPhysicalMoABlock(8, seed=101).double()
    ref(x).sum().backward()

    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=2, rank=0)
    zw.partition_parameters_across_ranks()

    y, _, _ = block.forward_with_boundary(x)
    assert all(p.ds_status == "AVAILABLE" for p in block.parameters())
    zw.release_partitioned_parameters()
    y.sum().backward()
    for name, p in block.named_parameters():
        assert p.grad.shape == p.ds_shape == p.shape
        torch.testing.assert_close(p.grad, ref.get_parameter(name).grad, rtol=0.0, atol=1e-12)


# ------------------------------------------------------------------------------
# Item 10: Re-partitioning validates num_ranks & rank
# ------------------------------------------------------------------------------
def test_item10_repartition_validates_num_ranks_and_rank() -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=4, rank=3)
    zw.partition_parameters_across_ranks()

    for bad in (0, -2, 2):
        with pytest.raises(ValueError):
            zw.partition_parameters_across_ranks(num_ranks=bad)
        assert zw.world_size == 4

    zw_ok = plug.DeepSpeedZeROCompatibleWrapper(
        plug.HybridPhysicalMoABlock(8, seed=101).double(), zero_stage=3, num_ranks=4, rank=0
    )
    zw_ok.partition_parameters_across_ranks()
    shards = zw_ok.partition_parameters_across_ranks(num_ranks=2)
    assert zw_ok.world_size == 2
    assert len(shards) == 2


def _item10_dist_worker(rank: int, init_method: str) -> None:
    _init_gloo(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3)
        zw.partition_parameters_across_ranks()
        with pytest.raises(ValueError, match="world size"):
            zw.partition_parameters_across_ranks(num_ranks=3)
        assert zw.world_size == 2
    finally:
        dist.destroy_process_group()


def test_item10_repartition_dist_world_size_mismatch() -> None:
    _spawn_gloo(_item10_dist_worker)


# ------------------------------------------------------------------------------
# Items 11, 12, 13: Duplicate reduce guard, ZeRO-2 grad shards, None is None
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("stage", [1, 2])
def test_item11_zero12_duplicate_reduce_rejected_and_next_step_allowed(stage: int) -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=stage, num_ranks=2, rank=0)
    zw.partition_parameters_across_ranks()
    opt = torch.optim.SGD(block.parameters(), lr=0.05)
    x = torch.randn(2, 4, 8, dtype=torch.float64)

    for set_to_none in (True, False):
        opt.zero_grad(set_to_none=set_to_none)
        zw(x).sum().backward()
        zw.reduce_scatter_gradients()
        with pytest.raises(RuntimeError, match="already"):
            zw.reduce_scatter_gradients()
        opt.step()


def test_item11_zero3_non_releasing_duplicate_reduce_rejected() -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=2, rank=0)
    zw.partition_parameters_across_ranks()
    zw(torch.randn(2, 4, 8, dtype=torch.float64)).sum().backward()
    zw.reduce_scatter_gradients(release_params=False)
    with pytest.raises(RuntimeError, match="already"):
        zw.reduce_scatter_gradients(release_params=False)


def _item12_zero2_shard_worker(rank: int, init_method: str) -> None:
    _init_gloo(rank, init_method)
    try:
        block = plug.HybridPhysicalMoABlock(8, seed=101).double()
        zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=2)
        zw.partition_parameters_across_ranks()
        init_params = {n: p.detach().clone() for n, p in block.named_parameters()}

        x = torch.full((1, 2, 8), float(rank + 1), dtype=torch.float64)
        zw(x).sum().backward()
        local_full = {n: p.grad.detach().clone() for n, p in block.named_parameters()}
        shards = zw.reduce_scatter_gradients()

        for name, p in block.named_parameters():
            meta = zw._param_partitions[name]
            chunk = meta["chunk_size"]
            total = meta["numel"]
            assert p.ds_grad_shard.shape == (chunk,)
            assert shards[name].shape == (chunk,)
            reduced = local_full[name].flatten().clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            padded = torch.zeros(meta["padded_total"], dtype=p.dtype)
            padded[:total].copy_(reduced)
            torch.testing.assert_close(
                p.ds_grad_shard, padded[rank * chunk : (rank + 1) * chunk], rtol=0.0, atol=1e-12
            )
            torch.testing.assert_close(p.grad.flatten(), reduced, rtol=0.0, atol=1e-12)

        torch.optim.SGD(block.parameters(), lr=0.1).step()
        # Verify weights actually moved AND replicas match
        moved = max(float((p - init_params[n]).abs().max()) for n, p in block.named_parameters())
        assert moved > 0.0
        for name, p in block.named_parameters():
            gathered = [torch.empty_like(p) for _ in range(2)]
            dist.all_gather(gathered, p.detach())
            torch.testing.assert_close(gathered[0], gathered[1], rtol=0.0, atol=1e-12)
    finally:
        dist.destroy_process_group()


def test_item12_zero2_populates_grad_shards_and_keeps_opt_step_valid() -> None:
    _spawn_gloo(_item12_zero2_shard_worker)


def test_item13_partitioned_none_grads_not_mistaken_for_already_reduced() -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    zw = plug.DeepSpeedZeROCompatibleWrapper(block, zero_stage=3, num_ranks=2, rank=0)
    zw.partition_parameters_across_ranks()
    assert all(p.grad is None for p in block.parameters())
    assert zw.reduce_scatter_gradients() == {}

    for p in block.parameters():
        p.ds_grad_shard = None
    assert zw.reduce_scatter_gradients() == {}


# ------------------------------------------------------------------------------
# Item 14 (plugin part): Input width vs parameter width validation
# ------------------------------------------------------------------------------
def test_item14_plugin_width_validation() -> None:
    block = plug.HybridPhysicalMoABlock(8, seed=101).double()
    sp = plug.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)

    for bad_x in (
        torch.randn(2, 4, 16, dtype=torch.float64),
        torch.randn(2, 4, 6, dtype=torch.float64),
        torch.randn(2, 4, 7, dtype=torch.float64),
        torch.randn(4, 8, dtype=torch.float64),
        np.zeros((2, 4, 16), dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            block.forward_with_boundary(bad_x)

    with pytest.raises(ValueError):
        block.forward_with_boundary(
            torch.randn(2, 4, 8, dtype=torch.float64),
            q_init=torch.zeros(2, 6, dtype=torch.float64),
        )

    with pytest.raises(ValueError):
        sp.forward_distributed_step(
            torch.randn(2, 4, 16, dtype=torch.float64), rank=0, allow_dist_p2p=False
        )

    wide_x = torch.randn(2, 4, 16, dtype=torch.float64)
    wide_q = torch.zeros(2, 8, dtype=torch.float64)
    with pytest.raises(ValueError, match="s0_omega_raw"):
        plug.HybridPhysicalMoABlockFunction.apply(
            wide_x, wide_q, wide_q,
            block.s0_omega_raw, block.s0_m_gap_raw, block.s0_alpha_raw,
            block.s1_omega_raw, block.s1_gamma_raw, block.s1_dt_raw, block.s1_kappa_inh_raw,
            block.s3_branch_mix_raw, block.s6_tau_raw, block.s6_beta_raw,
            block.gate_stage0, block.gate_stage1, block.gate_stage3, block.gate_stage6,
        )

    with pytest.raises(ValueError, match="s0_omega_raw"):
        plug.dispatch_triton_cuda_kernels(
            wide_x, wide_q, wide_q,
            block.s0_omega_raw, block.s0_m_gap_raw, block.s0_alpha_raw,
            block.s1_omega_raw, block.s1_gamma_raw, block.s1_dt_raw, block.s1_kappa_inh_raw,
            block.s3_branch_mix_raw, block.s6_tau_raw, block.s6_beta_raw,
            block.gate_stage0, block.gate_stage1, block.gate_stage3, block.gate_stage6,
        )

    wide_traj = torch.zeros(2, 4, 8, dtype=torch.float64)
    with pytest.raises(ValueError, match="s0_omega_raw"):
        plug.dispatch_triton_cuda_backward(
            wide_x, wide_q, wide_q, wide_x, wide_q, wide_q, wide_traj, wide_traj,
            block.s0_omega_raw, block.s0_m_gap_raw, block.s0_alpha_raw,
            block.s1_omega_raw, block.s1_gamma_raw, block.s1_dt_raw, block.s1_kappa_inh_raw,
            block.s3_branch_mix_raw, block.s6_tau_raw, block.s6_beta_raw,
            block.gate_stage0, block.gate_stage1, block.gate_stage3, block.gate_stage6,
            wide_x, wide_x, wide_x, wide_x,
        )

    if torch.cuda.is_available():
        block_cuda = plug.HybridPhysicalMoABlock(8, seed=101).cuda().double()
        wide_cuda = torch.randn(2, 4, 16, device="cuda", dtype=torch.float64)
        with pytest.raises(ValueError, match="d_model"):
            block_cuda.forward_with_boundary(wide_cuda)
