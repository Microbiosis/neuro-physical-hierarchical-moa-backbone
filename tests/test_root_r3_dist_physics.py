"""分片恢复、边界通信与物理算子可重入性回归。"""

import ast
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import distributed as dist, multiprocessing as mp, nn

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import (
    adaptive_checkpointed_adjoint_megakernels as adaptive,
)
from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import (
    deepspeed_megatron_physics_plugin as plug,
)
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import (
    distributed_sequence_parallel_adjoint as ring,
)
from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import (
    high_order_pde_ode_megakernels as high,
)
from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import (
    physical_wave_dynamics_operators as wave,
)


def _model():
    model = nn.Linear(5, 3).double()
    model.register_buffer("step", torch.tensor(7))
    model.register_buffer("ephemeral", torch.tensor(-1), persistent=False)
    return model


def _shards(model, count):
    parts = []
    for rank in range(count):
        copy = _model()
        copy.load_state_dict(model.state_dict())
        wrapper = plug.DeepSpeedZeROCompatibleWrapper(copy, num_ranks=count, rank=rank)
        for p in copy.parameters():
            p.grad = p.detach() * 2
        wrapper.reduce_scatter_gradients()
        with patch.object(wrapper, "all_gather_parameters", side_effect=AssertionError):
            parts.append(wrapper.export_partition_checkpoint())
        assert copy.weight.ds_status == "PARTITIONED"
        copy.weight.data.fill_(99)
        copy.step.zero_()
    return parts


@pytest.mark.parametrize("old,new", [(4, 2), (3, 5), (5, 1), (1, 3), (3, 3)])
def test_reshard_and_offline_consolidation(old, new):
    original = _model()
    parts = _shards(original, old)[::-1]
    wrapper_cls = plug.DeepSpeedZeROCompatibleWrapper
    state = wrapper_cls.consolidate_partition_checkpoints_to_full_state_dict(parts)
    _model().load_state_dict(state, strict=True)
    torch.testing.assert_close(state, original.state_dict(), rtol=0, atol=0)
    new_parts = []
    for rank in range(new):
        target = _model()
        target.step.zero_()
        wrapper = wrapper_cls(target, num_ranks=new, rank=rank)
        wrapper.load_partition_checkpoint(parts)
        assert target.step == 7
        for name, p in target.named_parameters():
            assert p.ds_status == ("PARTITIONED" if new > 1 else "AVAILABLE")
            torch.testing.assert_close(p.grad, p.detach() * 2, rtol=0, atol=0)
            assert p.ds_numel == state[name].numel()
        new_parts.append(wrapper.export_partition_checkpoint())
        wrapper.all_gather_parameters()
        torch.testing.assert_close(target.state_dict(), state, rtol=0, atol=0)
    restored = wrapper_cls.consolidate_partition_checkpoints_to_full_state_dict(new_parts)
    torch.testing.assert_close(restored, state, rtol=0, atol=0)


def test_matching_shard_and_reject_invalid_metadata():
    parts = _shards(_model(), 3)
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(_model(), num_ranks=3, rank=1)
    wrapper.load_partition_checkpoint(parts[1])
    torch.testing.assert_close(wrapper.export_partition_checkpoint(), parts[1])
    with pytest.raises(ValueError):
        wrapper.load_partition_checkpoint(parts[0])
    with pytest.raises(ValueError):
        wrapper.load_partition_checkpoint([parts[0], parts[1], parts[1]])
    with pytest.raises(ValueError):
        wrapper.load_partition_checkpoint(parts[:2])
    parts[2]["param_meta"]["bias"]["shard_offset"] += 1
    with pytest.raises(ValueError):
        wrapper.load_partition_checkpoint(parts)
    torch.testing.assert_close(wrapper.export_partition_checkpoint(), parts[1])


@pytest.mark.parametrize("enabled", [False, True])
def test_shutdown_gate_and_analytical_adjoint(enabled):
    layer = wave.UnifiedPhysicalWaveDynamicsLayer(
        wave.PhysicalWaveDynamicsConfig(d_model=8, enable_shutdown_gate=enabled, eps_zpe=0.03)
    )
    model = layer.to_torch()
    assert ("kappa_shut_raw" in dict(model.named_parameters())) == enabled
    x = torch.randn(2, 6, 8, dtype=torch.double, requires_grad=True)
    dy = torch.randn_like(x)
    out, _ = model(x)
    out.backward(dy)
    assert all(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())
    y, diag, ctx = layer.forward_with_context(x.detach().numpy())
    diag.clear()
    dx, grads = layer.backward(dy.numpy(), ctx=ctx)
    np.testing.assert_allclose(y, out.detach().numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(dx, x.grad.numpy(), atol=1e-12, rtol=1e-12)
    if enabled:
        np.testing.assert_allclose(grads["kappa_shut_raw"], model.kappa_shut_raw.grad.numpy(), atol=1e-12)


@pytest.mark.parametrize("factory", [
    lambda: wave.UnifiedPhysicalWaveDynamicsLayer(wave.PhysicalWaveDynamicsConfig(d_model=8)),
    lambda: high.UnifiedHighOrderPhysicsMegakernelLayer(8),
    lambda: adaptive.CheckpointedAdaptiveStormerVerletOp(8),
    lambda: high.DBIRelativisticVerletGaugeOp(8),
    lambda: wave.SchwingerZPEWavePacketOp(8),
])
def test_interleaved_context_stack_and_shape(factory):
    rng = np.random.default_rng(27)
    x1 = rng.normal(size=(2, 6, 8))
    x2 = rng.normal(size=(1, 4, 8))
    model, ref = factory(), factory()
    ref.forward(x1)
    expected, _ = ref.backward(x1)
    model.forward(x1)
    model.forward(x2)
    with pytest.raises(ValueError, match="shape"):
        model.backward(x1)
    model.backward(x2)
    np.testing.assert_array_equal(model.backward(x1)[0], expected)
    *_, ctx = model.forward_with_context(x1.copy())
    for _ in range(12):
        model.forward(x2)
    with pytest.raises(ValueError, match="shape"):
        model.backward(x2, ctx=ctx)
    np.testing.assert_array_equal(model.backward(x1, ctx=ctx)[0], expected)


def test_dbi_equivalence_and_input_validation():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(2, 7, 8))
    params = rng.normal(size=(5, 4))
    expected, first = wave.dbi_gauge_membrane_forward_numpy(x, *params, eps_zpe=0.27)
    grads = wave.dbi_gauge_membrane_backward_numpy(x, first)
    for mod in (wave, high, adaptive):
        out, ctx = mod.dbi_gauge_membrane_forward_numpy(x, *params, eps_zpe=0.27)
        np.testing.assert_array_equal(expected, out)
        for a, b in zip(grads, mod.dbi_gauge_membrane_backward_numpy(x, ctx), strict=True):
            np.testing.assert_array_equal(a, b)
        with pytest.raises(ValueError, match="tau_raw"):
            mod.dbi_gauge_membrane_forward_numpy(x, params[0, :1], *params[1:])
        with pytest.raises(ValueError, match="eps_zpe"):
            mod.dbi_gauge_membrane_forward_numpy(x, *params, eps_zpe=float("nan"))


def test_low_rank_exact_projector_gradient():
    torch.manual_seed(44)
    w = torch.randn(1, 2, 6, 6, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: ring._LowRankBoundary.apply(a, 2), (w,), fast_mode=True)
    zero = torch.zeros_like(w, requires_grad=True)
    ring._LowRankBoundary.apply(zero, 2).sum().backward()
    assert torch.isfinite(zero.grad).all()


def _worker(rank, uri):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, world_size=2, rank=rank,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(4)
        x = torch.randn(2, 10, 12, dtype=torch.double)
        dy = torch.randn_like(x)
        dy[:, :5].zero_()
        ss = slice(rank * 5, (rank + 1) * 5)
        for options, expected in [
            ({"boundary_mode": "full"}, 2*12 + 2*2*6*6),
            ({"boundary_mode": "low_rank", "boundary_rank": 2}, 2*12 + 2*2*2*6*2),
            ({"boundary_mode": "verlet_only"}, 2*12),
            ({"fast_weight_coupling": 0.0}, 2*12),
            ({"fast_weight_update_rate": 0.0}, 2*12),
        ]:
            ref = ring.DistributedSequenceParallelModule(12, 2, 2, **options).double()
            test = ring.DistributedSequenceParallelModule(12, 2, 2, process_group=dist.group.WORLD,
                                                          **options).double()
            whole = x.clone().requires_grad_()
            local = x[:, ss].clone().requires_grad_()
            y_ref = ref(whole)
            y_ref.backward(dy)
            with patch.object(dist, "isend", wraps=dist.isend) as sends:
                out = test(local)
                out.backward(dy[:, ss])
            assert sum(call.args[0].numel() for call in sends.call_args_list) == expected
            torch.testing.assert_close(out, y_ref[:, ss], rtol=0, atol=1e-12)
            torch.testing.assert_close(local.grad, whole.grad[:, ss], rtol=0, atol=1e-12)
            for p, q in zip(test.parameters(), ref.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=1e-12)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="需要 Gloo")
def test_bidirectional_gloo_payload_and_gradients(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_native_paths():
    for mod in (plug, ring, wave, high, adaptive):
        src = Path(mod.__file__).read_text(encoding="utf8")
        assert "tl.atomic_add" not in src
        for fn in ast.walk(ast.parse(src)):
            if isinstance(fn, ast.FunctionDef) and fn.name == "forward":
                assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                               and node.func.attr in {"item", "cpu", "numpy"} for node in ast.walk(fn))


@pytest.mark.skipif(not torch.cuda.is_available() or not plug.HAS_TRITON, reason="需要 CUDA 与 Triton")
def test_repeatable_triton_backward():
    for model in (
        plug.HybridPhysicalMoABlock(12),
        ring.DistributedSequenceParallelModule(12, num_ranks=2),
        wave.UnifiedPhysicalWaveDynamicsModule(wave.PhysicalWaveDynamicsConfig(d_model=12)),
        high.UnifiedHighOrderPhysicsMegakernelModule(12),
        adaptive.AdaptiveDBIGaugeMembraneModule(12),
    ):
        model.cuda()
        x = torch.randn(3, 18, 12, device="cuda", requires_grad=True)
        dy = torch.randn_like(x)

        def run():
            y = model(x)
            return torch.autograd.grad(y[0] if isinstance(y, tuple) else y, (x, *model.parameters()), dy)

        first, second = run(), run()
        for a, b in zip(first, second, strict=True):
            assert torch.isfinite(a).all() and torch.equal(a, b)
