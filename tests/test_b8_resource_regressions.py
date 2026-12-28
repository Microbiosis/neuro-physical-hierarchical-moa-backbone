"""B8 通信估算、检查点、缓存与图归约回归。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import (  # noqa: E402
    adaptive_checkpointed_adjoint_megakernels as adaptive,
)
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import (  # noqa: E402
    distributed_sequence_parallel_adjoint as distributed,
)
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import payload_core as core  # noqa: E402
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import (  # noqa: E402
    quantum_resource_phasing_operators as quantum,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    compositional_synergy_operator as synergy,
)


def test_issue_101_communication_model_uses_fp32_boundary_bytes() -> None:
    rows = distributed.model_million_token_sequence_parallelism(
        total_seq_lengths=(8,),
        num_ranks_list=(2,),
        B=2,
        D=1024,
    )
    boundary_elems = 2 * (2 * 512 + 8 * 128 * 128)
    assert rows[0]["boundary_kb"] == pytest.approx(boundary_elems * 4 / 1024.0)


def test_issue_101_short_sequence_model_has_no_division_by_zero() -> None:
    rows = distributed.model_million_token_sequence_parallelism(
        total_seq_lengths=(1,),
        num_ranks_list=(2,),
    )
    assert all(np.isfinite(value) for value in rows[0].values())


def test_issue_102_checkpoint_can_explicitly_share_input_storage() -> None:
    operator = adaptive.CheckpointedAdaptiveStormerVerletOp(8)
    x = np.random.default_rng(0).normal(size=(2, 8, 8))
    _, ctx = operator.forward_with_context(x, share_input=True)
    assert np.shares_memory(ctx["u"], x)
    assert np.shares_memory(ctx["v"], x)


def test_issue_103_butterfly_matrix_reuses_identity_allocation(monkeypatch) -> None:
    original = np.eye
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(synergy.np, "eye", counted)
    synergy.butterfly_cascade_matrix_np(8, np.zeros((3, 4), dtype=np.float64))
    assert len(calls) == 1


def test_issue_104_cache_overflow_is_checked_before_concat(monkeypatch) -> None:
    config = moa.MoAOperatorConfig(d_model=32, n_heads=4)
    operator = moa.MixtureOfAttentionOp(config)
    cache = operator.init_kv_cache(batch_size=1, max_cache_len=4)
    _, cache, _ = operator(torch.randn(1, 4, 32), kv_cache=cache, return_state=True)

    original = torch.cat
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", counted)
    with pytest.raises(ValueError, match="overflow|max_cache_len"):
        operator(torch.randn(1, 1, 32), kv_cache=cache)
    assert calls == []


def test_issue_106_random_graph_does_not_resum_adjacency_each_edge() -> None:
    original = np.zeros
    sums = []

    class CountedArray(np.ndarray):
        def sum(self, *args, **kwargs):
            sums.append(1)
            return super().sum(*args, **kwargs)

    def zeros(*args, **kwargs):
        return original(*args, **kwargs).view(CountedArray)

    np.zeros = zeros
    try:
        core.random_graph(32, mean_degree=4, seed=0)
    finally:
        np.zeros = original
    assert len(sums) <= 1


def test_issue_100_history_capacity_is_checked_before_allocation(monkeypatch) -> None:
    module = distributed.DistributedSequenceParallelModule(
        d_model=32,
        num_ranks=1,
        num_groups=2,
        max_history_bytes=1024,
    )

    def unexpected_integrate(*args, **kwargs):
        raise AssertionError("history allocation path must not run")

    monkeypatch.setattr(distributed, "integrate_local_chunk_forward_numpy", unexpected_integrate)
    with pytest.raises(ValueError, match="history|max_history_bytes"):
        module(torch.randn(1, 8, 32))


def test_issue_105_chunked_attention_matches_dense_output_and_gradients() -> None:
    torch.manual_seed(105)
    dense = quantum.QuantumResourcePhasingOp(
        quantum.QuantumResourcePhasingConfig(
            d_model=16,
            n_heads=4,
            mixing_mode="causal",
            attention_chunk_size=16,
        )
    ).double()
    chunked = quantum.QuantumResourcePhasingOp(
        quantum.QuantumResourcePhasingConfig(
            d_model=16,
            n_heads=4,
            mixing_mode="causal",
            attention_chunk_size=3,
        )
    ).double()
    chunked.load_state_dict(dense.state_dict())

    x_dense = torch.randn(2, 8, 16, dtype=torch.float64, requires_grad=True)
    x_chunked = x_dense.detach().clone().requires_grad_(True)
    out_dense, diag_dense = dense(x_dense)
    out_chunked, diag_chunked = chunked(x_chunked)

    torch.testing.assert_close(out_chunked, out_dense, rtol=1e-10, atol=1e-10)
    assert diag_chunked["mean_pair_attention_entropy"] == pytest.approx(
        diag_dense["mean_pair_attention_entropy"], rel=1e-10, abs=1e-10
    )

    out_dense.square().mean().backward()
    out_chunked.square().mean().backward()
    torch.testing.assert_close(x_chunked.grad, x_dense.grad, rtol=1e-9, atol=1e-9)
    for (name_dense, param_dense), (name_chunked, param_chunked) in zip(
        dense.named_parameters(), chunked.named_parameters()
    ):
        assert name_dense == name_chunked
        if param_dense.grad is None or param_chunked.grad is None:
            assert param_dense.grad is param_chunked.grad
        else:
            torch.testing.assert_close(param_chunked.grad, param_dense.grad, rtol=1e-9, atol=1e-9)


def test_issue_105_chunked_attention_does_not_save_full_score_matrix() -> None:
    config = quantum.QuantumResourcePhasingConfig(
        d_model=16,
        n_heads=4,
        mixing_mode="full",
        attention_chunk_size=3,
    )
    model = quantum.QuantumResourcePhasingOp(config).double()
    x = torch.randn(2, 8, 16, dtype=torch.float64, requires_grad=True)
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        model(x)

    assert not any(
        tensor.ndim == 4 and tensor.shape[-2:] == (8, 8)
        for tensor in saved
    )
