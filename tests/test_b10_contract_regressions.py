"""B10 行为契约回归：明确支持范围，避免把合法行为误判为缺陷。"""

from __future__ import annotations

from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (  # noqa: E402
    cpu_gpu_self_bootstrapping_operators as boot,
)
from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import (  # noqa: E402
    deepspeed_megatron_physics_plugin as plugin,
)
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import (  # noqa: E402
    distributed_sequence_parallel_adjoint as ring,
)
from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import (  # noqa: E402
    high_order_pde_ode_megakernels as high_order,
)
from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import (  # noqa: E402
    llm_hierarchy_operators as llm,
)
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa  # noqa: E402
from hybrid_moa_vl_operator_suite.moa_triton_kernels import (  # noqa: E402
    moa_triton_kernels as kernels,
)
from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import (  # noqa: E402
    physical_wave_dynamics_operators as physical,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (  # noqa: E402
    compositional_synergy_operator as synergy,
    schrodinger_wpdu_operators as wpdu,
)


def test_issue_010_zero_shard_state_is_not_a_full_checkpoint() -> None:
    block = plugin.HybridPhysicalMoABlock(8, seed=101).double()
    wrapper = plugin.DeepSpeedZeROCompatibleWrapper(
        block, zero_stage=3, num_ranks=2, rank=0
    )
    wrapper.partition_parameters_across_ranks()
    shard_state = block.state_dict()
    full = plugin.HybridPhysicalMoABlock(8, seed=101).double()
    with pytest.raises(RuntimeError, match="size|shape|missing|unexpected"):
        full.load_state_dict(shard_state)

    wrapper.all_gather_parameters()
    full.load_state_dict(block.state_dict())
    for name, value in full.state_dict().items():
        torch.testing.assert_close(value, block.state_dict()[name])


def test_issue_011_ordinary_forward_is_local(monkeypatch) -> None:
    block = plugin.HybridPhysicalMoABlock(8, seed=101).double()
    parallel = plugin.MegatronSequenceParallelPlugin(block, num_sp_ranks=2)

    def unexpected_distributed(*_args, **_kwargs):
        raise AssertionError("ordinary forward entered the distributed autograd path")

    monkeypatch.setattr(plugin._DistributedSequenceParallelAutogradFn, "apply", unexpected_distributed)
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    torch.testing.assert_close(parallel.forward(x), block.forward(x))


def test_issue_026_physical_wrapper_returns_snapshot_modules() -> None:
    layer = physical.UnifiedPhysicalWaveDynamicsLayer(physical.PhysicalWaveDynamicsConfig(d_model=8))
    module = layer.to_torch(dtype=torch.float64)
    x = torch.randn(1, 2, 8, dtype=torch.float64)
    before = module(x)[0]
    with torch.no_grad():
        module.zpe_tunnel_gate.add_(1.0)
    changed = module(x)[0]
    fresh = layer.to_torch(dtype=torch.float64)(x)[0]
    assert not torch.allclose(before, changed)
    torch.testing.assert_close(fresh, layer.forward(x)[0])


def test_issue_026_high_order_wrapper_returns_snapshot_modules() -> None:
    layer = high_order.UnifiedHighOrderPhysicsMegakernelLayer(8)
    module = layer.to_torch(dtype=torch.float64)
    x = torch.randn(1, 2, 8, dtype=torch.float64)
    before = module(x)[0]
    with torch.no_grad():
        module.gate_verlet.add_(1.0)
    changed = module(x)[0]
    fresh = layer.to_torch(dtype=torch.float64)(x)[0]
    assert not torch.allclose(before, changed)
    torch.testing.assert_close(fresh, layer.forward(x)[0])


def test_issue_026_ring_engine_returns_snapshot_modules() -> None:
    engine = ring.DistributedSequenceParallelEngine(d_model=8, num_ranks=1, num_groups=2)
    module = engine.to_torch(dtype=torch.float64)
    x = torch.randn(1, 4, 8, dtype=torch.float64)
    before = module(x)
    with torch.no_grad():
        module.omega_raw.add_(1.0)
    changed = module(x)
    fresh = engine.to_torch(dtype=torch.float64)(x)
    assert not torch.allclose(before, changed)
    torch.testing.assert_close(fresh, engine.forward(x)[0])


def test_issue_032_tied_embeddings_share_one_parameter() -> None:
    cfg = llm.LLMHierarchyConfig(
        dim=8,
        n_heads=2,
        n_kv_heads=1,
        n_layers=1,
        ffn_dim=16,
        vocab_size=11,
        tie_embeddings=True,
    )
    model = llm.LLMHierarchyOperator(cfg).double()
    assert model.head.weight is model.embedding.weight
    ids = torch.tensor([[1, 2, 3]])
    model(ids)[0].square().mean().backward()
    assert model.head.weight.grad is model.embedding.weight.grad
    assert model.embedding.weight.grad is not None


def test_issue_034_rope_frequency_is_structural_not_trainable() -> None:
    cfg = llm.LLMHierarchyConfig(dim=8, n_heads=2, n_kv_heads=1, n_layers=1, ffn_dim=16, vocab_size=11)
    inv = llm._inv_freq_torch(cfg, torch.float64, torch.device("cpu"))
    assert not inv.requires_grad
    changed = llm._inv_freq_torch(replace(cfg, rope_base=100.0), torch.float64, torch.device("cpu"))
    assert not torch.allclose(inv, changed)

    positional = llm.RMSNormPositionOp(cfg, positional=True).double()
    x = torch.randn(1, 3, cfg.dim, dtype=torch.float64)
    positional(x).sum().backward()
    assert positional.omega.grad is not None


def test_issue_040_disabled_halting_gate_is_intentionally_unused() -> None:
    cfg = moa.MoAOperatorConfig(
        d_model=8,
        n_heads=2,
        d_ffn=16,
        num_proposers=4,
        num_refinement_steps=2,
        enable_adaptive_halting=False,
    )
    model = moa.HeterogeneousProposerOp(cfg).double()
    x = torch.randn(1, 4, 8, dtype=torch.float64)
    model(x).sum().backward()
    assert model.halting_gate.weight.grad is None
    assert model.halting_gate.bias.grad is None
    assert model.fused_in_proj.weight.grad is not None
    assert all(projection.weight.grad is not None for projection in model.refinement_projs)


@pytest.mark.skipif(not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="需要 CUDA/Triton")
def test_issue_042_raw_triton_launchers_require_explicit_backward() -> None:
    device = torch.device("cuda")
    proposals = torch.randn(1, 2, 1, 8, device=device, requires_grad=True)
    gamma = torch.ones(8, device=device)
    scale = torch.ones(2, 8, device=device)
    indices = torch.tensor([[[0]]], device=device, dtype=torch.long)
    weights = torch.ones(1, 1, 1, device=device)
    sparse = kernels.launch_persistent_moa_megakernel_triton(
        proposals, gamma, scale, indices, weights
    )
    assert not sparse.requires_grad
    with pytest.raises(RuntimeError):
        sparse.sum().backward()

    vis = torch.randn(1, 1, 8, device=device, requires_grad=True)
    txt = torch.randn(1, 1, 8, device=device, requires_grad=True)
    align = torch.randn(1, 1, 8, device=device)
    alpha_vis = torch.ones(8, device=device)
    alpha_txt = torch.ones(8, device=device)
    beta = torch.ones(8, device=device)
    fused = kernels.launch_fused_cross_modal_vl_bilinear_triton(
        vis, txt, align, alpha_vis, alpha_txt, beta
    )
    assert not fused.requires_grad
    with pytest.raises(RuntimeError):
        fused.sum().backward()


def test_issue_044_source_identity_alone_is_not_bootstrap_proof() -> None:
    assert not boot._bootstrap_verified({"source_fixed_point_match": True})
    assert boot._bootstrap_verified(
        {
            "is_native_binary": True,
            "binary_fixed_point_match": True,
            "stage1_to_stage2_bwd_diff": 0.0,
            "stage0_to_stage2_bwd_diff": 0.0,
        }
    )


def test_issue_057_world_model_inactive_parameters_match_layout_contract() -> None:
    cfg = wpdu.WorldModelConfig(
        img_size=6,
        patch_size=2,
        d_model=4,
        n_layers=2,
        vocab_size=7,
        codebook_size=8,
        d_codebook=3,
    )
    model = wpdu.MultimodalSchrodingerWorldModel(cfg).double()
    image = torch.randn(2, 3, 6, 6, dtype=torch.float64)
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = model(image, ids)
    loss = (
        out.next_img.square().mean()
        + out.logits.square().mean()
        + cfg.lambda_vq * out.vq_loss
        + cfg.lambda_duality * out.duality_loss
    )
    loss.backward()

    assert model.layers[0].vis_block.state_carry_gate.grad is None
    assert model.layers[0].txt_block.state_carry_gate.grad is None
    assert model.layers[1].vis_block.state_carry_gate.grad is not None
    assert model.layers[1].txt_block.state_carry_gate.grad is not None
    assert model.layers[0].txt_block.schrodinger.raw_mass_y.grad is None
    assert model.layers[1].txt_block.schrodinger.raw_mass_y.grad is None
    assert model.layers[0].vis_block.schrodinger.raw_mass_y.grad is not None
    assert model.layers[1].vis_block.schrodinger.raw_mass_y.grad is not None


def test_issue_059_default_stack_uses_one_advancing_rng(monkeypatch) -> None:
    rng = np.random.default_rng(59)
    seq_len, dim, rank, kraus_rank = 2, 4, 1, 2
    cfg = synergy.CompositionalSynergyConfig(
        embed_dim=dim,
        low_rank=rank,
        dt=0.2,
        kraus_rank=kraus_rank,
        dissipation_mode="mcwf",
    )
    psi = rng.normal(size=(seq_len, dim)) + 1j * rng.normal(size=(seq_len, dim))
    params = [
        {
            "k_kinetic": rng.uniform(0.1, 1.0, size=(seq_len, dim)),
            "v_potential": rng.uniform(-0.5, 0.5, size=(seq_len, dim)),
            "q_raw": rng.normal(size=(dim, rank)) + 1j * rng.normal(size=(dim, rank)),
            "m_raw": rng.normal(size=(rank, rank)) + 1j * rng.normal(size=(rank, rank)),
            "b3_logits": rng.normal(size=6),
            "butterfly_logits": rng.normal(size=(2, dim // 2)),
            "kraus_raw": (
                rng.normal(size=(kraus_rank, dim, dim))
                + 1j * rng.normal(size=(kraus_rank, dim, dim))
            ),
        }
        for _ in range(2)
    ]
    draws = []
    original = synergy.mcwf_single_step_np

    def recorded(psi_value, kraus_ops, generator):
        draws.append(float(generator.random()))
        return original(psi_value, kraus_ops, generator)

    monkeypatch.setattr(synergy, "mcwf_single_step_np", recorded)
    synergy.compositional_synergy_stack_np(psi, params, cfg)
    assert len(draws) == 2 * seq_len
    assert not np.allclose(draws[:seq_len], draws[seq_len:])


def test_issue_060_zero_mean_wave_has_zero_density_trace() -> None:
    cfg = synergy.CompositionalSynergyConfig(
        embed_dim=2,
        low_rank=1,
        kraus_rank=2,
        dissipation_mode="stinespring",
    )
    block = synergy.CompositionalSynergyBlock(cfg).double()
    antiphase = torch.tensor([[2.0 + 0.0j, 0.0], [-2.0 + 0.0j, 0.0]], dtype=torch.complex128)
    wave, density = block._open_channel(antiphase)
    torch.testing.assert_close(wave, antiphase)
    assert float((antiphase.abs() ** 2).sum()) == pytest.approx(8.0)
    assert float(density.diagonal().real.sum()) == pytest.approx(0.0)

    in_phase = torch.tensor([[2.0 + 0.0j, 0.0], [2.0 + 0.0j, 0.0]], dtype=torch.complex128)
    _, density = block._open_channel(in_phase)
    assert float(density.diagonal().real.sum()) == pytest.approx(1.0)


def test_issue_061_stinespring_gate_changes_probability_not_branch_output() -> None:
    torch.manual_seed(61)
    low = synergy.CompositionalSynergyBlock(
        synergy.CompositionalSynergyConfig(
            embed_dim=4,
            low_rank=1,
            kraus_rank=2,
            dissipation_mode="stinespring",
            mollifier_beta=1.0,
        )
    ).double()
    high = synergy.CompositionalSynergyBlock(
        synergy.CompositionalSynergyConfig(
            embed_dim=4,
            low_rank=1,
            kraus_rank=2,
            dissipation_mode="stinespring",
            mollifier_beta=100.0,
        )
    ).double()
    high.load_state_dict(low.state_dict())
    x = torch.randn(2, 4, dtype=torch.complex128)
    out_low = low(x)
    out_high = high(x)
    torch.testing.assert_close(out_high.output, out_low.output, rtol=1e-14, atol=1e-14)
    assert not torch.allclose(out_high.gate_prob, out_low.gate_prob)
