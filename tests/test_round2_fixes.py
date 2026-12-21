"""Regression tests for Round 2 fixes (R05, R06, R07, R08, R10, R11)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import (
    adaptive_checkpointed_adjoint_megakernels as adaptive,
)
from hybrid_moa_vl_operator_suite.baryogenesis_parity_operators import (
    baryogenesis_parity_operators as parity,
)
from hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators import (
    corticospinal_chaotic_operators as cbs,
)
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import (
    distributed_sequence_parallel_adjoint as ring,
)
from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import (
    high_order_pde_ode_megakernels as high,
)
from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import (
    llm_hierarchy_operators as llm,
)
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa
from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import (
    physical_wave_dynamics_operators as wave,
)
from hybrid_moa_vl_operator_suite.quantum_tidal_operators import (
    quantum_tidal_operators as tidal,
)
from hybrid_moa_vl_operator_suite.sleep_subconscious_neuro_operators import (
    sleep_subconscious_neuro_operators as sleep,
)
from hybrid_moa_vl_operator_suite.supermembrane_spacetime_operators import (
    supermembrane_spacetime_operators as membrane,
)
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import (
    vacuum_zpe_fluctuation_operators as zpe,
)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach() - b.detach()).abs().max().item())


def _max_grad_diff(grads_a: tuple[torch.Tensor | None, ...], grads_b: tuple[torch.Tensor | None, ...]) -> float:
    worst = 0.0
    for ga, gb in zip(grads_a, grads_b):
        if ga is None and gb is None:
            continue
        assert ga is not None and gb is not None, "Gradient presence mismatch"
        worst = max(worst, _max_abs(ga, gb))
    return worst


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("splits", [(13,), (1, 1, 5, 10), (10, 10, 17), (1, 36)])
def test_r05_corticospinal_chunked_continuation(device: str, splits: tuple[int, ...]) -> None:
    torch.manual_seed(2026)
    cfg = cbs.DelayedCorticospinalODEConfig(d_model=16)
    model = cbs.DelayedCorticospinalChaoticODEBlock(cfg).double().to(device)
    H = model.history_length()
    assert H == 18
    total_len = sum(splits)
    x = torch.randn(2, total_len, 16, dtype=torch.float64, device=device, requires_grad=True)
    w = torch.randn(2, total_len, 16, dtype=torch.float64, device=device)
    params = list(model.parameters())

    whole_out, whole_state, _ = model(x, return_state=True)
    whole_grads = torch.autograd.grad((whole_out * w).sum(), [x, *params], allow_unused=True)

    # Chunked run carrying full history tuple across arbitrary splits (L=1, L<H, L==H, L>H).
    chunks_out = []
    state = None
    pos = 0
    for seg_len in splits:
        y_i, state, diag = model(x[:, pos : pos + seg_len], state=state, return_state=True)
        assert diag["history_length"] == H
        assert state[0].shape == (2, H, 16)
        chunks_out.append(y_i)
        pos += seg_len
    chunk_out = torch.cat(chunks_out, dim=1)
    chunk_grads = torch.autograd.grad((chunk_out * w).sum(), [x, *params], allow_unused=True)

    assert _max_abs(chunk_out, whole_out) < 1e-12
    for s_c, s_w in zip(state, whole_state):
        assert _max_abs(s_c, s_w) < 1e-12
    assert _max_grad_diff(chunk_grads, whole_grads) < 1e-11


@pytest.mark.parametrize("device", _devices())
def test_r05_corticospinal_history_normalization_and_reset(device: str) -> None:
    torch.manual_seed(77)
    cfg = cbs.DelayedCorticospinalODEConfig(d_model=16)
    model = cbs.DelayedCorticospinalChaoticODEBlock(cfg).double().to(device)
    H = model.history_length()
    x = torch.randn(2, 12, 16, dtype=torch.float64, device=device)

    y_none, st_none, _ = model(x, return_state=True)
    zero_2d = tuple(torch.zeros(2, 16, dtype=torch.float64, device=device) for _ in range(3))
    y_2d, _, _ = model(x, state=zero_2d, return_state=True)
    short_3d = tuple(torch.zeros(2, 3, 16, dtype=torch.float64, device=device) for _ in range(3))
    y_short, _, _ = model(x, state=short_3d, return_state=True)
    long_3d = tuple(torch.zeros(2, H + 4, 16, dtype=torch.float64, device=device) for _ in range(3))
    y_long, st_long, _ = model(x, state=long_3d, return_state=True)
    # Passing state=None resets to a fresh session.
    y_reset, st_reset, _ = model(x, state=None, return_state=True)

    assert _max_abs(y_none, y_2d) < 1e-13
    assert _max_abs(y_none, y_short) < 1e-13
    assert _max_abs(y_none, y_long) < 1e-13
    assert _max_abs(y_none, y_reset) < 1e-13
    assert _max_abs(st_none[0], st_long[0]) < 1e-13
    assert _max_abs(st_none[0], st_reset[0]) < 1e-13


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("splits", [(13, 24), (1, 12, 24), (7, 11, 19)])
def test_r05_chiral_boltzmann_chunked_continuation_with_divergent_rates(
    device: str, splits: tuple[int, ...]
) -> None:
    torch.manual_seed(2026)
    cfg = parity.ChiralBoltzmannConfig(d_model=16)
    model = parity.ChiralBoltzmannBaryogenesisBlock(cfg).double().to(device)
    # Divergent per-channel cooling rates verify clock offset uses tensor dz_rate in-graph.
    with torch.no_grad():
        model.dz_rate_raw.copy_(torch.linspace(-1.0, 1.0, model.n_modes, dtype=torch.float64, device=device))

    total_len = sum(splits)
    x = torch.randn(2, total_len, 16, dtype=torch.float64, device=device, requires_grad=True)
    w = torch.randn(2, total_len, 16, dtype=torch.float64, device=device)
    params = list(model.parameters())

    whole_out, whole_state, whole_diag = model(x, return_state=True)
    assert len(whole_state) == 7
    assert whole_diag["step_offset"] == total_len
    whole_grads = torch.autograd.grad((whole_out * w).sum(), [x, *params], allow_unused=True)

    chunks_out = []
    state = None
    pos = 0
    for seg_len in splits:
        y_i, state, diag = model(x[:, pos : pos + seg_len], state=state, return_state=True)
        assert len(state) == 7
        assert diag["step_offset"] == pos + seg_len
        chunks_out.append(y_i)
        pos += seg_len
    chunk_out = torch.cat(chunks_out, dim=1)
    chunk_grads = torch.autograd.grad((chunk_out * w).sum(), [x, *params], allow_unused=True)

    assert _max_abs(chunk_out, whole_out) < 1e-12
    for s_c, s_w in zip(state[:6], whole_state[:6]):
        assert _max_abs(s_c, s_w) < 1e-12
    assert int(state[6].item()) == total_len
    assert _max_grad_diff(chunk_grads, whole_grads) < 1e-11
    # Verify dz_rate_raw gradient matches precisely.
    dz_idx = 1 + [i for i, p in enumerate(params) if p is model.dz_rate_raw][0]
    assert chunk_grads[dz_idx] is not None and whole_grads[dz_idx] is not None
    assert _max_abs(chunk_grads[dz_idx], whole_grads[dz_idx]) < 1e-11


def test_r06_numpy_snapshot_and_interleaved_contexts() -> None:
    specs = [
        wave.SchwingerZPEWavePacketOp,
        wave.SymplecticDampedHarmonicHamiltonianOp,
        wave.ReactionDiffusionField2DOp,
        wave.DBIGaugeMembraneDampingOp,
        high.StormerVerletSymplecticMegakernelOp,
        high.CrankNicolsonIMEX2DMegakernelOp,
        high.RungeKuttaMidpointZPEWaveOp,
        high.DBIRelativisticVerletGaugeOp,
        adaptive.CheckpointedAdaptiveStormerVerletOp,
        adaptive.AdaptiveCrankNicolsonIMEX2DOp,
        adaptive.AdaptiveEmbeddedRK21ZPEWaveOp,
        adaptive.AdaptiveDBIGaugeMembraneOp,
        ring.DistributedSequenceParallelEngine,
    ]
    rng = np.random.default_rng(20261221)
    a, b, dy = rng.normal(size=(3, 2, 16, 8))

    def _diff(pair_1, pair_2) -> float:
        dx1, g1 = pair_1
        dx2, g2 = pair_2
        assert g1.keys() == g2.keys() and g1
        return float(max(np.max(np.abs(dx1 - dx2)), *(np.max(np.abs(g1[k] - g2[k])) for k in g1)))

    for cls in specs:
        # Reference single calls
        ref_op_a = cls(d_model=8)
        ref_op_a.forward(a.copy())
        ref_a = ref_op_a.backward(dy)

        ref_op_b = cls(d_model=8)
        ref_op_b.forward(b.copy())
        ref_b = ref_op_b.backward(dy)

        # In-place buffer reuse after forward(buf) must have 0.0 backward drift.
        op_reuse = cls(d_model=8)
        buf = a.copy()
        op_reuse.forward(buf)
        buf[...] = b
        got_reuse = op_reuse.backward(dy)
        assert _diff(got_reuse, ref_a) == 0.0, cls.__name__

        # Out-of-order interleaved forward_with_context / backward(dy, ctx=...) must stay exact.
        op_ctx = cls(d_model=8)
        if cls is ring.DistributedSequenceParallelEngine:
            _, bhist_a, ctx_a = op_ctx.forward_with_context(a.copy())
            bhist_a[0].q_bound[...] = 999.0  # mutating returned boundary must not corrupt ctx
            _, _, ctx_b = op_ctx.forward_with_context(b.copy())
        else:
            _, ctx_a = op_ctx.forward_with_context(a.copy())
            _, ctx_b = op_ctx.forward_with_context(b.copy())
        got_a = op_ctx.backward(dy, ctx=ctx_a)
        got_b = op_ctx.backward(dy, ctx=ctx_b)
        assert _diff(got_a, ref_a) == 0.0, cls.__name__
        assert _diff(got_b, ref_b) == 0.0, cls.__name__


@pytest.mark.parametrize("device", _devices())
def test_r07_mask_dtype_cached_slice_and_batched_generate(device: str) -> None:
    torch.manual_seed(123)
    cfg = llm.LLMHierarchyConfig(
        vocab_size=256, dim=32, ffn_dim=64, n_layers=2, n_heads=4, n_kv_heads=2
    )
    model = llm.LLMHierarchyOperator(cfg).double().to(device).eval()

    # 1. Integer 0/1 mask is explicitly rejected.
    ids = torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]], device=device)
    int_mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="attention_mask dtype"):
        model(ids, attention_mask=int_mask)
    with pytest.raises(ValueError, match="attention_mask dtype"):
        model.generate(ids, max_new_tokens=2, greedy=True, attention_mask=int_mask)

    # 2. Full 3D/4D/5D causal mask passed during cached decode matches sliced row.
    seq = torch.tensor([[10, 20, 30, 40, 50]], device=device)
    full_3d = torch.tril(torch.ones(1, 5, 5, dtype=torch.bool, device=device))
    full_4d = full_3d.unsqueeze(1)
    full_5d = full_4d.unsqueeze(2)
    ref_logits, _ = model(seq, attention_mask=full_3d)

    for mask_nd in (full_3d, full_4d, full_5d):
        caches = model.init_kv_cache(1, 8, device)
        _, caches = model(seq[:, :4], caches, attention_mask=mask_nd)
        step_logits, _ = model(seq[:, 4:5], caches, attention_mask=mask_nd)
        assert _max_abs(step_logits, ref_logits[:, 4:5]) < 1e-12

    # 3. 16-row left-padded and right-padded generate() match solo generation token-for-token.
    raw = (REPO_ROOT / "README.md").read_bytes() + (REPO_ROOT / "NOTICE").read_bytes()
    lengths = [3, 5, 7, 11, 13, 17, 19, 23, 27, 31, 35, 39, 43, 47, 55, 64]
    rows = [torch.tensor([b + 1 for b in raw[i * 5 : i * 5 + L]], device=device) for i, L in enumerate(lengths)]
    max_len = max(lengths)
    solo = [model.generate(r.unsqueeze(0), max_new_tokens=4, greedy=True)[0, -4:] for r in rows]

    for side in ("left", "right"):
        batch = torch.zeros((len(rows), max_len), dtype=torch.long, device=device)
        mask = torch.zeros((len(rows), max_len), dtype=torch.bool, device=device)
        for i, r in enumerate(rows):
            L = r.numel()
            if side == "left":
                batch[i, max_len - L :] = r
                mask[i, max_len - L :] = True
            else:
                batch[i, :L] = r
                mask[i, :L] = True
        gen = model.generate(batch, max_new_tokens=4, greedy=True, attention_mask=mask)
        for i in range(len(rows)):
            assert torch.equal(gen[i, -4:], solo[i]), f"{side} row {i} mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlashAttention check")
def test_r08_all_true_bool_mask_keeps_flash_attention() -> None:
    torch.manual_seed(0)
    cfg = llm.LLMHierarchyConfig(
        vocab_size=256, dim=64, ffn_dim=128, n_layers=1, n_heads=4, n_kv_heads=2
    )
    attn = llm.CausalAttentionOp(cfg).to(device="cuda", dtype=torch.float32)
    L = 769
    x = torch.randn(1, L, 64, device="cuda", dtype=torch.float32, requires_grad=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    y_none, _ = attn(x, attention_mask=None)
    y_none.sum().backward()
    mem_none = torch.cuda.max_memory_allocated()

    for mask in (
        torch.ones(1, L, dtype=torch.bool, device="cuda"),
        torch.ones(1, L, L, dtype=torch.bool, device="cuda"),
        torch.ones(1, 1, L, L, dtype=torch.bool, device="cuda"),
        torch.ones(1, 1, 1, L, L, dtype=torch.bool, device="cuda"),
    ):
        x2 = x.detach().clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        y_m, _ = attn(x2, attention_mask=mask)
        y_m.sum().backward()
        mem_m = torch.cuda.max_memory_allocated()
        assert _max_abs(y_m, y_none) < 1e-6
        # Must stay close to FlashAttention peak memory (not 18.6x eager expansion).
        assert mem_m < mem_none * 1.5, (mask.shape, mem_m, mem_none)


def test_r08_moa_max_cache_len_enforced() -> None:
    cfg = moa.MoAOperatorConfig(d_model=32, n_heads=4, sliding_window_size=8, num_sink_tokens=2)
    op = moa.MixtureOfAttentionOp(cfg)
    cache = op.init_kv_cache(batch_size=1, max_cache_len=12)
    x_ok = torch.randn(1, 12, 32)
    _, cache, _ = op(x_ok, kv_cache=cache, return_state=True)
    assert cache["k"].shape[2] == 12
    assert cache["max_cache_len"] == 12
    with pytest.raises(ValueError, match="overflow"):
        op(torch.randn(1, 1, 32), kv_cache=cache, return_state=True)


def test_r10_all_six_rmsnorm_preserve_fp64() -> None:
    torch.manual_seed(321)
    x = torch.randn(2, 17, 32, dtype=torch.float64, requires_grad=True)
    for mod in (tidal, membrane, zpe, sleep, parity, cbs):
        norm = mod.RMSNorm(32).double()
        y = norm(x)
        assert y.dtype == torch.float64
        ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + norm.eps) * norm.weight
        assert _max_abs(y, ref) < 1e-14
        (gx,) = torch.autograd.grad(y.sum(), x)
        (gref,) = torch.autograd.grad(ref.sum(), x)
        assert _max_abs(gx, gref) < 1e-13


def test_tightened_boundary_guards() -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators.cross_modal_semigroup import (
        adapt_continuous_field_to_info_state_np,
    )

    # 1. ChiralBoltzmann rejects float or multi-element step_tensor without truncating clock.
    p_mod = parity.ChiralBoltzmannBaryogenesisBlock(parity.ChiralBoltzmannConfig(d_model=16)).double()
    x_p = torch.randn(2, 4, 16, dtype=torch.float64)
    _, st_p, _ = p_mod(x_p, return_state=True)
    for bad_step in (
        torch.tensor([1.5], dtype=torch.float64),
        torch.tensor([1, 2], dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="step_tensor"):
            p_mod(x_p, state=(*st_p[:6], bad_step))

    # 2. DelayedCorticospinal rejects mismatched compartment shapes or batch/feature dims.
    c_mod = cbs.DelayedCorticospinalChaoticODEBlock(cbs.DelayedCorticospinalODEConfig(d_model=16)).double()
    x_c = torch.randn(2, 4, 16, dtype=torch.float64)
    u = torch.zeros(2, 5, 16, dtype=torch.float64)
    v_short = torch.zeros(2, 4, 16, dtype=torch.float64)
    with pytest.raises(ValueError, match="compartment state shapes"):
        c_mod(x_c, state=(u, v_short, u))
    u_bad_b = torch.zeros(3, 5, 16, dtype=torch.float64)
    with pytest.raises(ValueError, match="batch/feature"):
        c_mod(x_c, state=(u_bad_b, u_bad_b, u_bad_b))

    # 3. Continuous field adapter rejects NaN/Inf just like discrete event adapter.
    basis = np.eye(4, dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        adapt_continuous_field_to_info_state_np(np.array([[1.0, np.nan], [0.0, 0.0]]), basis)

    # 4. Invalid 5D all-True bool mask leading dim is not swallowed as eff_mask=None.
    if torch.cuda.is_available():
        cfg = llm.LLMHierarchyConfig(vocab_size=256, dim=64, ffn_dim=128, n_layers=1, n_heads=4, n_kv_heads=2)
        attn = llm.CausalAttentionOp(cfg).to(device="cuda", dtype=torch.float32)
        x_l = torch.randn(1, 193, 64, device="cuda", dtype=torch.float32)
        bad_5d = torch.ones(2, 1, 1, 193, 193, dtype=torch.bool, device="cuda")
        with pytest.raises(RuntimeError):
            attn(x_l, attention_mask=bad_5d)

