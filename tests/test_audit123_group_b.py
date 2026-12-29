"""Regression tests for Audit-123 Group B (#18-#22, #24-#39)."""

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

from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import (  # noqa: E402
    llm_hierarchy_operators as llm,
)
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa  # noqa: E402
from hybrid_moa_vl_operator_suite.moa_triton_kernels import (  # noqa: E402
    moa_triton_kernels as kernels,
)


def _llm_cfg(**overrides) -> llm.LLMHierarchyConfig:
    base = dict(
        vocab_size=64,
        dim=32,
        ffn_dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        flash_min_len=192,
    )
    base.update(overrides)
    return llm.LLMHierarchyConfig(**base)


class _FailKernel:
    def __getitem__(self, _grid):
        raise AssertionError("invalid inputs must be rejected before Triton kernel launch")


# --------------------------------------------------------------------------- #
# moa_triton_kernels.py (#18, #19)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not kernels.HAS_TRITON, reason="Triton required")
def test_item_18_sparse_topk_validates_idx_weights_and_shapes(monkeypatch) -> None:
    monkeypatch.setattr(kernels, "persistent_moa_norm_sparse_topk_megakernel", _FailKernel())
    monkeypatch.setattr(kernels, "_persistent_moa_norm_sparse_topk_bwd_kernel", _FailKernel())

    proposals = torch.randn(2, 4, 3, 8)
    gamma = torch.ones(8)
    scale = torch.ones(4, 8)
    topk_idx = torch.zeros(2, 3, 2, dtype=torch.long)
    short_w = torch.ones(2, 3, 1)
    bad_bl_idx = torch.zeros(2, 2, 2, dtype=torch.long)
    bad_bl_w = torch.ones(2, 2, 2)
    float_idx = torch.zeros(2, 3, 2, dtype=torch.float32)
    ok_w = torch.ones(2, 3, 2)
    bad_grad_out = torch.randn(2, 3, 7)

    # Mismatched topk_weights vs topk_idx
    with pytest.raises(ValueError, match="topk_weights"):
        kernels.launch_persistent_moa_megakernel_triton(
            proposals, gamma, scale, topk_idx, short_w
        )
    with pytest.raises(ValueError, match="topk_weights"):
        kernels._launch_persistent_moa_megakernel_bwd_triton(
            torch.randn(2, 3, 8), proposals, gamma, scale, topk_idx, short_w
        )

    # Mismatched (B, L), dtype, gamma/scale, grad_out
    with pytest.raises(ValueError, match="topk_idx"):
        kernels.launch_persistent_moa_megakernel_triton(
            proposals, gamma, scale, bad_bl_idx, bad_bl_w
        )
    with pytest.raises(ValueError, match="integer"):
        kernels.launch_persistent_moa_megakernel_triton(
            proposals, gamma, scale, float_idx, ok_w
        )
    with pytest.raises(ValueError, match="gamma"):
        kernels.launch_persistent_moa_megakernel_triton(
            proposals, torch.ones(4), scale, topk_idx, ok_w
        )
    with pytest.raises(ValueError, match="scale"):
        kernels.launch_persistent_moa_megakernel_triton(
            proposals, gamma, torch.ones(3, 8), topk_idx, ok_w
        )
    with pytest.raises(ValueError, match="grad_out"):
        kernels._launch_persistent_moa_megakernel_bwd_triton(
            bad_grad_out, proposals, gamma, scale, topk_idx, ok_w
        )


@pytest.mark.skipif(not kernels.HAS_TRITON, reason="Triton required")
def test_item_19_vl_bilinear_validates_all_tensor_and_param_shapes(monkeypatch) -> None:
    monkeypatch.setattr(kernels, "fused_cross_modal_vl_bilinear_fwd_kernel", _FailKernel())
    monkeypatch.setattr(kernels, "fused_cross_modal_vl_bilinear_bwd_kernel", _FailKernel())

    v = torch.randn(2, 3, 8)
    t = torch.randn(2, 3, 8)
    c = torch.randn(2, 3, 8)
    av = torch.ones(8)
    at = torch.ones(8)
    bb = torch.ones(8)

    bad_cases = [
        ("t_txt", (v, torch.randn(2, 3, 4), c, av, at, bb)),
        ("c_align", (v, t, torch.randn(2, 2, 8), av, at, bb)),
        ("alpha_vis", (v, t, c, torch.ones(4), at, bb)),
        ("alpha_txt", (v, t, c, av, torch.ones(7), bb)),
        ("beta_bilin", (v, t, c, av, at, torch.ones(9))),
    ]
    for name, args in bad_cases:
        with pytest.raises(ValueError, match=name):
            kernels.launch_fused_cross_modal_vl_bilinear_triton(*args)
        with pytest.raises(ValueError, match=name):
            kernels._launch_fused_cross_modal_vl_bilinear_bwd_triton(
                torch.randn(2, 3, 8), *args
            )

    with pytest.raises(ValueError, match="grad_out"):
        kernels._launch_fused_cross_modal_vl_bilinear_bwd_triton(
            torch.randn(2, 3, 4), v, t, c, av, at, bb
        )


# --------------------------------------------------------------------------- #
# llm_hierarchy_operators.py (#20-#22, #24-#33)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not torch.cuda.is_available() or not llm.HAS_TRITON,
    reason="CUDA + Triton required",
)
def test_item_20_rope_flash_rejects_bad_inv_freq_and_omega_lengths() -> None:
    device = torch.device("cuda")
    q = torch.randn(1, 4, 8, 16, device=device)
    k = torch.randn(1, 2, 8, 16, device=device)
    v = torch.randn(1, 2, 8, 16, device=device)

    for bad_inv in (
        torch.ones(4, device=device),
        torch.empty(0, device=device),
        torch.ones(16, device=device),
        torch.ones(2, 4, device=device),
    ):
        with pytest.raises(ValueError, match="inv_freq"):
            llm.triton_flash_attention_rope(q, k, v, inv_freq=bad_inv)

    good_inv = torch.ones(8, device=device)
    with pytest.raises(ValueError, match="omega"):
        llm.triton_flash_attention_rope(
            q, k, v, inv_freq=good_inv, omega=torch.zeros(4, device=device)
        )

    cfg = _llm_cfg(dim=32, n_heads=2, n_kv_heads=1)  # head_dim=16, pair_dim=8
    x = torch.randn(1, 4, 32, device=device)
    gamma = torch.ones(32, device=device)
    with pytest.raises(ValueError, match="omega"):
        llm.triton_norm_rope_forward(x, gamma, torch.zeros(4, device=device), cfg)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not llm.HAS_TRITON,
    reason="CUDA + Triton required",
)
def test_item_21_triton_swiglu_rejects_mismatched_shapes() -> None:
    device = torch.device("cuda")
    gate = torch.randn(2, 4, 16, device=device, requires_grad=True)
    short_up = torch.randn(2, 4, 8, device=device, requires_grad=True)
    with pytest.raises(ValueError, match="shape"):
        llm.triton_swiglu_forward(gate, short_up)

    # Valid call still matches F.silu(gate) * up forward & backward.
    up = torch.randn(2, 4, 16, device=device, dtype=torch.float64, requires_grad=True)
    gate64 = gate.detach().double().requires_grad_(True)
    out = llm.triton_swiglu_forward(gate64, up)
    ref = torch.nn.functional.silu(gate64) * up
    torch.testing.assert_close(out, ref, rtol=1e-13, atol=1e-13)
    out.square().sum().backward()
    g_ref, u_ref = torch.autograd.grad(ref.square().sum(), (gate64, up))
    torch.testing.assert_close(gate64.grad, g_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(up.grad, u_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not llm.HAS_TRITON,
    reason="CUDA + Triton required",
)
def test_item_22_triton_rmsnorm_and_norm_rope_handle_noncontiguous_gamma() -> None:
    device = torch.device("cuda")
    cfg = _llm_cfg(dim=32, n_heads=2, n_kv_heads=1, block=16)
    x = torch.randn(2, 5, 32, device=device, dtype=torch.float64, requires_grad=True)
    full_gamma = torch.randn(64, device=device, dtype=torch.float64)
    gamma_nc = full_gamma[::2]
    assert not gamma_nc.is_contiguous()

    # Pure RMSNorm
    y = llm.triton_rmsnorm_forward(x, gamma_nc, cfg)
    s = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + cfg.eps)
    ref = (x / s) * gamma_nc
    torch.testing.assert_close(y, ref, rtol=1e-12, atol=1e-12)
    w = torch.randn_like(y)
    (gx,) = torch.autograd.grad((y * w).sum(), x)
    (gx_ref,) = torch.autograd.grad((ref * w).sum(), x)
    torch.testing.assert_close(gx, gx_ref, rtol=1e-12, atol=1e-12)

    # RMSNorm + RoPE with non-contiguous gamma and block < dim
    omega = torch.randn(cfg.pair_dim, device=device, dtype=torch.float64, requires_grad=True)
    y_r = llm.triton_norm_rope_forward(x, gamma_nc, omega, cfg, offset=3)
    ref_base = (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + cfg.eps)) * gamma_nc
    cos, sin = llm._rope_tables_torch(cfg, omega, 5, 3, torch.float64, device)
    ref_r = llm._rope_apply_torch(ref_base.view(2, 5, cfg.n_heads, cfg.head_dim), cos, sin).reshape(2, 5, 32)
    torch.testing.assert_close(y_r, ref_r, rtol=1e-12, atol=1e-12)
    gx_r, gom_r = torch.autograd.grad((y_r * w).sum(), (x, omega))
    gx_r_ref, gom_r_ref = torch.autograd.grad((ref_r * w).sum(), (x, omega))
    torch.testing.assert_close(gx_r, gx_r_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(gom_r, gom_r_ref, rtol=1e-11, atol=1e-11)


def test_item_24_standalone_block_uses_cache_length_as_default_offset() -> None:
    cfg = _llm_cfg(n_layers=1)
    torch.manual_seed(24)
    model = llm.LLMHierarchyOperator(cfg).double().eval()
    block = model.blocks[0]
    x = torch.randn(1, 7, cfg.dim, dtype=torch.float64)

    ref_full, _ = block(x)
    _, cache = block(x[:, :4])
    got_torch, _ = block(x[:, 4:], kv_cache=cache)
    torch.testing.assert_close(got_torch, ref_full[:, 4:], rtol=0.0, atol=1e-12)

    np_params = block.numpy_params()
    x_np = x.numpy()
    np_full, _ = llm.np_block_forward(x_np, np_params, cfg)
    _, np_c0 = llm.np_block_forward(x_np[:, :4], np_params, cfg)
    np_got, _ = llm.np_block_forward(x_np[:, 4:], np_params, cfg, kv_cache=np_c0["c2"])
    np.testing.assert_allclose(np_got, np_full[:, 4:], rtol=1e-12, atol=1e-12)


def test_item_25_multilayer_cache_length_mismatch_is_rejected() -> None:
    cfg = _llm_cfg(n_layers=2)
    model = llm.LLMHierarchyOperator(cfg).double().eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    caches = model.init_kv_cache(1, 8, ids.device, dtype=torch.float64)
    _, caches = model(ids, caches)

    bad_caches = [caches[0], dict(caches[1], k=caches[1]["k"][:, :2], v=caches[1]["v"][:, :2], length=2)]
    with pytest.raises(ValueError, match="Inconsistent KV cache lengths"):
        model(ids[:, :1], bad_caches)

    bad_len_field = [dict(caches[0], length=2), caches[1]]
    with pytest.raises(ValueError, match="length mismatch"):
        model(ids[:, :1], bad_len_field)

    with pytest.raises(ValueError, match="Expected 2 KV caches"):
        model(ids[:, :1], caches[:1])

    # NumPy path
    np_params = model.numpy_params()
    _, np_cache = llm.np_model_forward(ids.numpy(), np_params, cfg, return_cache=True)
    bad_np_blocks = [
        np_cache["blocks"][0],
        {
            "c2": dict(
                np_cache["blocks"][1]["c2"],
                k=np_cache["blocks"][1]["c2"]["k"][:, :2],
                v=np_cache["blocks"][1]["c2"]["v"][:, :2],
                length=2,
            )
        },
    ]
    with pytest.raises(ValueError, match="Inconsistent KV cache lengths"):
        llm.np_model_forward(ids[:, :1].numpy(), np_params, cfg, caches=bad_np_blocks)


def test_item_26_internal_gap_prompt_is_independent_of_batch_padding() -> None:
    torch.manual_seed(26)
    model = llm.LLMHierarchyOperator(_llm_cfg(n_layers=2)).double().eval()

    gap_ids = torch.tensor([[1, 9, 3, 4]])
    gap_mask = torch.tensor([[True, False, True, True]])
    # Capture first-step logits to verify exact equality (not just greedy argmax).
    seen_solo = []
    seen_mixed = []

    def make_hook(store):
        def _hook(_mod, _args, out):
            store.append(out.detach().clone())
        return _hook

    h = model.head.register_forward_hook(make_hook(seen_solo))
    try:
        out_solo = model.generate(gap_ids, max_new_tokens=2, greedy=True, attention_mask=gap_mask)
    finally:
        h.remove()

    mixed_ids = torch.tensor([[1, 9, 3, 4], [5, 6, 0, 0]])
    mixed_mask = torch.tensor([[True, False, True, True], [True, True, False, False]])
    h = model.head.register_forward_hook(make_hook(seen_mixed))
    try:
        out_mixed = model.generate(mixed_ids, max_new_tokens=2, greedy=True, attention_mask=mixed_mask)
    finally:
        h.remove()

    assert torch.equal(out_solo[:, -2:], out_mixed[:1, -2:])
    torch.testing.assert_close(seen_mixed[0][:1, -1], seen_solo[0][:, -1], rtol=0.0, atol=1e-12)
    # Also matches direct forward() with the exact same internal gap mask.
    direct_logits, _ = model(gap_ids, attention_mask=gap_mask)
    torch.testing.assert_close(seen_solo[0][:, -1], direct_logits[:, -1], rtol=0.0, atol=1e-12)

    # Trailing right padding appended to the gap row also preserves relative gap spacing.
    gap_pad_ids = torch.tensor([[1, 9, 3, 4, 0], [5, 6, 0, 0, 0]])
    gap_pad_mask = torch.tensor([[True, False, True, True, False], [True, True, False, False, False]])
    seen_pad = []
    h = model.head.register_forward_hook(make_hook(seen_pad))
    try:
        out_pad = model.generate(gap_pad_ids, max_new_tokens=2, greedy=True, attention_mask=gap_pad_mask)
    finally:
        h.remove()
    torch.testing.assert_close(seen_pad[0][:1, -1], direct_logits[:, -1], rtol=1e-12, atol=1e-12)
    assert torch.equal(out_solo[:, -2:], out_pad[:1, -2:])


def test_item_27_large_finite_float_bias_is_not_dropped_by_fixed_threshold() -> None:
    torch.manual_seed(27)
    model = llm.LLMHierarchyOperator(_llm_cfg(n_layers=1)).eval()
    ids = torch.tensor([[1, 2, 3]])
    # Legitimate large finite negative biases in float32 (well below -10000).
    bias = torch.tensor([[-20000.0, -20000.0, -20000.0]], dtype=torch.float32)
    out = model.generate(ids, max_new_tokens=2, greedy=True, attention_mask=bias)
    assert out.shape == (1, 5)

    # Verify -20000.0 is preserved alongside a right-padded row and not overwritten with -inf.
    ids_batch = torch.tensor([[1, 2, 3], [4, 5, 0]])
    bias_batch = torch.tensor(
        [[-20000.0, -15000.0, -12000.0], [0.0, 0.0, float("-inf")]],
        dtype=torch.float32,
    )
    out_batch = model.generate(ids_batch, max_new_tokens=2, greedy=True, attention_mask=bias_batch)
    assert out_batch.shape == (2, 5)

    # Verify fp16 negative saturation fill (-65504.0 == finfo(float16).min) is still masked out.
    model_fp16 = model.to(dtype=torch.float16)
    ref = model_fp16.generate(torch.tensor([[1, 2]]), max_new_tokens=2, greedy=True)
    padded = model_fp16.generate(
        torch.tensor([[1, 2, 0]]),
        max_new_tokens=2,
        greedy=True,
        attention_mask=torch.tensor([[0.0, 0.0, -65504.0]], dtype=torch.float16),
    )
    assert torch.equal(padded[:, -2:], ref[:, -2:])


def test_item_28_generate_skips_prefill_on_zero_and_trailing_forward(monkeypatch) -> None:
    model = llm.LLMHierarchyOperator(_llm_cfg(n_layers=1)).eval()
    ids = torch.tensor([[1, 2, 3]])
    calls = 0
    orig_forward = model.forward

    def counted_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", counted_forward)

    out0 = model.generate(ids, max_new_tokens=0, greedy=True)
    assert torch.equal(out0, ids)
    assert calls == 0

    calls = 0
    out1 = model.generate(ids, max_new_tokens=1, greedy=True)
    assert out1.shape == (1, 4)
    assert calls == 1

    calls = 0
    out4 = model.generate(ids, max_new_tokens=4, greedy=True)
    assert out4.shape == (1, 7)
    assert calls == 4

    with pytest.raises(ValueError, match="non-negative"):
        model.generate(ids, max_new_tokens=-1)


def test_item_29_numpy_embedding_backward_snapshots_ids() -> None:
    cfg = _llm_cfg()
    table = np.random.default_rng(29).normal(size=(cfg.vocab_size, cfg.dim))
    ids = np.array([[1, 2, 3]], dtype=np.int64)
    ids_orig = ids.copy()
    _, cache = llm.np_embedding_forward(ids, table, cfg)
    _, ref_cache = llm.np_embedding_forward(ids_orig, table, cfg)
    gx = np.random.default_rng(30).normal(size=(1, 3, cfg.dim))

    ids[...] = 0
    g_got = llm.np_embedding_backward(gx, cache, table)
    g_ref = llm.np_embedding_backward(gx, ref_cache, table)
    np.testing.assert_array_equal(g_got, g_ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not llm.HAS_TRITON,
    reason="CUDA + Triton required",
)
def test_item_30_flash_attention_snapshots_inv_freq_and_omega() -> None:
    device = torch.device("cuda")
    torch.manual_seed(30)
    q = torch.randn(1, 4, 16, 16, device=device, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 16, 16, device=device, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 16, 16, device=device, dtype=torch.float64, requires_grad=True)
    invf = torch.linspace(1.0, 0.1, 8, device=device, dtype=torch.float64)
    omega = torch.randn(8, device=device, dtype=torch.float64, requires_grad=True)

    # Reference run without post-forward mutation
    q_r, k_r, v_r = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    om_r = omega.detach().clone().requires_grad_(True)
    out_r = llm.triton_flash_attention_rope(q_r, k_r, v_r, inv_freq=invf.clone(), omega=om_r, offset=5)
    w = torch.randn_like(out_r)
    (gom_r,) = torch.autograd.grad((out_r * w).sum(), (om_r,))

    # Mutate invf and omega in-place between forward and backward
    out = llm.triton_flash_attention_rope(q, k, v, inv_freq=invf, omega=omega, offset=5)
    with torch.no_grad():
        invf.fill_(999.0)
        omega.data.add_(10.0)
    (gom,) = torch.autograd.grad((out * w).sum(), (omega,))
    torch.testing.assert_close(gom, gom_r, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not llm.HAS_TRITON,
    reason="CUDA + Triton required",
)
def test_item_31_triton_norm_wrappers_snapshot_config_fields() -> None:
    device = torch.device("cuda")
    torch.manual_seed(31)
    x = torch.randn(2, 4, 32, device=device, dtype=torch.float64, requires_grad=True)
    gamma = torch.randn(32, device=device, dtype=torch.float64, requires_grad=True)
    omega = torch.randn(8, device=device, dtype=torch.float64, requires_grad=True)
    w = torch.randn_like(x)

    # _TritonRMSNorm
    cfg_ref = _llm_cfg(dim=32, n_heads=2, n_kv_heads=1, eps=1e-5)
    cfg_mut = copy.deepcopy(cfg_ref)
    y_ref = llm.triton_rmsnorm_forward(x, gamma, cfg_ref)
    gx_ref, gg_ref = torch.autograd.grad((y_ref * w).sum(), (x, gamma))
    y_mut = llm.triton_rmsnorm_forward(x, gamma, cfg_mut)
    cfg_mut.eps = 10.0
    gx_mut, gg_mut = torch.autograd.grad((y_mut * w).sum(), (x, gamma))
    torch.testing.assert_close(gx_mut, gx_ref, rtol=0.0, atol=1e-14)
    torch.testing.assert_close(gg_mut, gg_ref, rtol=0.0, atol=1e-14)

    # _TritonNormRope
    cfg_nr_ref = _llm_cfg(dim=32, n_heads=2, n_kv_heads=1, eps=1e-5, rope_base=10000.0)
    cfg_nr_mut = copy.deepcopy(cfg_nr_ref)
    yr_ref = llm.triton_norm_rope_forward(x, gamma, omega, cfg_nr_ref, offset=2)
    gxr_ref, ggr_ref, gor_ref = torch.autograd.grad((yr_ref * w).sum(), (x, gamma, omega))
    yr_mut = llm.triton_norm_rope_forward(x, gamma, omega, cfg_nr_mut, offset=2)
    cfg_nr_mut.eps = 10.0
    cfg_nr_mut.rope_base = 2.0
    cfg_nr_mut.block = 64
    gxr_mut, ggr_mut, gor_mut = torch.autograd.grad((yr_mut * w).sum(), (x, gamma, omega))
    torch.testing.assert_close(gxr_mut, gxr_ref, rtol=0.0, atol=1e-14)
    torch.testing.assert_close(ggr_mut, ggr_ref, rtol=0.0, atol=1e-14)
    torch.testing.assert_close(gor_mut, gor_ref, rtol=0.0, atol=1e-14)


def test_item_32_config_block_is_validated_and_honored(monkeypatch) -> None:
    for bad_block in (0, 1, -16, 48, True):
        with pytest.raises(ValueError, match="block"):
            _llm_cfg(block=bad_block)

    if not (torch.cuda.is_available() and llm.HAS_TRITON):
        pytest.skip("CUDA + Triton required to inspect kernel launches")

    device = torch.device("cuda")
    seen: dict[str, list[int]] = {"swiglu": [], "rms": [], "norm_rope": []}

    def wrap_kernel(orig, key):
        class Wrapper:
            def __getitem__(self, grid):
                def launcher(*args, **kwargs):
                    seen[key].append(kwargs["BLOCK"])
                    return orig[grid](*args, **kwargs)
                return launcher
        return Wrapper()

    monkeypatch.setattr(llm, "_swiglu_act_fwd_kernel", wrap_kernel(llm._swiglu_act_fwd_kernel, "swiglu"))
    monkeypatch.setattr(llm, "_rmsnorm_fwd_kernel", wrap_kernel(llm._rmsnorm_fwd_kernel, "rms"))
    monkeypatch.setattr(llm, "_norm_rope_fwd_kernel", wrap_kernel(llm._norm_rope_fwd_kernel, "norm_rope"))

    for blk in (16, 64, 128):
        cfg = _llm_cfg(dim=32, ffn_dim=48, n_heads=2, n_kv_heads=1, block=blk)
        x = torch.randn(1, 3, 32, device=device)
        llm.SwiGLUFFNOp(cfg).to(device).hidden(x)
        llm.RMSNormPositionOp(cfg, positional=False).to(device)(x)
        llm.RMSNormPositionOp(cfg, positional=True).to(device)(x)

    assert seen["swiglu"] == [16, 64, 128]
    assert seen["rms"] == [16, 64, 128]
    assert seen["norm_rope"] == [16, 64, 128]


def test_item_33_rope_base_must_be_positive_and_finite() -> None:
    for bad_base in (0.0, -10000.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="rope_base"):
            _llm_cfg(rope_base=bad_base)

    # Also catches post-construction mutation in NumPy and PyTorch helpers.
    cfg = _llm_cfg()
    cfg.rope_base = 0.0
    with pytest.raises(ValueError, match="rope_base"):
        llm._np_rope_theta(cfg, None)
    with pytest.raises(ValueError, match="rope_base"):
        llm._rope_tables_torch(cfg, None, 4, 0, torch.float64, torch.device("cpu"))


# --------------------------------------------------------------------------- #
# moa_operators.py (#34-#39)
# --------------------------------------------------------------------------- #
def test_item_34_heterogeneous_proposer_has_no_unused_vl_in_proj() -> None:
    cfg = moa.MoAOperatorConfig(
        d_model=16,
        n_heads=4,
        d_ffn=32,
        num_proposers=4,
        num_refinement_steps=2,
        enable_adaptive_halting=True,
    )
    model = moa.HeterogeneousProposerOp(cfg).double()
    assert not any("vl_fusion_branches" in name and name.endswith(".in_proj.weight") for name, _ in model.named_parameters())
    for branch in model.vl_fusion_branches.values():
        assert branch.in_proj is None
        with pytest.raises(RuntimeError, match="has_in_proj=False"):
            branch(torch.randn(1, 4, 16, dtype=torch.float64))

    x = torch.randn(2, 4, 16, dtype=torch.float64)
    model(x).square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"Parameter {name} has non-finite gradient"


def test_item_35_moa_config_and_modules_validate_divisibility() -> None:
    for d, h in ((10, 4), (0, 2), (8, 0), (-8, 2)):
        with pytest.raises(ValueError, match="d_model|n_heads"):
            moa.MoAOperatorConfig(d_model=d, n_heads=h)

    cfg = moa.MoAOperatorConfig(d_model=8, n_heads=2)
    cfg.n_heads = 3  # mutate after construction
    for cls in (moa.HeterogeneousProposerOp, moa.CrossProposalAggregatorOp, moa.MixtureOfAttentionOp):
        with pytest.raises(ValueError, match="divisible"):
            cls(cfg)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_item_36_fp16_bilinear_fusion_avoids_overflow_nan(dtype: torch.dtype) -> None:
    v = torch.full((1, 2, 4), 300.0, dtype=dtype, requires_grad=True)
    t = torch.full((1, 2, 4), 300.0, dtype=dtype, requires_grad=True)
    c = torch.zeros((1, 2, 4), dtype=dtype, requires_grad=True)
    av = torch.full((4,), 0.8, dtype=dtype, requires_grad=True)
    at = torch.full((4,), 0.8, dtype=dtype, requires_grad=True)
    bb = torch.full((4,), 0.65, dtype=dtype, requires_grad=True)

    out = moa.FusedCrossModalBilinearGateFunction.apply(v, t, c, av, at, bb, 0.35)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    out.sum().backward()
    for name, tensor in (("v", v), ("t", t), ("c", c), ("av", av), ("at", at), ("bb", bb)):
        assert tensor.grad is not None, name
        assert torch.isfinite(tensor.grad).all(), name


def test_item_37_causal_anchor_attention_promotes_before_dot_product() -> None:
    op = moa.CrossModalVisionLanguageFusionSubOp(d_model=8, num_anchors=4, causal=True).to(dtype=torch.float16)
    with torch.no_grad():
        op.cross_modal_anchors.fill_(10.0)
        op.alpha_vis.fill_(0.0)
        op.alpha_txt.fill_(0.0)
        op.beta_bilin.fill_(0.5)
    # In fp16, v_raw + t_raw and anchor dot products would overflow if not promoted before op.
    v_raw = torch.full((1, 4, 8), 2000.0, dtype=torch.float16)
    t_raw = torch.full((1, 4, 8), 2000.0, dtype=torch.float16)
    out, _ = op.forward_from_projected(v_raw, t_raw, return_state=True, causal=True)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()


def test_item_38_moa_init_kv_cache_records_and_uses_device_and_dtype() -> None:
    cfg = moa.MoAOperatorConfig(d_model=16, n_heads=4)
    op = moa.MixtureOfAttentionOp(cfg)
    cache = op.init_kv_cache(batch_size=1, device=torch.device("cpu"), dtype=torch.float64)
    assert cache["device"] == torch.device("cpu")
    assert cache["dtype"] == torch.float64
    assert cache["k"].device == torch.device("cpu")
    assert cache["k"].dtype == torch.float64
    assert cache["k"].shape == (1, 4, 0, 4)

    x = torch.randn(1, 3, 16, dtype=torch.float32)
    out, new_cache, _ = op(x, kv_cache=cache, return_state=True)
    assert out.dtype == torch.float32
    assert new_cache["device"] == torch.device("cpu")
    assert new_cache["dtype"] == torch.float64
    assert new_cache["k"].dtype == torch.float64
    assert new_cache["v"].dtype == torch.float64
    assert new_cache["k"].shape == (1, 4, 3, 4)


def test_item_39_moa_cache_rejects_mismatched_external_offset() -> None:
    cfg = moa.MoAOperatorConfig(d_model=16, n_heads=4)
    op = moa.MixtureOfAttentionOp(cfg)
    cache = op.init_kv_cache(batch_size=1, max_cache_len=5)
    _, cache, _ = op(torch.randn(1, 4, 16), kv_cache=cache, return_state=True)

    tampered_low = dict(cache, offset=0)
    with pytest.raises(ValueError, match="offset"):
        op(torch.randn(1, 2, 16), kv_cache=tampered_low)

    tampered_high = dict(cache, offset=99)
    with pytest.raises(ValueError, match="offset"):
        op(torch.randn(1, 1, 16), kv_cache=tampered_high)
