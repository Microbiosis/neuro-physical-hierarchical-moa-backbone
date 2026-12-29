"""R2 变长掩码、分组注意力与确定性梯度的独立回归。"""

import ast
from pathlib import Path

import pytest
import torch

from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import llm_hierarchy_operators as llm
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa
from hybrid_moa_vl_operator_suite.moa_triton_kernels import moa_triton_kernels as kernels


CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="需要 CUDA 与 Triton"
)


def test_no_atomic_parameter_gradients_or_forward_sync():
    for module in (llm, moa, kernels):
        src = Path(module.__file__).read_text(encoding="utf-8")
        assert "tl.atomic_add" not in src
        for fn in ast.walk(ast.parse(src)):
            if isinstance(fn, ast.FunctionDef) and fn.name == "forward":
                for call in ast.walk(fn):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                        assert call.func.attr not in {"item", "cpu", "numpy"}


def _grads(y, inputs, go):
    return torch.autograd.grad(y, inputs, go)


def _repeat_and_compare(op, ref, inputs, *, atol=1e-10):
    y = op()
    go = torch.randn_like(y)
    got = _grads(y, inputs, go)
    expected = ref()
    torch.testing.assert_close(y, expected, atol=atol, rtol=atol)
    for actual, target, second in zip(got, _grads(expected, inputs, go), _grads(op(), inputs, go)):
        torch.testing.assert_close(actual, target, atol=atol, rtol=atol)
        assert torch.equal(actual, second)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_public_autograd_and_repeated_indices(device):
    torch.manual_seed(78)

    def var(*shape):
        return torch.randn(*shape, dtype=torch.float64, device=device, requires_grad=True)

    v, t, c = (var(2, 9, 11) for _ in range(3))
    av, at, beta = (var(11) for _ in range(3))
    inputs = (v, t, c, av, at, beta)

    def ref():
        gate = torch.sigmoid(av * v + at * t)
        return gate * v + (1 - gate) * t + beta * (v * t + c) / (1 + .27 * (v**2 + t**2)).sqrt()

    assert "fused_cross_modal_vl_bilinear_triton" in kernels.__all__
    _repeat_and_compare(lambda: kernels.fused_cross_modal_vl_bilinear_triton(*inputs, .27), ref, inputs)
    _repeat_and_compare(lambda: moa.FusedCrossModalBilinearGateFunction.apply(*inputs, .27), ref, inputs)
    p, g, scale, w = var(2, 5, 9, 11), var(11), var(5, 11), var(2, 9, 3)
    idx = torch.randint(5, (2, 9, 3), device=device)
    idx[..., 2] = idx[..., 1]

    def sparse_ref():
        pn = p * (p.square().mean(-1, keepdim=True) + .02).rsqrt()
        scaled = (pn * g * scale[None, :, None]).transpose(1, 2)
        selected = scaled.gather(2, idx[..., None].expand(-1, -1, -1, 11))
        return (selected * w[..., None]).sum(2)

    assert "persistent_moa_megakernel_triton" in kernels.__all__
    _repeat_and_compare(
        lambda: kernels.persistent_moa_megakernel_triton(p, g, scale, idx, w, eps=.02, num_sms=3),
        sparse_ref, (p, g, scale, w),
    )


@CUDA
@pytest.mark.parametrize("hd,layout", [(2, 2), (12, 3), (24, 4), (48, 5), (80, 6), (256, 7)])
def test_grouped_tiled_attention_and_norm(hd, layout):
    torch.manual_seed(170 + hd)
    b, l, h, hk = 2, 37, 4, 2
    cfg = llm.LLMHierarchyConfig(dim=h*hd, n_heads=h, n_kv_heads=hk, flash_min_len=1)
    layer = llm.CausalAttentionOp(cfg).cuda().double()
    x = torch.randn(b, l, h*hd, device="cuda", dtype=torch.float64, requires_grad=True)
    omega = torch.randn(hd//2, device="cuda", dtype=x.dtype, requires_grad=True)
    shape = {2: (b,), 3: (b, l), 4: (b, hk, l), 5: (1, hk, 1, l),
             6: (b, h, l), 7: (b, 1, h//hk, l)}[layout]
    raw = torch.randn(*shape, 2*l, dtype=x.dtype, device=x.device)[..., ::2]
    raw[..., :18] = -torch.inf
    if layout in (2, 4, 5):
        mask = raw > 0
        params = (x, omega, *layer.parameters())
    else:
        mask = raw.requires_grad_()
        params = (x, omega, *layer.parameters(), mask)

    def run(enabled):
        cfg.use_triton = enabled
        out, state = layer(x, omega=omega, offset=2, attention_mask=mask)
        assert bool(state.get("raw")) == enabled
        assert torch.count_nonzero(out[:, :18]) == 0
        return out

    _repeat_and_compare(lambda: run(True), lambda: run(False), params, atol=1e-9)
    norm = llm.RMSNormPositionOp(cfg).cuda().double()

    def norm_run(enabled):
        cfg.use_triton = enabled
        return norm(x, offset=1) + norm.forward_norm_only(x)

    _repeat_and_compare(lambda: norm_run(True), lambda: norm_run(False), (x, *norm.parameters()))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("kind", ["fusion", "causal", "proposer", "mixture"])
def test_left_padding_gaps_and_empty_rows(kind, device):
    torch.manual_seed(91)
    cfg = moa.MoAOperatorConfig(d_model=16, n_heads=4, d_ffn=24, sliding_window_size=2,
                                num_sink_tokens=1, num_cross_modal_anchors=3, spatial_conv_kernel=3)
    if kind == "mixture":
        layer = moa.MixtureOfAttentionOp(cfg)
    elif kind == "proposer":
        layer = moa.HeterogeneousProposerOp(cfg)
    else:
        layer = moa.CrossModalVisionLanguageFusionSubOp(16, causal=kind == "causal")
    layer.to(device=device, dtype=torch.float64).eval()
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0], [0]*9],
                        dtype=torch.bool, device=device)
    x = torch.randn(3, 9, 16, device=device, dtype=torch.float64)
    x[~mask] = torch.nan
    x.requires_grad_()

    def call(t, **kw):
        y = layer(t, **kw)
        if kind == "mixture":
            return y[0]
        return y.transpose(1, 2) if kind == "proposer" else y

    out = call(x, padding_mask=mask.long())
    assert not out[~mask].count_nonzero()
    for i in range(2):
        torch.testing.assert_close(out[i, mask[i]], call(x[i, mask[i]][None])[0], atol=1e-10, rtol=1e-10)
    out.square().sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[~mask].count_nonzero()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters() if p.grad is not None)
    if kind in ("causal", "mixture"):
        first, state, *_ = layer(x[:, :4], padding_mask=mask[:, :4], return_state=True)
        kw = {"state" if kind == "causal" else "kv_cache": state}
        last, *_ = layer(x[:, 4:], padding_mask=mask[:, 4:], return_state=True, **kw)
        torch.testing.assert_close(out, torch.cat((first, last), 1), atol=1e-10, rtol=1e-10)
    with pytest.raises(ValueError, match="padding_mask"):
        call(x, padding_mask=mask[:, :-1])


@CUDA
@pytest.mark.parametrize("dtype,hd", [(torch.float32, 8), (torch.float16, 72), (torch.bfloat16, 96)])
def test_two_dimensional_key_bias_stays_linear(dtype, hd):
    torch.manual_seed(17)
    length = 131
    q, k, v = (
        torch.randn(2, h, length, hd, device="cuda", dtype=dtype, requires_grad=True)
        for h in (4, 2, 2)
    )
    bias = torch.randn(2, length, device=q.device, requires_grad=True)
    with torch.no_grad():
        bias[0, :72] = -torch.inf
        bias[1] = -torch.inf
    mask_view = llm._attention_mask_view(bias, 2, 2, 2, length, length, q.device)
    assert mask_view.data_ptr() == bias.data_ptr()
    assert mask_view.expand(2, 2, 2, length, length).stride()[1:4] == (0, 0, 0)

    def ref():
        scores = q.float() @ k.float().repeat_interleave(2, 1).transpose(2, 3) / hd**0.5
        scores = scores + bias[:, None, None]
        causal = torch.ones(length, length, device=q.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, -torch.inf)
        empty = scores.isneginf().all(-1, keepdim=True)
        p = scores.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
        return (p @ v.float().repeat_interleave(2, 1)).to(dtype)

    def fused():
        return llm.triton_flash_attention(q, k, v, attention_mask=bias)

    params = (q, k, v, bias)
    out = fused()
    go = torch.randn_like(out) * .1
    expected = ref()
    tol = {torch.float16: .004, torch.bfloat16: .03, torch.float32: 3e-5}[dtype]
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)
    assert not out[0, :, :72].count_nonzero() and not out[1].count_nonzero()
    for actual, target, second in zip(
        _grads(out, params, go), _grads(expected, params, go), _grads(fused(), params, go)
    ):
        torch.testing.assert_close(actual, target, atol=tol, rtol=tol)
        assert torch.equal(actual, second)
        assert not actual[1].count_nonzero()


def test_proposer_padding_never_enters_halting_loss():
    torch.manual_seed(52)
    cfg = moa.MoAOperatorConfig(d_model=8, d_ffn=12, n_heads=2, num_cross_modal_anchors=2)
    layer = moa.HeterogeneousProposerOp(cfg).double()
    mask = torch.tensor([[False, True, False, True, True, True, True]])
    x = torch.randn(1, 7, 8, dtype=torch.float64)
    target = torch.randn(1, 7, 1, dtype=x.dtype)
    target[~mask] = torch.nan
    out, loss = layer(x, halting_target=target, padding_mask=mask)
    ref, ref_loss = layer(x[:, mask[0]], halting_target=target[:, mask[0]])
    torch.testing.assert_close(out[:, :, mask[0]], ref)
    torch.testing.assert_close(loss, ref_loss)
    _, empty_loss = layer(x, halting_target=target, padding_mask=torch.zeros_like(mask))
    assert empty_loss == 0
    with pytest.raises(ValueError, match="padding_mask"):
        layer(x, padding_mask=mask.float() * 2)
