"""固定字节重放、填充、解码缓存和分块等价性。"""
from pathlib import Path

import torch

from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import llm_hierarchy_operators as llm
from hybrid_moa_vl_operator_suite.local_self_modifying_operators import local_self_modifying_operators as local
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa
from hybrid_moa_vl_operator_suite.baryogenesis_parity_operators import baryogenesis_parity_operators as parity
from hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators import corticospinal_chaotic_operators as delay

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-9


def delta(x, y):
    return float((x.detach() - y.detach()).abs().max())


def tokens(ev, size=37):
    """从仓库的两个文本文件取字节，统一换行，保留编号 0 作填充。"""
    data = [(ROOT / f).read_bytes().replace(b"\r\n", b"\n")[:size] for f in ("README.md", "NOTICE")]
    return torch.tensor([list(a) for a in data], device=ev.device) + 1


def language_model(ev):
    cfg = llm.LLMHierarchyConfig(dim=32, n_heads=4, n_kv_heads=2, ffn_dim=64,
                                 vocab_size=257, n_layers=2, use_triton=False)
    return llm.LLMHierarchyOperator(cfg).double().to(ev.device).eval()


@torch.no_grad()
def replay(ev):
    ids = tokens(ev)
    model = language_model(ev)
    logits, _ = model(ids)
    changed = ids.clone()
    changed[1] = 1
    changed[0, 23:] = 1
    after, _ = model(changed)
    gap = delta(logits[0, :23], after[0, :23])
    ev.check("LM-causal", gap < TOL, prefix_error=gap)
    for kind in ("dynamic", "static"):
        cache = None if kind == "dynamic" else model.init_kv_cache(len(ids), ids.size(1))
        ys = []
        for segment in torch.split(ids, [1, 7, 13, 15, 1], dim=1):
            y, cache = model(segment, cache)
            ys.append(y)
        gap = delta(logits, torch.cat(ys, dim=1))
        ev.check("LM-" + kind, gap < TOL, error=gap, lengths=[c["length"] for c in cache])
    limited = model.init_kv_cache(2, 4)
    _, full = model(ids[:, :4], limited)
    try:
        model(ids[:, 4:5], full)
    except ValueError:
        ev.check("LM-capacity", True, rejected=True)
    else:
        ev.check("LM-capacity", False, rejected=False)


@torch.no_grad()
def padding(ev):
    model = language_model(ev)
    ids = tokens(ev)
    padded = ids.clone()
    padded[0, :14] = 0
    keep = padded != 0
    solo, _ = model(ids[:1, 14:])
    for label, mask in (("boolean", keep), ("additive", torch.zeros_like(padded, dtype=torch.double)
                                             .masked_fill(~keep, -torch.inf)),
                        ("binary-int", keep.long()), ("omitted", None)):
        try:
            y, _ = model(padded, attention_mask=mask)
        except (ValueError, TypeError):
            if label != "binary-int":
                raise
            ev.check("LM-" + label, True, rejected=True)
            continue
        gap = delta(solo[0], y[0, 14:])
        # 是否支持 0/1 整型约定、是否需要调用方传掩码，均单列为接口条件。
        ok = None if label in ("binary-int", "omitted") else gap < TOL and torch.isfinite(y).all()
        ev.check("LM-" + label, ok, valid_logit_error=gap, finite=bool(torch.isfinite(y).all()))
    solo_decoded = model.generate(ids[:1, 14:], max_new_tokens=5, greedy=True)
    batch_decoded = model.generate(padded, max_new_tokens=5, greedy=True)
    ev.check("LM-padded-generate", None, solo=solo_decoded[0, -5:].tolist(),
             batch=batch_decoded[0, -5:].tolist())
    causal = torch.ones((2, 37, 37), dtype=torch.bool, device=ev.device).tril()
    y, _ = model(ids, attention_mask=causal)
    _, c = model(ids[:, :-1], attention_mask=causal[:, :-1, :-1])
    sliced, _ = model(ids[:, -1:], c, attention_mask=causal[:, -1:])
    try:
        entire, _ = model(ids[:, -1:], c, attention_mask=causal)
        gap = delta(y[:, -1:], entire)
    except (TypeError, ValueError):
        gap = "拒绝"
    ev.check("LM-mask-rows", delta(y[:, -1:], sliced) < TOL, sliced_error=delta(y[:, -1:], sliced),
             full_matrix_error=gap)


def padded_gradient(ev):
    model = language_model(ev)
    x = tokens(ev, 11)
    x[0, :6] = 0
    keep = x != 0
    y, _ = model(x, attention_mask=keep)
    y[keep].square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    pad = float(model.embedding.weight.grad[0].abs().max())
    finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
    ev.check("LM-padded-gradient", finite and pad < TOL, finite=finite, pad_embedding_gradient=pad)


def operators():
    cfg = moa.MoAOperatorConfig(d_model=16, n_heads=4, sliding_window_size=5)
    yield "MOA", moa.MixtureOfAttentionOp(cfg)
    yield "VL", moa.CrossModalVisionLanguageFusionSubOp(16, num_anchors=4, causal=True)
    yield "LOCAL", local.LocalNonlinearSelfModifyingOp(local.LocalSelfModConfig(
        d_model=16, num_local_groups=4, local_rank=2))


def chunks(ev):
    ids = tokens(ev)
    basis = torch.arange(1, 17, device=ev.device, dtype=torch.double)
    x = torch.sin(ids[:, :, None] * basis / 64).requires_grad_()
    for name, mod in operators():
        mod = mod.double().to(ev.device).eval()
        whole = mod(x, return_state=True)[0]
        state, outputs = None, []
        for part in torch.split(x, [1, 7, 13, 15, 1], dim=1):
            result = mod.forward_step(part, state)
            outputs.append(result[0])
            state = result[1]
        glued = torch.cat(outputs, dim=1)
        key = "cache_length" if name == "MOA" else "stream_length"
        size = state["k"].size(2) if name == "MOA" else x.size(1)
        err = delta(whole, glued)
        with torch.no_grad():
            changed = x.clone()
            changed[0, 23:] *= -1.
            changed[1] = 0.
            after = mod(changed, return_state=True)[0]
        future = delta(whole[0, :23], after[0, :23])
        ev.check(name + "-chunks", max(err, future) < TOL,
                 error=err, prefix_error=future, **{key: size})
        g = torch.autograd.grad(whole[:, -1].sum(), x)[0]
        h = torch.autograd.grad(glued[:, -1].sum(), x)[0]
        err = delta(g, h)
        ev.check(name + "-chunk-grad", err < TOL, input_gradient_error=err,
                 full_prefix_norm=float(g[:, :8].norm()), split_prefix_norm=float(h[:, :8].norm()))


@torch.no_grad()
def noncausal_vl(ev):
    x = torch.randn(1, 9, 16, device=ev.device, dtype=torch.double)
    model = moa.CrossModalVisionLanguageFusionSubOp(16, num_anchors=4).double().to(ev.device).eval()
    padded = torch.cat((x, x.new_zeros(1, 8, 16)), dim=1)
    a = model(x, grid_hw=(3, 3))
    b = model(padded, grid_hw=(3, 3))
    ev.check("VL-right-padding", None, valid_error=delta(a, b[:, :9]))


def continuation(ev):
    """用后半段损失对前半段求导，检验返回的末态能否无损续算。"""
    import copy

    x = torch.randn(2, 37, 32, device=ev.device, dtype=torch.double, requires_grad=True)
    weight = torch.randn_like(x[:, 13:])
    mod = delay.DelayedCorticospinalChaoticODEBlock(delay.DelayedCorticospinalODEConfig(d_model=32))
    off = copy.deepcopy(mod)
    with torch.no_grad():
        off.k_tdas.zero_()
        off.g_axon.zero_()
    ref = parity.ChiralBoltzmannBaryogenesisBlock(parity.ChiralBoltzmannConfig(d_model=32))
    for label, block in (("DDE-active", mod), ("DDE-disabled", off), ("CHIRAL-state", ref)):
        block = block.double().to(ev.device).eval()
        full, end, _ = block(x, return_state=True)
        first, state, _ = block(x[:, :13], return_state=True)
        last, end2, _ = block(x[:, 13:], state=state, return_state=True)
        g = torch.autograd.grad(full[:, 13:], x, weight)[0]
        h = torch.autograd.grad(last, x, weight)[0]
        err = {"first": delta(full[:, :13], first), "last": delta(full[:, 13:], last),
               "state": max(delta(u, v) for u, v in zip(end, end2)),
               "prefix_dx": delta(g[:, :13], h[:, :13]), "suffix_dx": delta(g[:, 13:], h[:, 13:])}
        ev.check(label, len(end) == len(end2) and all(e < 1e-5 for e in err.values()), **err)


CASES = [replay, padding, padded_gradient, chunks, noncausal_vl, continuation]
