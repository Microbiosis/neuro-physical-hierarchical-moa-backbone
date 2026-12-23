#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.llm_hierarchy_operators.llm_hierarchy_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import llm_hierarchy_operators as _op

_OWN_NAMES = set(['_audit_config', '_bind_operator', '_block_grad', '_check_gradcheck', '_check_kv_cache', '_check_model_equivalence', '_check_operator_equivalence', '_check_training_smoke', '_check_triton_attention', '_check_triton_equivalence', '_check_zero_imports', '_max_abs', '_op', '_operator_audit', '_print_report', '_rel_err', '_vif', 'benchmark_attention', 'benchmark_fusion', 'main', 'run_verification'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(float(np.max(np.abs(b))), 1e-12)
    return float(np.max(np.abs(a - b)) / denom)


def _audit_config() -> LLMHierarchyConfig:
    return LLMHierarchyConfig(
        dim=128, n_heads=4, n_kv_heads=2, ffn_dim=320, vocab_size=128,
        n_layers=2, use_triton=True,
    )


def _check_operator_equivalence(cfg: LLMHierarchyConfig) -> Dict[str, Dict[str, float]]:
    """A1：六个算子逐个对拍 NumPy ↔ PyTorch（前向 + 全部参数/输入梯度）。"""
    rng = np.random.default_rng(3)
    b, l, d, v = 2, 5, cfg.dim, cfg.vocab_size
    model = LLMHierarchyOperator(cfg).double().eval()
    blk = model.blocks[0]
    out: Dict[str, Dict[str, float]] = {}

    def fwd_bwd(name: str, fn_t, fn_np, grads_np: Dict[str, np.ndarray],
                tensors: Dict[str, "torch.Tensor"], go: np.ndarray) -> None:
        xt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        yt = fn_t(xt)
        y_np = fn_np(x_np)
        yt.backward(torch.tensor(go, dtype=torch.float64))
        entry = {"fwd_max_abs": _max_abs(yt.detach().numpy(), y_np)}
        entry["dx_rel"] = _rel_err(xt.grad.numpy(), grads_np["dx"])
        for k, t in tensors.items():
            entry[f"d{k}_rel"] = _rel_err(t.grad.numpy(), grads_np[k])
        out[name] = entry
        model.zero_grad()

    # --- O0 Embedding ---
    ids = rng.integers(0, v, (b, l))
    e_np, c_e = np_embedding_forward(ids, model.embedding.weight.detach().numpy(), cfg)
    e_t = model.embedding(torch.tensor(ids))
    e_t.sum().backward()
    g_table = np_embedding_backward(np.ones_like(e_np), c_e, model.embedding.weight.detach().numpy())
    out["embedding"] = {
        "fwd_max_abs": _max_abs(e_t.detach().numpy(), e_np),
        "dweight_rel": _rel_err(model.embedding.weight.grad.numpy(), g_table),
    }
    model.zero_grad()

    x_np = rng.normal(0, 1, (b, l, d))
    go = rng.normal(0, 1, (b, l, d))

    # --- O1 NormPosition ---
    y_np, c1 = np_rmsnorm_position_forward(
        x_np, blk.norm_attn.gamma.detach().numpy(), blk.norm_attn.omega.detach().numpy(), cfg)
    gx_np, gg_np, gw_np = np_rmsnorm_position_backward(
        go, c1, blk.norm_attn.gamma.detach().numpy(), cfg)
    fwd_bwd("norm_position", lambda t: blk.norm_attn(t),
            lambda a: np_rmsnorm_position_forward(
                a, blk.norm_attn.gamma.detach().numpy(), blk.norm_attn.omega.detach().numpy(), cfg)[0],
            {"dx": gx_np, "gamma": gg_np, "omega": gw_np},
            {"gamma": blk.norm_attn.gamma, "omega": blk.norm_attn.omega}, go)

    # --- O2 CausalAttention ---
    attn_p = {k: getattr(blk.attn, k).detach().numpy() for k in ("w_q", "w_k", "w_v", "w_o")}
    y_np, c2 = np_causal_attention_forward(
        x_np, attn_p["w_q"], attn_p["w_k"], attn_p["w_v"], attn_p["w_o"], cfg)
    gx_np, ga_np = np_causal_attention_backward(go, c2, cfg)
    fwd_bwd("attention", lambda t: blk.attn(t)[0],
            lambda a: np_causal_attention_forward(
                a, attn_p["w_q"], attn_p["w_k"], attn_p["w_v"], attn_p["w_o"], cfg)[0],
            {"dx": gx_np, **{k: ga_np[k] for k in ("w_q", "w_k", "w_v", "w_o")}},
            {k: getattr(blk.attn, k) for k in ("w_q", "w_k", "w_v", "w_o")}, go)

    # --- O3 SwiGLU ---
    ffn_p = {k: getattr(blk.ffn, k).detach().numpy() for k in ("w_gate", "w_up", "w_down")}
    y_np, c3 = np_swiglu_forward(x_np, ffn_p["w_gate"], ffn_p["w_up"], ffn_p["w_down"], cfg)
    gx_np, gf_np = np_swiglu_backward(go, c3, cfg)
    fwd_bwd("swiglu", lambda t: blk.ffn(t),
            lambda a: np_swiglu_forward(
                a, ffn_p["w_gate"], ffn_p["w_up"], ffn_p["w_down"], cfg)[0],
            {"dx": gx_np, **{k: gf_np[k] for k in ("w_gate", "w_up", "w_down")}},
            {k: getattr(blk.ffn, k) for k in ("w_gate", "w_up", "w_down")}, go)

    # --- O4 ResidualStream ---
    s_np = rng.normal(0, 1, (b, l, d))
    u_np = rng.normal(0, 1, (b, l, d))
    gate_np = blk.res_attn.gate.detach().numpy()
    y_np, c4 = np_residual_forward(s_np, u_np, gate_np)
    gs_np, gu_np, gg_np = np_residual_backward(go, c4)
    st = torch.tensor(s_np, dtype=torch.float64)
    ut = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
    yt = blk.res_attn(st, ut)
    yt.backward(torch.tensor(go, dtype=torch.float64))
    out["residual"] = {
        "fwd_max_abs": _max_abs(yt.detach().numpy(), y_np),
        "dupdate_rel": _rel_err(ut.grad.numpy(), gu_np),
        "dgate_rel": _rel_err(blk.res_attn.gate.grad.numpy(), gg_np),
    }
    model.zero_grad()

    # --- O5 VocabHead ---
    h_np = rng.normal(0, 1, (b, l, d))
    go_v = rng.normal(0, 1, (b, l, v))
    y_np, c5 = np_vocab_head_forward(h_np, model.head.weight.detach().numpy(), cfg)
    gh_np, gwl_np = np_vocab_head_backward(go_v, c5, cfg)
    ht = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
    yt = model.head(ht)
    yt.backward(torch.tensor(go_v, dtype=torch.float64))
    out["vocab_head"] = {
        "fwd_max_abs": _max_abs(yt.detach().numpy(), y_np),
        "dh_rel": _rel_err(ht.grad.numpy(), gh_np),
        "dweight_rel": _rel_err(model.head.weight.grad.numpy(), gwl_np),
    }
    return out


def _block_grad(blk: "LLMHierarchyBlock", key: str) -> Optional["torch.Tensor"]:
    if key == "gamma":
        return blk.norm_attn.gamma.grad
    if key == "omega":
        return blk.norm_attn.omega.grad
    if key == "ffn_gamma":
        return blk.norm_ffn.gamma.grad
    if key == "ffn_omega":
        return blk.norm_ffn.omega.grad
    if key.startswith("attn_"):
        return getattr(blk.attn, key[5:]).grad
    if key.startswith("ffn_w"):
        return getattr(blk.ffn, key[4:]).grad
    if key == "res_attn_gate":
        return blk.res_attn.gate.grad
    if key == "res_ffn_gate":
        return blk.res_ffn.gate.grad
    raise KeyError(key)


def _check_model_equivalence(cfg: LLMHierarchyConfig) -> Dict[str, float]:
    """A2：整模型 NumPy ↔ PyTorch 前向与全部梯度（含绑定词表时的梯度累加）。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    ids = torch.randint(0, cfg.vocab_size, (3, 8))
    rng = np.random.default_rng(11)
    go = rng.normal(0.0, 1.0, (3, 8, cfg.vocab_size))
    params = model.numpy_params()

    logits_t, _ = model(ids)
    logits_t.backward(torch.tensor(go, dtype=torch.float64))
    logits_n, cache = np_model_forward(ids.numpy(), params, cfg, return_cache=True)
    grads = np_model_backward(go, cache, params, cfg)

    embed_ref = grads["embed"] + (grads["lm_head"] if cfg.tie_embeddings else 0.0)
    worst = _rel_err(model.embedding.weight.grad.numpy(), embed_ref)
    worst = max(worst, _rel_err(model.final_norm.gamma.grad.numpy(), grads["final_gamma"]))
    if cfg.tie_embeddings:
        worst = max(worst, _rel_err(model.head.weight.grad.numpy(), grads["lm_head"]))
    for i, blk in enumerate(model.blocks):
        for key in blk.numpy_params():
            g = _block_grad(blk, key)
            if g is None:                       # 非位置归一化的 omega 是 buffer
                assert float(np.max(np.abs(grads["blocks"][i][key]))) == 0.0, key
                continue
            worst = max(worst, _rel_err(g.numpy(), grads["blocks"][i][key]))
    return {"fwd_max_abs": _max_abs(logits_t.detach().numpy(), logits_n), "grad_rel_max": worst}


def _check_triton_equivalence(cfg: LLMHierarchyConfig) -> Dict[str, Any]:
    """A3：Triton 融合核 ↔ NumPy（fp64），含前向、反向与位置偏移。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    rng = np.random.default_rng(7)
    b, t, d = 3, 6, cfg.dim
    x_np = rng.normal(0, 1, (b, t, d))
    gy_np = rng.normal(0, 1, (b, t, d))
    gamma_np = rng.normal(1.0, 0.1, d)
    omega_np = rng.normal(0.0, 0.2, cfg.pair_dim)

    y_np, c1 = np_rmsnorm_position_forward(x_np, gamma_np, omega_np, cfg)
    gx_np, gg_np, gomega_np = np_rmsnorm_position_backward(gy_np, c1, gamma_np, cfg)
    x = torch.tensor(x_np, device="cuda", dtype=torch.float64, requires_grad=True)
    g = torch.tensor(gamma_np, device="cuda", dtype=torch.float64, requires_grad=True)
    w = torch.tensor(omega_np, device="cuda", dtype=torch.float64, requires_grad=True)
    y = triton_norm_rope_forward(x, g, w, cfg)
    fwd = _max_abs(y.detach().cpu().numpy(), y_np)
    y.backward(torch.tensor(gy_np, device="cuda", dtype=torch.float64))
    dx = _rel_err(x.grad.cpu().numpy(), gx_np)
    dg = _rel_err(g.grad.cpu().numpy(), gg_np)
    dw = _rel_err(w.grad.cpu().numpy(), gomega_np)
    y_off = triton_norm_rope_forward(x.detach(), g.detach(), w.detach(), cfg, offset=5)
    y_off_np, _ = np_rmsnorm_position_forward(x_np, gamma_np, omega_np, cfg, True, 5)
    off_err = _max_abs(y_off.cpu().numpy(), y_off_np)

    # 纯 RMSNorm 融合核 (_TritonRMSNorm) 对拍
    yn_np, cn = np_rmsnorm_position_forward(x_np, gamma_np, omega_np, cfg, positional=False)
    gxn_np, ggn_np, _ = np_rmsnorm_position_backward(gy_np, cn, gamma_np, cfg)
    xn = torch.tensor(x_np, device="cuda", dtype=torch.float64, requires_grad=True)
    gn = torch.tensor(gamma_np, device="cuda", dtype=torch.float64, requires_grad=True)
    yn = triton_rmsnorm_forward(xn, gn, cfg)
    rmsnorm_fwd = _max_abs(yn.detach().cpu().numpy(), yn_np)
    yn.backward(torch.tensor(gy_np, device="cuda", dtype=torch.float64))
    rmsnorm_dx = _rel_err(xn.grad.cpu().numpy(), gxn_np)
    rmsnorm_dg = _rel_err(gn.grad.cpu().numpy(), ggn_np)

    gf_np = rng.normal(0, 1, (b * t, cfg.ffn_dim))
    up_np = rng.normal(0, 1, (b * t, cfg.ffn_dim))
    go_np = rng.normal(0, 1, (b * t, cfg.ffn_dim))
    h_np = gf_np * (1.0 / (1.0 + np.exp(-gf_np))) * up_np
    gf = torch.tensor(gf_np, device="cuda", requires_grad=True)
    up = torch.tensor(up_np, device="cuda", requires_grad=True)
    h = triton_swiglu_forward(gf, up)
    s_fwd = _max_abs(h.detach().cpu().numpy(), h_np)
    h.backward(torch.tensor(go_np, device="cuda"))
    sig = 1.0 / (1.0 + np.exp(-gf_np))
    dsilu = sig * (1.0 + gf_np * (1.0 - sig))
    s_dg = _rel_err(gf.grad.cpu().numpy(), go_np * up_np * dsilu)
    s_du = _rel_err(up.grad.cpu().numpy(), go_np * gf_np * sig)
    return {
        "available": True,
        "rmsnorm_fwd_max_abs": rmsnorm_fwd, "rmsnorm_dx_rel": rmsnorm_dx, "rmsnorm_dgamma_rel": rmsnorm_dg,
        "norm_rope_fwd_max_abs": fwd, "norm_rope_dx_rel": dx,
        "norm_rope_dgamma_rel": dg, "norm_rope_domega_rel": dw,
        "norm_rope_offset_max_abs": off_err,
        "swiglu_fwd_max_abs": s_fwd, "swiglu_dgate_rel": s_dg, "swiglu_dup_rel": s_du,
    }


def _check_kv_cache(cfg: LLMHierarchyConfig) -> Dict[str, float]:
    """A4：整序列前向 vs 逐 token 增量解码（NumPy、PyTorch 动态缓存与预分配静态缓冲）。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    blk = model.blocks[0]
    rng = np.random.default_rng(5)
    x_np = rng.normal(0, 1, (2, 7, cfg.dim))
    wq, wk, wv, wo = (blk.attn.w_q.detach().numpy(), blk.attn.w_k.detach().numpy(),
                      blk.attn.w_v.detach().numpy(), blk.attn.w_o.detach().numpy())
    y_full, _ = np_causal_attention_forward(x_np, wq, wk, wv, wo, cfg)
    cache, outs = None, []
    for t in range(x_np.shape[1]):
        y_t, cache = np_causal_attention_forward(x_np[:, t:t + 1], wq, wk, wv, wo, cfg, cache)
        outs.append(y_t)
    np_kv = _max_abs(np.concatenate(outs, axis=1), y_full)

    xt = torch.tensor(x_np, dtype=torch.float64)
    yt, _ = blk.attn(xt)
    tc, touts = None, []
    for t in range(x_np.shape[1]):
        y_t, tc = blk.attn(xt[:, t:t + 1], tc)
        touts.append(y_t)
    torch_kv = _max_abs(torch.cat(touts, dim=1).detach().numpy(), yt.detach().numpy())

    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    full, _ = model(ids)
    caches, parts = None, []
    for t in range(8):
        step, caches = model(ids[:, t:t + 1], caches)
        parts.append(step)
    model_kv = _max_abs(torch.cat(parts, dim=1).detach().numpy(), full.detach().numpy())

    # 校验预分配静态 KV-Cache 缓冲区 (O(1) in-place update)
    static_caches = model.init_kv_cache(2, 8, ids.device, torch.float64)
    static_parts = []
    for t in range(8):
        step_s, static_caches = model(ids[:, t:t + 1], static_caches)
        static_parts.append(step_s)
    static_kv = _max_abs(torch.cat(static_parts, dim=1).detach().numpy(), full.detach().numpy())
    return {
        "numpy_attention": np_kv,
        "torch_attention": torch_kv,
        "torch_model": max(model_kv, static_kv),
        "torch_static_kv": static_kv,
    }


def _check_gradcheck(cfg: LLMHierarchyConfig, eps: float = 1e-6) -> Dict[str, float]:
    """A5：PyTorch 自动微分 vs 中心差分（独立于 NumPy 引擎的第三方校验）。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    go = torch.tensor(np.random.default_rng(9).normal(0.0, 1.0, (2, 6, cfg.vocab_size)),
                     dtype=torch.float64)

    def loss() -> float:
        logits, _ = model(ids)
        return float((logits * go).sum())

    model.zero_grad()
    model(ids)[0].backward(go)
    params = dict(model.named_parameters())
    grads = {n: p.grad.detach().clone() for n, p in params.items() if p.grad is not None}

    err_p, ref_p = 0.0, 0.0
    with torch.no_grad():
        for name, p in params.items():
            if name not in grads:
                continue
            flat = p.reshape(-1)
            gflat = grads[name].reshape(-1)
            for idx in torch.topk(gflat.abs(), min(2, gflat.numel())).indices.tolist():
                orig = flat[idx].item()
                flat[idx] = orig + eps
                lp = loss()
                flat[idx] = orig - eps
                lm = loss()
                flat[idx] = orig
                fd = (lp - lm) / (2 * eps)
                ref = abs(gflat[idx].item())
                err_p = max(err_p, abs(fd - gflat[idx].item()) / max(ref, 1e-8))
                ref_p = max(ref_p, ref)

    # 嵌入表：随机 4 个 (token, 通道) 的中心差分
    err_e, ref_e = 0.0, 0.0
    emb_grad = grads["embedding.weight"]
    with torch.no_grad():
        rng = np.random.default_rng(31)
        for _ in range(4):
            tok = int(rng.integers(0, cfg.vocab_size))
            ch = int(rng.integers(0, cfg.dim))
            w = model.embedding.weight
            orig = w[tok, ch].item()
            w[tok, ch] = orig + eps
            lp = loss()
            w[tok, ch] = orig - eps
            lm = loss()
            w[tok, ch] = orig
            fd = (lp - lm) / (2 * eps)
            g = emb_grad[tok, ch].item()
            err_e = max(err_e, abs(fd - g) / max(abs(g), 1e-8))
            ref_e = max(ref_e, abs(g))
    return {"param_rel_err": float(err_p), "param_ref": float(ref_p),
            "embed_rel_err": float(err_e), "embed_ref": float(ref_e)}


def _check_training_smoke(cfg: LLMHierarchyConfig, steps: int = 40) -> Dict[str, float]:
    """A6：可训练性冒烟——合成下一 token 任务上跑 AdamW，损失必须显著下降。"""
    torch.manual_seed(cfg.seed)
    model = LLMHierarchyOperator(cfg)
    if torch.cuda.is_available():
        model = model.cuda()
    opt = model.configure_optimizers(lr=3e-3, weight_decay=0.1)
    base = torch.arange(8).repeat(2)[None, :]
    ids = (base + torch.arange(4)[:, None]) % 5
    ids = ids.to(next(model.parameters()).device)
    target = torch.cat((ids[:, 1:], ids[:, :1]), dim=1)
    losses = []
    for _ in range(steps):
        logits, _ = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), target.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return {"loss_first": losses[0], "loss_last": losses[-1],
            "loss_min": min(losses), "steps": steps}


def _check_zero_imports() -> List[str]:
    """维度 1：AST 静态检查，允许 Python 标准库与 numpy/torch/triton，严禁外部同级耦合依赖。"""
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    allowed = stdlib | {
        "__future__", "argparse", "ast", "copy", "json", "math", "sys",
        "dataclasses", "pathlib", "typing", "numpy", "torch", "triton",
    }
    tree = ast.parse(Path(_op.__file__).resolve().read_text(encoding="utf-8"))
    bad: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                bad.append(f"relative:{node.level}")
            elif node.module and node.module.split(".")[0] not in allowed:
                bad.append(node.module)
    return bad


def _vif(matrix: np.ndarray) -> Tuple[float, int, float]:
    svals = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * max(svals[0], 1e-12)))
    corr = np.atleast_2d(np.corrcoef(matrix.T))
    try:
        vifs = np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        vifs = np.full(matrix.shape[1], np.inf)
    return float(np.max(vifs)), rank, float(svals[-1])


def _operator_audit(cfg: LLMHierarchyConfig) -> Dict[str, Any]:
    """五维正交独立性审计：六个算子类型，六个空间。"""
    model = LLMHierarchyOperator(cfg).double().eval()
    blk = model.blocks[0]
    d, v = cfg.dim, cfg.vocab_size
    torch.manual_seed(5)
    # L=5、取第 5 个位置：注意力在该位置已能看到 5 个 value 子空间（每个 rank kv_dim），
    # 足以占满 D；位置太短时 rank 上限是 kv_dim+1，测不出真实空间。
    base = torch.randn(1, 5, d, dtype=torch.float64)
    pos = 4

    def image_rank(y: "torch.Tensor", tol: float = 1e-8) -> Tuple[int, int, float]:
        """一批输入下，算子输出张成的子空间秩（= 它在自有空间里真正占满多少维）。"""
        mat = y.detach().reshape(-1, y.shape[-1]).numpy()
        svals = np.linalg.svd(mat, compute_uv=False)
        rank = int(np.sum(svals > tol * max(svals[0], 1e-12)))
        return rank, mat.shape[1], float(svals[-1])

    with torch.no_grad():
        xb = torch.randn(64, 5, d, dtype=torch.float64)
        embed_rank = int(np.linalg.matrix_rank(model.embedding.weight.detach().numpy(), tol=1e-8))
        norm_rank, norm_out, norm_smin = image_rank(blk.norm_attn(xb))
        attn_rank, attn_out, attn_smin = image_rank(blk.attn(xb)[0])
        ffn_rank, ffn_out, ffn_smin = image_rank(blk.ffn(xb))
        hidden_rank, hidden_out, hidden_smin = image_rank(blk.ffn.hidden(xb))
        head_rank, head_out, head_smin = image_rank(model.head(xb))
        gate_np = blk.res_attn.gate.detach().numpy()
        residual_rank = int(np.sum(np.abs(gate_np) > 1e-12))

    # 维度 3：五个 D 空间算子在同一探针下的输入梯度共线性
    def input_grad(fn) -> np.ndarray:
        x = base[0, pos].clone().requires_grad_(True)
        z = base.clone()
        z[0, pos] = x
        y = fn(z)[0, pos]
        probe = torch.randn_like(y)
        g, = torch.autograd.grad(y, x, grad_outputs=probe)
        return g.detach().numpy()

    stream0 = base.detach()
    audit_fns = [
        blk.norm_attn,
        lambda z: blk.attn(z)[0],
        blk.ffn,
        lambda z: blk.res_attn(stream0, z),
        lambda z: model.head(z),
    ]
    m_bwd = np.column_stack([input_grad(fn).ravel() for fn in audit_fns])
    bwd_vif, bwd_rank, bwd_smin = _vif(m_bwd)

    # 维度 4：6×6 参数交叉灵敏度（每个算子的输入固定）
    names = ["embedding", "norm_attn", "attn", "ffn", "res_attn", "head"]
    modules = [model.embedding, blk.norm_attn, blk.attn, blk.ffn, blk.res_attn, model.head]
    ids0 = torch.tensor([[3, 7, 11]])

    def outputs() -> List["torch.Tensor"]:
        return [
            model.embedding(ids0)[0],
            blk.norm_attn(base)[0],
            blk.attn(base)[0][0],
            blk.ffn(base)[0],
            blk.res_attn(base, base * 0.5)[0],
            model.head(base)[0],
        ]

    with torch.no_grad():
        outs0 = outputs()
        sens = np.zeros((6, 6))
        for j, target in enumerate(modules):
            saved = {n: p.detach().clone() for n, p in target.named_parameters()}
            for p in target.parameters():
                p.add_(0.05)
            pert = outputs()
            for i in range(6):
                sens[i, j] = float((pert[i] - outs0[i]).abs().max())
            for n, p in target.named_parameters():
                p.copy_(saved[n])
        off = sens[~np.eye(6, dtype=bool)]
        max_off = float(np.max(np.abs(off)))
        exact = int(np.sum(off == 0.0))
        min_diag = float(np.min(np.diag(sens)))

    # 维度 5：非平凡恒等/旁路消融（避免将串联主干简单置零导致输出恒等于 0 的平庸假象）
    ids_eval = torch.randint(0, v, (4, 12))
    with torch.no_grad():
        ref = model(ids_eval)[0].detach().numpy()
        ref_norm = max(float(np.linalg.norm(ref)), 1e-12)
        abl: Dict[str, float] = {}
        for kind in names:
            m2 = copy.deepcopy(model)
            with torch.no_grad():
                if kind == "embedding":
                    # 退化为各向同性均值嵌入（保留非零信号流，剥夺词元区分能力）
                    m2.embedding.weight.fill_(float(m2.embedding.weight.mean()))
                elif kind == "norm_attn":
                    # 恒等旁路消融：跳过 RMS 缩放并将位置旋转基底退化为恒等映射
                    for b in m2.blocks:
                        b.norm_attn.forward_norm_only = lambda z: z  # type: ignore[method-assign]
                        b.norm_ffn.forward = lambda z, offset=0: z  # type: ignore[method-assign]
                    m2.final_norm.forward = lambda z, offset=0: z  # type: ignore[method-assign]
                elif kind == "attn":
                    for b in m2.blocks:
                        for p in b.attn.parameters():
                            p.zero_()
                elif kind == "ffn":
                    for b in m2.blocks:
                        for p in b.ffn.parameters():
                            p.zero_()
                elif kind == "res_attn":
                    for b in m2.blocks:
                        b.res_attn.gate.zero_()
                        b.res_ffn.gate.zero_()
                elif kind == "head":
                    # 退化为秩-1 均值投射（避免全零置零产生恒等 1.0000 假象）
                    m2.head.weight.fill_(float(m2.head.weight.mean()))
                out = m2(ids_eval)[0].detach().numpy()
            abl[kind] = float(np.linalg.norm(ref - out) / ref_norm)

    return {
        "sibling_imports": _check_zero_imports(),
        "spaces": cfg.spaces(),
        "forward_ranks": {
            "embedding_table": (embed_rank, min(cfg.vocab_size, d)),
            "norm_position": (norm_rank, norm_out),
            "attention": (attn_rank, attn_out),
            "swiglu": (ffn_rank, ffn_out),
            "swiglu_hidden": (hidden_rank, hidden_out),
            "residual_stream": (residual_rank, d),
            "vocab_head": (head_rank, head_out),
        },
        "forward_sigma_min": {
            "norm_position": norm_smin, "attention": attn_smin, "swiglu": ffn_smin,
            "swiglu_hidden": hidden_smin, "vocab_head": head_smin,
        },
        "bwd_max_vif": bwd_vif, "bwd_rank": bwd_rank, "bwd_sigma_min": bwd_smin,
        "sensitivity_matrix": sens.tolist(),
        "max_off_diag": max_off, "exact_zero_count": exact, "min_diag": min_diag,
        "ablation_rel_change": abl, "min_ablation_rel_change": float(min(abl.values())),
    }


def _check_triton_attention(cfg: LLMHierarchyConfig) -> Dict[str, Any]:
    """A3b：融合注意力核 ↔ NumPy 解析引擎（fp64 位级 / fp32 单精度容差，含可学 omega 与 offset）。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    rng = np.random.default_rng(17)
    b, l = 2, max(cfg.flash_min_len + 8, 200)      # 非块对齐，且必须走融合核
    x_np = rng.normal(0.0, 1.0, (b, l, cfg.dim))
    go = rng.normal(0.0, 1.0, (b, l, cfg.dim))
    omega_np = rng.normal(0.0, 0.15, (cfg.pair_dim,))
    out: Dict[str, Any] = {"available": True}
    for label, dtype, ftol, gtol in (
        ("fp64", torch.float64, 1e-12, 1e-11),
        ("fp32", torch.float32, 3e-5, 1e-4),
    ):
        model = LLMHierarchyOperator(cfg).to(device="cuda", dtype=dtype).eval()
        blk = model.blocks[0]
        p_np = {k: getattr(blk.attn, k).detach().double().cpu().numpy()
                for k in ("w_q", "w_k", "w_v", "w_o")}
        y_np, c = np_causal_attention_forward(
            x_np, p_np["w_q"], p_np["w_k"], p_np["w_v"], p_np["w_o"], cfg,
            omega=omega_np, offset=3,
        )
        gx_np, gp_np = np_causal_attention_backward(go, c, cfg)
        x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        om = torch.tensor(omega_np, device="cuda", dtype=dtype, requires_grad=True)
        y, _ = blk.attn(x, omega=om, offset=3)
        y.backward(torch.tensor(go, device="cuda", dtype=dtype))
        entry = {
            "fwd_rel": _rel_err(y.detach().double().cpu().numpy(), y_np),
            "dx_rel": _rel_err(x.grad.double().cpu().numpy(), gx_np),
            "domega_rel": _rel_err(om.grad.double().cpu().numpy(), gp_np["omega"]),
        }
        for k in ("w_q", "w_k", "w_v", "w_o"):
            entry[f"d{k}_rel"] = _rel_err(
                getattr(blk.attn, k).grad.double().cpu().numpy(), gp_np[k])
        out[label] = entry
        assert entry["fwd_rel"] < ftol, (label, entry)
        assert max(v for k, v in entry.items() if k != "fwd_rel") < gtol, (label, entry)

    # A3c：核内 RoPE ↔「先查表旋转 q/k、再走核」，前向与 dQ/dK 都应重合
    b2, l2 = 2, max(cfg.flash_min_len + 8, 200)
    h, hk, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    for label, dtype, ftol, gtol in (
        ("fp64", torch.float64, 1e-12, 1e-11),
        ("fp32", torch.float32, 3e-5, 1e-4),
    ):
        torch.manual_seed(3)
        inv = _inv_freq_torch(cfg, dtype, torch.device("cuda"))
        q = torch.randn(b2, h, l2, hd, dtype=dtype, device="cuda", requires_grad=True)
        k = torch.randn(b2, hk, l2, hd, dtype=dtype, device="cuda", requires_grad=True)
        v = torch.randn(b2, hk, l2, hd, dtype=dtype, device="cuda", requires_grad=True)
        pos = torch.arange(l2, dtype=dtype, device="cuda")
        phi = pos[None, None, :, None] * inv[None, None, None, :]
        c, s = torch.cos(phi), torch.sin(phi)
        y_ref = triton_flash_attention(
            _rope_apply_torch(q, c, s), _rope_apply_torch(k, c, s), v)
        y_fused = triton_flash_attention_rope(q, k, v, inv_freq=inv)
        dq_r, dk_r = torch.autograd.grad(y_ref.square().mean(), (q, k))
        dq_f, dk_f = torch.autograd.grad(y_fused.square().mean(), (q, k))

        def _np(t):
            return t.detach().double().cpu().numpy()

        fused = {
            "fwd_rel": _rel_err(_np(y_fused), _np(y_ref)),
            "dq_rel": _rel_err(_np(dq_f), _np(dq_r)),
            "dk_rel": _rel_err(_np(dk_f), _np(dk_r)),
        }
        out.setdefault("fused_rope", {})[label] = fused
        assert fused["fwd_rel"] < ftol, (label, fused)
        assert max(fused["dq_rel"], fused["dk_rel"]) < gtol, (label, fused)
    return out


def benchmark_attention(iters: int = 20) -> Dict[str, Any]:
    """融合注意力 vs PyTorch eager（materialize L×L）的 fwd / fwd+bwd 耗时。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    B, H, HK, L, D = 8, 8, 4, 1024, 64
    out: Dict[str, Any] = {"available": True, "shape": {"B": B, "H": H, "L": L, "D": D}}

    def timeit(fn, rounds: int = 3):
        for _ in range(3):
            fn()
        best = float("inf")
        for _ in range(rounds):
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
            t0.record()
            for _ in range(iters):
                fn()
            t1.record()
            torch.cuda.synchronize()
            best = min(best, t0.elapsed_time(t1) / iters)
        return best

    for label, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        q = torch.randn(B, H, L, D, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(B, HK, L, D, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.randn(B, HK, L, D, device="cuda", dtype=dtype, requires_grad=True)
        rep = H // HK

        def eager(q=q, k=k, v=v, rep=rep):
            ke = k.repeat_interleave(rep, dim=1)
            ve = v.repeat_interleave(rep, dim=1)
            s = q @ ke.transpose(-1, -2) / math.sqrt(D)
            mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=q.device))
            p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
            return p @ ve

        def eager_bwd(q=q, k=k, v=v):
            g = torch.autograd.grad(eager(q, k, v).square().mean(), (q, k, v))
            return g

        def flash_bwd(q=q, k=k, v=v):
            o = triton_flash_attention(q, k, v)
            return torch.autograd.grad(o.square().mean(), (q, k, v))

        t_e = timeit(eager)
        t_f = timeit(lambda q=q, k=k, v=v: triton_flash_attention(q, k, v))
        t_eb = timeit(eager_bwd)
        t_fb = timeit(flash_bwd)

        # RoPE 融合：与「先查表旋转 q/k、再走核」这条旧路对比
        inv = torch.pow(
            torch.tensor(10000.0, dtype=torch.float32, device="cuda"),
            -2.0 * torch.arange(D // 2, dtype=torch.float32, device="cuda") / D,
        )

        def rope_torch(t, inv=inv):
            pos = torch.arange(t.shape[2], dtype=t.dtype, device=t.device)
            phi = pos[None, None, :, None] * inv.to(t.dtype)[None, None, None, :]
            return _rope_apply_torch(t, torch.cos(phi), torch.sin(phi))

        def split_rope(q=q, k=k, v=v, inv=inv):
            return triton_flash_attention(rope_torch(q, inv), rope_torch(k, inv), v)

        def fused_rope(q=q, k=k, v=v, inv=inv):
            return triton_flash_attention_rope(q, k, v, inv_freq=inv)

        def split_rope_bwd(q=q, k=k, v=v, inv=inv):
            o = split_rope(q, k, v)
            return torch.autograd.grad(o.square().mean(), (q, k, v))

        def fused_rope_bwd(q=q, k=k, v=v, inv=inv):
            o = fused_rope(q, k, v)
            return torch.autograd.grad(o.square().mean(), (q, k, v))

        t_sr = timeit(split_rope)
        t_fr = timeit(fused_rope)
        t_srb = timeit(split_rope_bwd)
        t_frb = timeit(fused_rope_bwd)
        out[label] = {
            "fwd_eager_ms": t_e, "fwd_flash_ms": t_f, "fwd_speedup": t_e / t_f,
            "fwd_bwd_eager_ms": t_eb, "fwd_bwd_flash_ms": t_fb, "fwd_bwd_speedup": t_eb / t_fb,
            "rope_split_ms": t_sr, "rope_fused_ms": t_fr, "rope_speedup": t_sr / t_fr,
            "rope_split_bwd_ms": t_srb, "rope_fused_bwd_ms": t_frb,
            "rope_bwd_speedup": t_srb / t_frb,
        }
    return out


def run_verification(verbose: bool = True, quick: bool = False) -> Dict[str, Any]:
    """逐算子三引擎等价、Gradcheck、五维正交审计与可训练性冒烟。"""
    cfg = _audit_config()
    np.random.seed(2026)
    report: Dict[str, Any] = {
        "config": {"dim": cfg.dim, "heads": cfg.n_heads, "kv_heads": cfg.n_kv_heads,
                   "ffn": cfg.ffn_dim, "vocab": cfg.vocab_size, "layers": cfg.n_layers,
                   "spaces": cfg.spaces()},
        "operators": _check_operator_equivalence(cfg),
        "model": _check_model_equivalence(cfg),
        "triton": _check_triton_equivalence(cfg),
        "kv_cache": _check_kv_cache(cfg),
        "triton_attention": _check_triton_attention(cfg),
    }
    if not quick:
        report["gradcheck"] = _check_gradcheck(cfg)
        report["training_smoke"] = _check_training_smoke(cfg)
    report["audit"] = _operator_audit(cfg)

    ops, model, tri, kv, aud = (
        report["operators"], report["model"], report["triton"],
        report["kv_cache"], report["audit"],
    )

    for name, entry in ops.items():
        assert entry["fwd_max_abs"] < 1e-13, (name, entry)
        for k, val in entry.items():
            if k != "fwd_max_abs":
                assert val < 1e-12, (name, k, val)
    assert model["fwd_max_abs"] < 1e-13 and model["grad_rel_max"] < 1e-11, model
    assert kv["numpy_attention"] < 1e-13 and kv["torch_attention"] < 1e-13, kv
    assert kv["torch_model"] < 1e-13, kv
    if tri.get("available"):
        assert tri["rmsnorm_fwd_max_abs"] < 1e-13, tri
        assert tri["norm_rope_fwd_max_abs"] < 1e-13 and tri["norm_rope_offset_max_abs"] < 1e-13, tri
        for k in ("rmsnorm_dx_rel", "rmsnorm_dgamma_rel",
                  "norm_rope_dx_rel", "norm_rope_dgamma_rel", "norm_rope_domega_rel",
                  "swiglu_fwd_max_abs", "swiglu_dgate_rel", "swiglu_dup_rel"):
            assert tri[k] < 1e-12, (k, tri[k])
    if not quick:
        assert report["gradcheck"]["param_rel_err"] < 1e-6, report["gradcheck"]
        assert report["gradcheck"]["embed_rel_err"] < 1e-6, report["gradcheck"]
        smoke = report["training_smoke"]
        assert smoke["loss_last"] < 0.5 * smoke["loss_first"], smoke

    assert not aud["sibling_imports"], aud["sibling_imports"]
    expect = {
        "embedding_table": min(cfg.vocab_size, cfg.dim),
        "norm_position": cfg.dim,
        "attention": cfg.dim,
        "swiglu": cfg.dim,
        "swiglu_hidden": cfg.ffn_dim,
        "residual_stream": cfg.dim,
        "vocab_head": min(cfg.vocab_size, cfg.dim),
    }
    for name, (rank, _) in aud["forward_ranks"].items():
        assert rank == expect[name], (name, rank, expect[name])
    assert aud["bwd_rank"] == 5, aud["bwd_rank"]
    assert aud["bwd_max_vif"] < 2.0, aud["bwd_max_vif"]
    assert aud["max_off_diag"] == 0.0, aud["max_off_diag"]
    assert aud["min_diag"] > 0.02, aud["min_diag"]
    assert aud["min_ablation_rel_change"] > 0.02, aud["ablation_rel_change"]

    if verbose:
        _print_report(report, cfg)
    return report


def _print_report(report: Dict[str, Any], cfg: LLMHierarchyConfig) -> None:
    ops, model, tri, kv, aud = (
        report["operators"], report["model"], report["triton"],
        report["kv_cache"], report["audit"],
    )
    gc = report.get("gradcheck")
    smoke = report.get("training_smoke")
    line = "=" * 84
    print(line)
    print("  LLM-HIERARCHY OPERATOR — 六算子 × 六空间 / 三引擎等价 / 五维正交审计")
    sp = cfg.spaces()
    print(f"  D={cfg.dim}  H={cfg.n_heads}  H_kv={cfg.n_kv_heads}  F={cfg.ffn_dim}  "
          f"V={cfg.vocab_size}  layers={cfg.n_layers}")
    print(f"  空间: token {sp['token']} | stream {sp['stream']} | head {sp['head']} | "
          f"kv {sp['kv']} | ffn {sp['ffn']} | logit {sp['logit']}")
    print(line)
    print("[A] 逐算子 NumPy ↔ PyTorch（双精度，前向 max|Δ| / 反向相对误差）")
    rows = [
        ("O0 embedding", "fwd_max_abs", ["dweight_rel"]),
        ("O1 norm_position", "fwd_max_abs", ["dx_rel", "dgamma_rel", "domega_rel"]),
        ("O2 attention", "fwd_max_abs", ["dx_rel", "dw_q_rel", "dw_k_rel", "dw_v_rel", "dw_o_rel"]),
        ("O3 swiglu", "fwd_max_abs", ["dx_rel", "dw_gate_rel", "dw_up_rel", "dw_down_rel"]),
        ("O4 residual", "fwd_max_abs", ["dupdate_rel", "dgate_rel"]),
        ("O5 vocab_head", "fwd_max_abs", ["dh_rel", "dweight_rel"]),
    ]
    for label, fk, gkeys in rows:
        entry = ops[label.split()[1]]
        gs = "  ".join(f"{k.split('_rel')[0][1:]} {entry[k]:.1e}" for k in gkeys)
        print(f"    {label:16s} fwd {entry[fk]:.2e}   {gs}")
    print(f"    整模型           fwd {model['fwd_max_abs']:.2e}   grad {model['grad_rel_max']:.2e}")
    print(f"    KV-Cache 逐 token (NumPy/Torch/整模型): {kv['numpy_attention']:.2e} / "
          f"{kv['torch_attention']:.2e} / {kv['torch_model']:.2e}")
    if tri.get("available"):
        print(f"    Triton fp64: rmsnorm fwd {tri['rmsnorm_fwd_max_abs']:.2e}, "
              f"dX {tri['rmsnorm_dx_rel']:.2e}, dγ {tri['rmsnorm_dgamma_rel']:.2e}")
        print(f"                 norm+rope fwd {tri['norm_rope_fwd_max_abs']:.2e}, "
              f"dX {tri['norm_rope_dx_rel']:.2e}, dγ {tri['norm_rope_dgamma_rel']:.2e}, "
              f"dω {tri['norm_rope_domega_rel']:.2e}")
        print(f"                 offset {tri['norm_rope_offset_max_abs']:.2e}; "
              f"swiglu fwd {tri['swiglu_fwd_max_abs']:.2e}, "
              f"dGate {tri['swiglu_dgate_rel']:.2e}, dUp {tri['swiglu_dup_rel']:.2e}")
    else:
        print("    Triton：不可用（无 CUDA/triton），已跳过")
    attn = report.get("triton_attention", {})
    if attn.get("available"):
        for label in ("fp64", "fp32"):
            e = attn[label]
            print(f"    Triton 注意力核 {label} (L={max(cfg.flash_min_len + 8, 200)} 非块对齐, 含可学 ω & offset): "
                  f"fwd {e['fwd_rel']:.2e}  dX {e['dx_rel']:.2e}  dω {e['domega_rel']:.2e}  "
                  f"dW {max(e[k] for k in e if k.startswith('dw')):.2e}")
        for label in ("fp64", "fp32"):
            f = attn.get("fused_rope", {}).get(label)
            if f:
                print(f"    核内 RoPE {label}（对照「先旋转再进核」）: fwd {f['fwd_rel']:.2e}  "
                      f"dQ {f['dq_rel']:.2e}  dK {f['dk_rel']:.2e}")
    if gc:
        print(f"[B] 中心差分 Gradcheck (eps=1e-6): 参数 {gc['param_rel_err']:.2e}  "
              f"嵌入表 {gc['embed_rel_err']:.2e}")
    if smoke:
        print(f"[C] 可训练性冒烟（{smoke['steps']} 步 AdamW）: loss {smoke['loss_first']:.4f} → "
              f"{smoke['loss_last']:.4f}")
    print("[D] 五维正交独立性审计（六个算子、六个空间）")
    print(f"    Dim1 零同级依赖                    : {len(aud['sibling_imports'])} 个 (PASS)")
    print("    Dim2 算子像空间满秩（各自空间，一批输入下输出张成的秩）:")
    for name, (rank, out) in aud["forward_ranks"].items():
        smin = aud["forward_sigma_min"].get(name)
        smin_s = f"  σ_min={smin:.3e}" if smin is not None else ""
        print(f"         {name:16s} {rank}/{out}{smin_s}")
    print(f"    Dim3 反向输入雅可比                : {aud['bwd_rank']}/5 算子, "
          f"σ_min={aud['bwd_sigma_min']:.3f}, Max VIF={aud['bwd_max_vif']:.4f} (< 2.0)")
    print(f"    Dim4 6×6 参数交叉灵敏度            : 非对角精确 0 计数 {aud['exact_zero_count']}/30, "
          f"min diag={aud['min_diag']:.4f}")
    for row in aud["sensitivity_matrix"]:
        print("         [" + "  ".join(f"{x:.2e}" for x in row) + "]")
    print("    Dim5 留一法消融（置零参数的 logits 相对偏离 ‖Δ‖/‖logits‖）:")
    for k, val in aud["ablation_rel_change"].items():
        print(f"         drop {k:12s} Δrel = {val:.4f}")
    print(line)
    print("  ALL CHECKS PASSED — 六个算子在六个空间里满秩、正交、不可替代。")
    print(line)


def benchmark_fusion(cfg: Optional[LLMHierarchyConfig] = None, iters: int = 50) -> Dict[str, Any]:
    """比较融合核与 PyTorch eager 的耗时（fp32，GPU；无 GPU 返回 available=False）。"""
    if not (HAS_TORCH and HAS_TRITON and torch.cuda.is_available()):
        return {"available": False}
    cfg = cfg or LLMHierarchyConfig(dim=1024, n_heads=8, n_kv_heads=8, ffn_dim=2752, n_layers=1)
    b, l, d, f = 8, 1024, cfg.dim, cfg.ffn_dim
    x = torch.randn(b * l, d, device="cuda")
    gamma = torch.randn(d, device="cuda").abs() + 0.5
    omega = torch.randn(cfg.pair_dim, device="cuda")
    gate = torch.randn(b * l, f, device="cuda")
    up = torch.randn(b * l, f, device="cuda")

    def timeit(fn, rounds: int = 3):
        for _ in range(5):
            fn()
        best = float("inf")
        for _ in range(rounds):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            best = min(best, start.elapsed_time(end) / iters)
        return best

    x3 = x.view(b, l, d)
    inv = _inv_freq_torch(cfg, torch.float32, x.device)
    pos = torch.arange(l, dtype=torch.float32, device=x.device)

    def eager_norm_only():
        return x3 / torch.sqrt(x3.pow(2).mean(-1, keepdim=True) + cfg.eps) * gamma

    def eager_norm_rope():
        h = eager_norm_only()
        theta = inv * torch.exp(omega)
        phi = pos[:, None] * theta[None, :]
        c = torch.cos(phi)[None, :, None, :]
        s = torch.sin(phi)[None, :, None, :]
        t = h.view(b, l, cfg.n_heads, cfg.head_dim)
        e, o = t[..., 0::2], t[..., 1::2]
        return torch.stack((e * c - o * s, e * s + o * c), -1).flatten(-2)

    t_eager_norm = timeit(eager_norm_only)
    t_eager_full = timeit(eager_norm_rope)
    t_fused_norm = timeit(lambda: triton_norm_rope_forward(x3, gamma, omega, cfg))
    t_eager_glu = timeit(lambda: F.silu(gate) * up)
    t_fused_glu = timeit(lambda: triton_swiglu_forward(gate, up))
    return {
        "available": True,
        "shape": {"rows": b * l, "dim": d, "ffn": f},
        "norm_only_eager_ms": t_eager_norm,
        "norm_rope_eager_ms": t_eager_full,
        "norm_rope_fused_ms": t_fused_norm,
        "norm_rope_speedup": t_eager_full / t_fused_norm,
        "swiglu_eager_ms": t_eager_glu,
        "swiglu_fused_ms": t_fused_glu,
        "swiglu_speedup": t_eager_glu / t_fused_glu,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LLM 全层次可微算子：逐算子等价验证与五维正交审计")
    parser.add_argument("--json", action="store_true", help="只输出 JSON 报告")
    parser.add_argument("--quick", action="store_true", help="跳过中心差分与训练冒烟")
    parser.add_argument("--bench", action="store_true", help="附加融合核基准")
    args = parser.parse_args(argv)

    report = run_verification(verbose=not args.json, quick=args.quick)
    if args.bench:
        bench = benchmark_fusion()
        bench_attn = benchmark_attention()
        report["benchmark"] = bench
        report["benchmark_attention"] = bench_attn
        if not args.json and bench.get("available"):
            print(f"[E] 融合核基准（{bench['shape']}）")
            print(f"    RMSNorm+RoPE  eager {bench['norm_rope_eager_ms']:.3f} ms → "
                  f"fused {bench['norm_rope_fused_ms']:.3f} ms  ({bench['norm_rope_speedup']:.2f}×)")
            print(f"    SwiGLU gate   eager {bench['swiglu_eager_ms']:.3f} ms → "
                  f"fused {bench['swiglu_fused_ms']:.3f} ms  ({bench['swiglu_speedup']:.2f}×)")
    if args.bench and bench_attn.get("available"):
        print(f"[F] 融合注意力基准（{bench_attn['shape']}，因果 + GQA）")
        for label in ("fp16", "fp32"):
            e = bench_attn[label]
            print(f"    {label}  fwd  {e['fwd_eager_ms']:.3f} → {e['fwd_flash_ms']:.3f} ms "
                  f"({e['fwd_speedup']:.2f}×)    fwd+bwd {e['fwd_bwd_eager_ms']:.3f} → "
                  f"{e['fwd_bwd_flash_ms']:.3f} ms ({e['fwd_bwd_speedup']:.2f}×)")
            print(f"    {label}  RoPE 融合 {e['rope_split_ms']:.3f} → {e['rope_fused_ms']:.3f} ms "
                  f"({e['rope_speedup']:.2f}×)  fwd+bwd {e['rope_split_bwd_ms']:.3f} → "
                  f"{e['rope_fused_bwd_ms']:.3f} ms ({e['rope_bwd_speedup']:.2f}×)")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
