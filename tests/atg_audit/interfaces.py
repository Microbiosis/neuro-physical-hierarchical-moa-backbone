"""用具有明确索引含义的成对输入检查前向、伴随和接口边界。"""

from __future__ import annotations

import math

import numpy as np
import torch

import hybrid_moa_vl_operator_suite as ops
from hybrid_moa_vl_operator_suite.moa_triton_kernels import moa_triton_kernels as kernels
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    cross_modal_semigroup as cm,
    hybrid_interleaved_operator as inter,
    schrodinger_wpdu_operators as wp,
)


@torch.no_grad()
def additive_mask(device: str) -> dict:
    model = ops.LLMHierarchyOperator(ops.LLMHierarchyConfig(
        dim=16, n_heads=4, n_kv_heads=2, ffn_dim=32, vocab_size=32,
        n_layers=2, use_triton=False)).double().to(device).eval()
    ids = torch.arange(32, device=device).reshape(-1, 4)
    rows = {}
    for bias in (0., -2., 3., -math.inf):
        mask = torch.zeros_like(ids, dtype=torch.double)
        mask[:, 0] = bias
        logits = model(ids, attention_mask=mask)[0][:, -1]
        new = model.generate(ids, max_new_tokens=1, attention_mask=mask, greedy=True)[:, -1]
        ref = logits.argmax(-1)
        top = logits.topk(2).values
        rows[str(bias)] = {"forward_argmax": ref.tolist(), "generated": new.tolist(),
                           "mismatches": int((ref != new).sum()),
                           "min_margin": float((top[:, 0] - top[:, 1]).min())}
    return rows


def batch_state() -> dict:
    """合法对照与误将一行缓存交给两行输入的情况。只测试主机端。"""
    model = ops.NBSCOperator().double()
    state = model.initial_state(2)
    drive = torch.zeros_like(state.voltage)
    load = torch.zeros_like(state.fiber_reference)
    rows = {}
    for name in ("resource", "activation", "angle", "velocity"):
        term = getattr(state, name).clone().requires_grad_()
        row = {}
        for kind, val in (("paired", term), ("one_row", term[:1])):
            try:
                next_state = model(state._replace(**{name: val}), drive, load).state
                loss = getattr(next_state, name)[1].sum()
                grad, = torch.autograd.grad(loss, term)
                row[kind] = float(grad[0].abs().max())
            except (ValueError, RuntimeError) as error:
                row[kind] = type(error).__name__
        rows[name] = row
    return rows


def local_pole(device: str) -> dict:
    """用合法尺寸和有限权重固定 z=1，从两侧逼近 Oja 分母零点。"""
    model = ops.LocalNonlinearSelfModifyingOp(ops.LocalSelfModConfig(
        d_model=2, num_local_groups=2, local_rank=1)).double().to(device)
    with torch.no_grad():
        model.w_base.fill_(1)
        model.u_gen_weight.zero_()
        model.v_gen_weight.fill_(1)
    rows = {}
    for lam in (0.15, -0.999, -1.0, -1.001):
        with torch.no_grad():
            model.lambda_oja.fill_(lam)
        x = torch.ones((1, 1, 2), dtype=torch.float64, device=device, requires_grad=True)
        y = model(x)[0]
        grad, = torch.autograd.grad(y.sum(), x)
        rows[str(lam)] = {"finite_output": bool(y.isfinite().all()),
                          "finite_input_grad": bool(grad.isfinite().all())}
    return rows


def newton(device: str) -> dict:
    """同设备比较逐步求导与隐式求导。中心差分对准真正执行的有限步映射。"""
    rows = {}
    for iters in (1, 2, 8):
        model = ops.ImplicitFixedPointRooflineBlock(ops.ImplicitFixedPointRooflineConfig(
            d_model=2, num_pairs=1, max_newton_iters=iters)).double().to(device)
        x = torch.tensor([[[3., -2.]]], dtype=torch.double, device=device, requires_grad=True)
        a = model.alpha_raw.detach().sigmoid()
        raw = torch.stack([model.gpp_raw, model.gpq_raw, model.gqp_raw, model.gqq_raw]).detach()
        gamma = model.rho_max * raw.reshape(2, 2) / torch.sqrt(1 + raw.square().sum())
        for fused in ([False, True] if device == "cuda" else [False]):
            def solve(v):
                return torch.cat(model.solve_equilibrium(v[..., :1], v[..., 1:], use_triton=fused), -1)

            y = solve(x)
            gradient, = torch.autograd.grad(y[..., 0].sum(), x)
            with torch.no_grad():
                residual = y - a * (x + y.tanh() @ gamma.T)
                deltas = []
                for h in (1e-4, 1e-5, 1e-6):
                    basis = h * torch.eye(2, dtype=x.dtype, device=device).view(2, 1, 2)
                    fd = (solve(x + basis) - solve(x - basis))[:, 0, 0] / (2 * h)
                    deltas.append(float((fd - gradient.flatten()).abs().max()))
                rows[f"{iters}_{'ift' if fused else 'unrolled'}"] = {
                    "value": y.flatten().tolist(), "grad_first": gradient.flatten().tolist(),
                    "max_fd_errors": deltas, "residual": float(residual.abs().max())}
    return rows


def router(device: str) -> dict:
    # 三条不同内容的支路同分，不能用三条相同的零向量来观察分配差异。
    x = np.eye(3)[None, :, None, :]
    scores = np.zeros((1, 1, 3))
    gamma = np.ones(3)
    scale = np.ones((3, 3))
    tie, report = kernels.TritonTileSimulator.simulate_persistent_norm_sparse_topk_megakernel(
        x, gamma, scale, scores, top_k=1, bytes_per_elem=8)
    rows = {"simulator": tie.flatten().tolist(), "modeled_bytes": report.triton_fused_hbm_bytes,
            "all_active_io_bytes": int(x.nbytes + tie.nbytes)}
    if device == "cuda":
        def tensor(a):
            return torch.as_tensor(a, device=device)

        p, g, s = map(tensor, (x, gamma, scale))
        top_values, ids = tensor(scores).topk(1)
        sparse = kernels.launch_persistent_moa_megakernel_triton
        out = sparse(p, g, s, ids, top_values.softmax(-1))
        rows["topk_one"] = out.flatten().tolist()
        full_idx = torch.arange(3, device=device).reshape(1, 1, 3)
        full = sparse(p, g, s, full_idx, tensor(scores).softmax(-1))
        rows["three_slot_max_error"] = float((full - tensor(tie)).abs().max())
        # 只测试范围内的索引。重复选择同一条支路时，反向应按同一地址相加。
        for name, idx in (("unique", [0, 1]), ("duplicate", [0, 0])):
            ids = torch.tensor([[idx]], device=device)
            w = torch.tensor([[[.25, .75]]], device=device, dtype=p.dtype)
            raw = p.clone().requires_grad_()
            norm = raw * (raw.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            ref = (norm[:, idx, 0] * w[:, 0, :, None]).sum(1, keepdim=True)
            grad, = torch.autograd.grad(ref.sum(), raw)
            y = sparse(p, g, s, ids, w)
            dp, *_ = kernels._launch_persistent_moa_megakernel_bwd_triton(
                torch.ones_like(y), p, g, s, ids, w)
            rows[name] = {"output_error": float((ref.detach() - y).abs().max()),
                          "grad_error": float((grad - dp).abs().max())}
    return rows


def common_support() -> dict:
    a = np.diag([1., 1., 1., 0.])
    b = np.diag([1., 1., 0., 1.])
    h = np.eye(4)
    h[0, 2] = 1.
    # 同时作可逆合同变换，另用满秩对照排除广义特征值求解本身的影响。
    rows = {}
    for name, pair in (("partial", (a, b)), ("full", (a + np.eye(4), b + np.eye(4)))):
        for change, mat in (("original", np.eye(4)), ("shear", h)):
            info = cm.cross_modal_align_loss_np(*(mat @ g @ mat.T for g in pair))
            rows[f"{name}_{change}"] = {key: info[key] for key in
                ("total_loss", "common_rank", "rank_a", "rank_b", "rank_mismatch")}
    return rows


def wave_readout() -> dict:
    """固定输入、混合矩阵与标量损失方向，仅打破读出对称性。"""
    x = torch.randn((2, 8, 8), dtype=torch.double)
    dy = torch.randn_like(x)
    rows = {}
    for layer in (wp.WPDUOperator(wp.WPDUConfig(d_model=8)),
                  wp.SchrodingerWPDUBlock(wp.SchrodingerWPDUConfig(d_model=8))):
        layer = layer.double().eval()
        for bias in (0., 1.):
            with torch.no_grad():
                layer.stream_readout_logits[0] = bias
            out = layer(x)
            grad = torch.autograd.grad((out.y * dy).sum(),
                                       (layer.m_static, layer.m_dyn_proj.weight,
                                        layer.stream_readout_logits))
            rows[f"{type(layer).__name__}_{int(bias)}"] = {
                "static": float(grad[0].norm()), "dynamic": float(grad[1].norm()),
                "readout": float(grad[2].norm()),
                "column_error": float((out.mix_matrix.detach().sum(-2) - 1).abs().max())}
    return rows


@torch.no_grad()
def interleaving() -> dict:
    layer = inter.HybridInterleavedBlock(inter.HybridInterleavedConfig(
        embed_dim=4, block_size=4, top_k=2)).double().eval()
    x = torch.randn((1, 8, 4), dtype=torch.complex128)
    ref = layer(x)
    rows = {}
    for cut in (2, 4):
        y = x.clone()
        y[:, cut:] *= -1
        y[:, cut:, 0] += 1.
        alt = layer(y)
        rows[str(cut)] = {
            name: float((getattr(ref, name)[:, :cut] - getattr(alt, name)[:, :cut]).abs().max())
            for name in ("kv_branch", "unitary_branch", "output")}
    return rows
