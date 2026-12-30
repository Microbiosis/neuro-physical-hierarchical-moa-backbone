#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13 域 14 算子 7 阶段 4 地层 · 机制动画 —— 数据采集

数据全部来自真实前向 / 反向 / 计时，无随机生成的假数据。
有 CUDA 时自动切 T4 真实尺度（d_model=256 / L=128 / B=4），并追加逐算子时延；
无 CUDA 时退到小配置（仅本地开发调试）。

用法：
    python archive/build_film_requires_unified.py capture     # 采数据 -> viz/data.npz
    python archive/build_film_requires_unified.py render      # 出帧 + 合成 -> v12_mechanism.mp4
    python archive/build_film_requires_unified.py all
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "hybrid_moa_vl_operator_suite"))
DATA = os.path.join(REPO, "viz", "data.npz")
os.makedirs(HERE, exist_ok=True)

GPU = False
try:
    import torch

    GPU = torch.cuda.is_available()
except Exception:  # noqa: BLE001
    torch = None

if GPU:
    CFG = dict(d_model=256, n_heads=8, n_layers=2, num_proposers=3, top_k_proposers=2,
               num_vacuum_modes=64, num_cross_modal_anchors=64, num_local_groups=16,
               local_rank=16, num_isa_anchors=64, num_extra_dims=7, num_tulpas=4,
               num_dream_anchors=64)
    B, L = 4, 128
else:
    CFG = dict(d_model=64, n_heads=4, n_layers=1, num_proposers=3, top_k_proposers=2,
               num_vacuum_modes=16, num_cross_modal_anchors=16, num_local_groups=4,
               local_rank=2, num_isa_anchors=16, num_extra_dims=3, num_tulpas=2,
               num_dream_anchors=16)
    B, L = 2, 24
D = CFG["d_model"]

# 14 个领域算子（顺序 = 片中编号，与五维审计的 DOMAIN_OPERATOR_NAMES 一致）
OPS = [
    ("VacuumZPE", "vacuum_zpe_fluctuation_operators", "VacuumZPEFluctuationConfig",
     "VacuumZPEFluctuationOp"),
    ("ParityBaryogenesis", "baryogenesis_parity_operators", "ParityBaryogenesisConfig",
     "ParityBaryogenesisAsymmetryOp"),
    ("Supermembrane", "supermembrane_spacetime_operators", "SupermembraneSpacetimeConfig",
     "SupermembraneSpacetimeOp"),
    ("QuantumTidal", "quantum_tidal_operators", "QuantumTidalConfig", "QuantumTidalFluctuationOp"),
    ("QuantumResource", "quantum_resource_phasing_operators", "QuantumResourcePhasingConfig",
     "QuantumResourcePhasingOp"),
    ("SpinalCord", "spinal_cord_pathway_operators", "SpinalCordPathwayConfig",
     "SpinalCordPathwayOp"),
    ("CorticospinalChaos", "corticospinal_chaotic_operators", "CorticospinalChaoticConfig",
     "CorticospinalChaoticPathwayOp"),
    ("DissociativeTrauma", "dissociative_trauma_neuro_operators", "DissociativeTraumaConfig",
     "DissociativeTraumaNeuroOp"),
    ("CrossModalVL", "moa_operators", None, "CrossModalVisionLanguageFusionSubOp"),
    ("CorticalDendritic", "neuro_nonlinear_operators", "NeuroNonlinearConfig",
     "NonlinearDendriticNeuroOp"),
    ("SynapticDeltaOja", "local_self_modifying_operators", "LocalSelfModConfig",
     "LocalNonlinearSelfModifyingOp"),
    ("Tulpa", "tulpa_neuro_operators", "TulpaNeuroConfig", "TulpaNeuroCognitiveOp"),
    ("Sleep", "sleep_subconscious_neuro_operators", "SleepSubconsciousConfig",
     "SleepSubconsciousNeuroOp"),
    ("CPUGPU", "cpu_gpu_self_bootstrapping_operators", "CPUGPUSelfBootstrappingConfig",
     "CPUGPUSelfBootstrappingOp"),
]


def build_op(idx, dev="cpu", cfg=None):
    import importlib

    cfg = CFG if cfg is None else cfg
    _name, mod_name, cfg_name, op_name = OPS[idx]
    mod = importlib.import_module("hybrid_moa_vl_operator_suite." + mod_name)
    if cfg_name is None:
        op = getattr(mod, op_name)(d_model=cfg["d_model"], num_anchors=cfg["num_cross_modal_anchors"])
    else:
        config = getattr(mod, cfg_name)
        kwargs = {k: v for k, v in cfg.items() if k in config.__dataclass_fields__}
        op = getattr(mod, op_name)(config(**kwargs))
    return op.to(dev)


def capture():
    from archive.bench_end2end_requires_unified import DomainStack

    dev = "cuda" if GPU else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(11)
    layer = DomainStack(**CFG).to(dev).eval()
    xt = torch.tensor(rng.standard_normal((B, L, D)) * 0.5, device=dev,
                      dtype=torch.float32, requires_grad=True)
    y_t, aux, diag = layer(xt, capture=True)
    (y_t.square().mean() + aux).backward()
    out = {"torch_grad_norm": float(xt.grad.norm()), "torch_act": y_t.detach().cpu().numpy(),
           "torch_params": sum(p.numel() for p in layer.parameters()), "np_x_in": xt.detach().cpu().numpy()}
    for key, value in diag.items():
        if np.isscalar(value):
            out["diag_" + key] = float(value)
        elif torch.is_tensor(value):
            prefix = "diag_" if value.ndim == 0 else "np_"
            out[prefix + key] = value.detach().cpu().numpy()
    with torch.no_grad():
        shock = xt.detach().clone()
        shock[:, 0, :] += 50.0
        _, _, shocked = layer(shock, capture=True)
        out["np_g_shut_shock"] = shocked["g_shut_gate"].cpu().numpy()
        for key in ("y_consolidated", "trauma_out"):
            out["np_" + key + "_shock"] = shocked[key].cpu().numpy()
        vac = layer.before[0]
        q, p = (v.reshape(B, L, vac.n_heads, vac.d_head) for v in vac.in_proj(xt).chunk(2, -1))
        modes = vac.vacuum_modes.reshape(-1, vac.n_heads, vac.d_head)
        scale = vac.d_head ** -0.5
        emit = (torch.einsum("rhd,blhd->bhrl", modes, (q + p) / 2) * scale).softmax(-1)
        boson = torch.einsum("bhrl,blhd->bhrd", emit, p)
        attn = (torch.einsum("blhd,bhrd->bhlr", q, boson) * scale).softmax(-1)
        out["vac_attn_abs"] = attn.mean(1).cpu().numpy()
        sleep = layer.after[1]
        wake, memory = sleep.in_proj(diag["sleep_input"]).chunk(2, -1)
        heads, depth = sleep.n_heads, sleep.d_head
        wh = wake.reshape(B, L, heads, depth)
        mh = memory.reshape_as(wh)
        anchors = sleep.dream_anchors.reshape(-1, heads, depth)
        pool = (torch.einsum("rhd,blhd->bhrl", anchors, (wh + mh) / 2) * depth**-.5).softmax(-1)
        dream = torch.einsum("bhrl,blhd->bhrd", pool, mh)
        read = (torch.einsum("blhd,bhrd->bhlr", wh, dream) * depth**-.5).softmax(-1)
        mixed = torch.einsum("bhlr,bhrd->blhd", read, dream).reshape(B, L, D)
        drive = wake.square() + sleep.config.gamma_rem * mixed.square() - sleep.theta_sleep
        gate = torch.sigmoid(sleep.kappa_vlpo * drive)
        eps = sleep.config.eps_glymph
        out["dream_attn_bc"] = read.mean(1).cpu().numpy()
        out["np_sleep_x_wake"] = wake.cpu().numpy()
        out["np_sleep_w_glymph"] = (1 - gate * eps / (wake.square() + eps)).cpu().numpy()
    if GPU:
        out["gpu_name"] = np.array([torch.cuda.get_device_name(0)])
        out["gpu_mem_gb"] = np.array([torch.cuda.max_memory_allocated() / 1e9])

    # ---- 3) 每算子前向+反向时延（GPU 真实尺度） ----
    lat, par, names = [], [], []
    if torch is not None:
        dev = "cuda" if GPU else "cpu"
        xin = torch.randn(B, L, D, device=dev)
        for i, (name, *_r) in enumerate(OPS):
            try:
                op = build_op(i, dev)
            except Exception as e:  # noqa: BLE001
                print(f"    [timing] {name} 构造失败：{e}", flush=True)
                continue
            n_par = sum(p.numel() for p in op.parameters()) if hasattr(op, "parameters") else 0
            try:
                for _ in range(3):
                    t = xin.clone().requires_grad_(True)
                    r = op(t)
                    (r[0] if isinstance(r, tuple) else r).float().pow(2).mean().backward()
                if GPU:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                reps = 5
                for _ in range(reps):
                    t = xin.clone().requires_grad_(True)
                    r = op(t)
                    (r[0] if isinstance(r, tuple) else r).float().pow(2).mean().backward()
                if GPU:
                    torch.cuda.synchronize()
                lat.append((time.perf_counter() - t0) / reps * 1000.0)
                par.append(float(n_par))
                names.append(name)
            except Exception as e:  # noqa: BLE001
                print(f"    [timing] {name} 跳过：{e}", flush=True)
        out["timing_names"] = np.array(names)
        out["timing_ms"] = np.array(lat)
        out["timing_params"] = np.array(par)

    # ---- 4) 14×14 参数交叉灵敏雅可比（复用上游审计同一函数，口径一致） ----
    try:
        from tests.audit.operator_independence_verification import (
            evaluate_all_14_domain_operators_independently as eval_ops)

        xs = np.random.default_rng(2026).standard_normal((8, 24, 32)) * 0.7
        gs = np.random.default_rng(7).standard_normal((8, 24, 32))
        base, _ = eval_ops(xs, gs, 2026, -1)
        J = np.zeros((len(base), len(base)))
        for j in range(len(base)):
            oj, _ = eval_ops(xs, gs, 2026, j)
            for i in range(len(base)):
                J[i, j] = float(np.max(np.abs(oj[i] - base[i])))
        out["jacobian"] = J
        out["jacobian_names"] = np.array([n for n, *_r in OPS][:J.shape[0]])
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("未能采集动画所需的交叉灵敏度矩阵") from e

    def _bound(op_idx, scales=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)):
        op = build_op(op_idx)
        is_torch = torch is not None and isinstance(op, torch.nn.Module)
        ins, outs = [], []
        for sc_ in scales:
            xs_ = rng.standard_normal((1, L, D)) * sc_
            xin_ = torch.from_numpy(xs_).float() if is_torch else xs_
            r = op(xin_)
            yv = r[0] if isinstance(r, tuple) else r
            outs.append(float(torch.linalg.norm(yv).item()) if is_torch
                       else float(np.linalg.norm(np.asarray(yv))))
            ins.append(float(np.linalg.norm(xs_)))
        return np.array(ins), np.array(outs)

    for idx, tag in [(0, "vac"), (6, "chaos"), (7, "trauma"), (12, "sleep")]:
        try:
            i_, o_ = _bound(idx)
            out[f"bound_in_{tag}"] = i_
            out[f"bound_out_{tag}"] = o_
        except Exception as e:  # noqa: BLE001
            print(f"    [bound {tag}] 跳过：{e}", flush=True)

    # ---- 5) DeltaOja persistent kernel 的 launch 数（结构性事实） ----
    out["oja_launches_eager"] = np.array([L * CFG["num_local_groups"]])
    out["oja_launches_persistent"] = np.array([1])

    if len(names) != len(OPS):
        raise RuntimeError(f"计时仅覆盖 {len(names)} / {len(OPS)} 个算子，未写出不完整数据")
    np.savez_compressed(DATA, **out)
    print(f"[capture] saved {DATA}  ({len(out)} arrays, GPU={GPU})")
    for k in ("timing_ms", "jacobian", "np_qrp_out"):
        if k in out:
            print(f"    {k}: {np.asarray(out[k]).shape}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "render", "all"), default="all", nargs="?")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gif-fallback", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        from archive.bench_end2end_requires_unified import smoke
        state = smoke()
        if not {"active_weights", "proposals_raw", "g_shut_gate", "boot_out"} <= state.keys():
            raise RuntimeError("缺少动画所需的阶段输出")
    else:
        if args.action in ("capture", "all"):
            capture()
        if args.action in ("render", "all"):
            from viz import render_film
            render_film.main(gif_fallback=args.gif_fallback)
