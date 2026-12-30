#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端任务基准：7 阶段 14 算子栈 vs 仅 Stage III 三柱 vs 纯底座

这是此前完全缺失的一环——五维独立性审计只证明「14 个算子互不干扰」，
不证明「合起来有用」。本脚本用真实任务（SST-2 情感分类，真实语义标签）
给出 held-out 准确率。

三个变体（同底座、同数据、同种子、同头、同优化器）：
  A  full    : DomainStack（以现有 14 个算子重组的基准模型）
  B  cortex  : 仅 Stage III（MoA 注意力 + 3 个异构新皮层柱 + 聚合 + 迭代精炼）
  C  base    : 纯底座（冻结编码器 → mean-pool → 分类头）

底座冻结，只训练算子栈 + 分类头 —— 这样比较的是「算子栈本身带来什么」。

用法：
    python archive/bench_end2end_requires_unified.py --epochs 2 --train-size 20000 --batch 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "hybrid_moa_vl_operator_suite"))

from hybrid_moa_vl_operator_suite.moa_operators import (  # noqa: E402
    CrossProposalAggregatorOp, CrossModalVisionLanguageFusionSubOp, MixtureOfAttentionOp,
    MoAOperatorConfig)
from hybrid_moa_vl_operator_suite.neuro_nonlinear_operators import (  # noqa: E402
    NeuroNonlinearConfig, NonlinearDendriticNeuroOp)
from hybrid_moa_vl_operator_suite.local_self_modifying_operators import (  # noqa: E402
    LocalSelfModConfig, LocalNonlinearSelfModifyingOp)
from hybrid_moa_vl_operator_suite.moa_operators import RMSNorm  # noqa: E402


# ------------------------------------------------------------------ 模型 ------
class CortexOnlyStack(nn.Module):
    """只保留 Stage III：MoA 注意力 + 3 个异构新皮层柱 + 聚合 + 迭代精炼。"""

    def __init__(self, d_model: int = 768, n_heads: int = 12, num_anchors: int = 16,
                 num_groups: int = 16, local_rank: int = 4, refinement: int = 2,
                 top_k: int = 2):
        super().__init__()
        self.refinement = max(int(refinement), 1)
        self.moa_cfg = MoAOperatorConfig(d_model=d_model, n_heads=n_heads,
                                         num_proposers=3, top_k_proposers=top_k, aggregator_mode="sparse_router",
                                         num_cross_modal_anchors=num_anchors)
        self.attn_norm = RMSNorm(d_model, eps=1e-6)
        self.mo_attention = MixtureOfAttentionOp(self.moa_cfg)
        self.col_norm = RMSNorm(d_model, eps=1e-6)
        self.col0 = CrossModalVisionLanguageFusionSubOp(d_model=d_model, num_anchors=num_anchors)
        self.col1 = NonlinearDendriticNeuroOp(NeuroNonlinearConfig(d_model=d_model, n_heads=n_heads))
        self.col2 = LocalNonlinearSelfModifyingOp(LocalSelfModConfig(
            d_model=d_model, num_local_groups=num_groups, local_rank=local_rank))
        self.branch_norm = RMSNorm(d_model, eps=1e-6)
        self.branch_scale = nn.Parameter(torch.ones(1, 3, 1, d_model))
        self.aggregator = CrossProposalAggregatorOp(self.moa_cfg)

    def forward(self, x, capture=False):
        attn_out, _ = self.mo_attention(self.attn_norm(x))
        h_attn = x + attn_out
        h = h_attn
        aux_total = torch.zeros((), device=x.device, dtype=x.dtype)
        metrics = {}
        for _ in range(self.refinement):
            s3 = self.col_norm(h)
            c0 = self.col0(s3)
            c1, d1 = self.col1(s3)
            c2, d2 = self.col2(s3)
            props = torch.stack([c0, c1, c2], dim=1)
            props = self.branch_norm(props) * self.branch_scale
            syn, step_aux, metrics = self.aggregator(s3, props)
            if capture:
                router = self.aggregator
                logits = torch.einsum("bld,bnld->bln", router.router_query(s3) * s3.size(-1)**-0.5,
                                      router.router_key(props))
                threshold = logits.topk(router.top_k, dim=-1).values[..., -1:]
                above = logits > threshold + 1e-12
                tied = (logits - threshold).abs() <= 1e-12
                share = (router.top_k - above.sum(-1, keepdim=True)) / tied.sum(-1, keepdim=True).clamp_min(1)
                weights = (above + share * tied) * (logits - logits.amax(-1, keepdim=True)).exp()
                metrics["active_weights"] = weights / weights.sum(-1, keepdim=True)
                metrics["proposals_raw"] = torch.stack([c0, c1, c2], dim=1)
            h = h_attn + syn
            aux_total = aux_total + step_aux
        return h, aux_total / self.refinement, metrics


class DomainStack(nn.Module):
    """以现有算子组合的基准。各阶段的状态可供动画采集，默认不持有。"""

    def __init__(self, **cfg):
        super().__init__()
        import importlib as _imp; build_op = _imp.import_module('archive.build_film_requires_unified').build_op

        self.before = nn.ModuleList(build_op(i, cfg=cfg) for i in range(8))
        self.cortex = CortexOnlyStack(cfg["d_model"], cfg["n_heads"],
                                      cfg["num_cross_modal_anchors"], cfg["num_local_groups"],
                                      cfg["local_rank"], cfg.get("num_refinement_steps", 2),
                                      cfg["top_k_proposers"])
        self.after = nn.ModuleList(build_op(i, cfg=cfg) for i in (11, 12, 13))

    def forward(self, x, capture=False):
        state = {}
        keys = ("zpe", "baryon", "brane", "qtf", "qrp", "spinal", "chaotic_bridge", "trauma")
        for key, op in zip(keys, self.before):
            h, diag = op(x)
            if capture:
                state[key + "_out"] = h
                if key == "brane":
                    state["stage1a_supermembrane_dbi"] = diag["mean_dbi_action_factor"]
                elif key == "qtf":
                    state["stage1b_quantum_wkb_tunneling"] = diag["mean_wkb_tunneling_coeff"]
                elif key == "qrp":
                    state["stage1c_dqi_reliability"] = diag["mean_dqi_reliability"]
                    state["stage1c_block_lambda_eff"] = diag["mean_lambda_eff"]
            x = x + h
        gate = diag["g_shut_tensor"]
        cortex, aux, metrics = self.cortex(x, capture=capture)
        x = gate * cortex + (1 - gate) * x
        if capture:
            state["g_shut_gate"] = gate
            state["stage2c_corticolimbic_shutdown_gate"] = gate.mean()
        for key, op in zip(("tulpa_out", "y_consolidated", "boot_out"), self.after):
            h, diag = op(x)
            if capture:
                state[key] = h
                if key == "tulpa_out":
                    state["stage5_tulpa_tpj_agency"] = diag["mean_tpj_external_agency"]
                elif key == "y_consolidated":
                    state["stage6_vlpo_sleep_gate"] = diag["mean_vlpo_sleep_gate"]
                    state["sleep_input"] = x
                else:
                    state["stage4_cpu_x86_gate"] = diag["mean_x86_speculative_gate"]
                    state["stage4_cpu_arm64_sve"] = diag["mean_arm64_sve_predicate"]
                    state["stage4_cpu_riscv_vsetvli"] = diag["mean_riscv_vsetvli_lmul"]
                    state["stage4_gpu_roofline_utilization"] = diag["mean_gpu_roofline_utilization"]
                    state["stage4_bootstrap_fixed_point"] = diag["bootstrap_fixed_point_verified"]
            x = x + h
        return x, aux, {**metrics, **state}


def smoke():
    """使用真实算子离线执行一次小批量前向和反向。"""
    torch.manual_seed(11)
    torch.set_num_threads(2)
    model = DomainStack(d_model=32, n_heads=4, num_cross_modal_anchors=4, num_local_groups=4,
                        local_rank=2, top_k_proposers=2, num_vacuum_modes=4, num_extra_dims=3,
                        num_tulpas=2, num_isa_anchors=4, num_dream_anchors=4)
    x = torch.randn(2, 5, 32, requires_grad=True)
    y, aux, state = model(x, capture=True)
    (y.square().mean() + aux).backward()
    if y.shape != x.shape or not torch.isfinite(y).all() or not torch.isfinite(x.grad).all():
        raise RuntimeError("组合算子输出或梯度异常")
    print("14 个算子前反向通过", tuple(y.shape))
    return state


class SingleColumn(nn.Module):
    """1 个柱子（Col1 树突），无 MoE 路由 —— 参数量对齐用。"""

    def __init__(self, d_model=768, n_heads=12, n_cols=1, refinement=2):
        super().__init__()
        self.refinement = max(int(refinement), 1)
        self.col_norm = RMSNorm(d_model, eps=1e-6)
        self.cols = nn.ModuleList([
            NonlinearDendriticNeuroOp(NeuroNonlinearConfig(d_model=d_model, n_heads=n_heads))
            for _ in range(n_cols)])
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        h = x
        aux = torch.zeros((), device=x.device, dtype=x.dtype)
        for _ in range(self.refinement):
            s = self.col_norm(h)
            acc = self.cols[0](s)[0]
            for c in self.cols[1:]:
                acc = acc + c(s)[0]
            h = h + self.out_proj(acc / len(self.cols))
        return h, aux, {}


class DenseEnsemble(nn.Module):
    """3 个异构柱**全激活等权平均**（无路由）—— 隔离「多专家」与「路由」。"""

    def __init__(self, d_model=768, n_heads=12, num_anchors=16, num_groups=16,
                 local_rank=4, refinement=2):
        super().__init__()
        self.refinement = max(int(refinement), 1)
        self.col_norm = RMSNorm(d_model, eps=1e-6)
        self.col0 = CrossModalVisionLanguageFusionSubOp(d_model=d_model, num_anchors=num_anchors)
        self.col1 = NonlinearDendriticNeuroOp(NeuroNonlinearConfig(d_model=d_model, n_heads=n_heads))
        self.col2 = LocalNonlinearSelfModifyingOp(LocalSelfModConfig(
            d_model=d_model, num_local_groups=num_groups, local_rank=local_rank))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        h = x
        aux = torch.zeros((), device=x.device, dtype=x.dtype)
        for _ in range(self.refinement):
            s = self.col_norm(h)
            c0 = self.col0(s)
            c1 = self.col1(s)[0]
            c2 = self.col2(s)[0]
            h = h + self.out_proj((c0 + c1 + c2) / 3.0)
        return h, aux, {}


class Head(nn.Module):
    def __init__(self, d_model: int, n_cls: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_cls))

    def forward(self, x):
        return self.net(x)


class Model(nn.Module):
    def __init__(self, backbone, variant: str, d_model: int, n_cls: int, cfg_kwargs: dict):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.variant = variant
        if variant == "full":
            self.stack = DomainStack(d_model=d_model, **cfg_kwargs)
        elif variant == "cortex":
            self.stack = CortexOnlyStack(d_model=d_model, **cfg_kwargs)
        elif variant == "dense3":
            self.stack = DenseEnsemble(d_model=d_model, **{k: v for k, v in cfg_kwargs.items() if k != "top_k"})
        elif variant == "single1":
            self.stack = SingleColumn(d_model=d_model, n_heads=cfg_kwargs["n_heads"],
                                      n_cols=1, refinement=cfg_kwargs["refinement"])
        elif variant == "single3":
            self.stack = SingleColumn(d_model=d_model, n_heads=cfg_kwargs["n_heads"],
                                      n_cols=3, refinement=cfg_kwargs["refinement"])
        elif variant == "base":
            self.stack = None
        else:
            raise ValueError(f"未知的模型 variant {variant!r}")
        self.head = Head(d_model, n_cls)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        valid = attention_mask.bool()
        lengths = valid.sum(dim=1)
        aux = out.new_zeros(())
        metrics = {}
        if self.stack is None:
            pooled = out.masked_fill(~valid[..., None], 0).sum(1) / lengths.clamp_min(1)[:, None]
        else:
            # 物理演化与路由统计都会跨位置聚合。按有效长度分组，让它们只接收真实位置。
            pooled = out.new_zeros((out.size(0), out.size(-1)))
            total = lengths.sum().clamp_min(1)
            for length in lengths.unique().tolist():
                if not length:
                    continue
                rows = (lengths == length).nonzero(as_tuple=True)[0]
                compact = out[rows][valid[rows]].reshape(len(rows), length, out.size(-1))
                h, group_aux, group_metrics = self.stack(compact)
                pooled = pooled.index_copy(0, rows, h.mean(1))
                weight = length * len(rows) / total
                aux = aux + weight * group_aux
                if "proposal_importance" in group_metrics:
                    key = "proposal_importance"
                    metrics[key] = metrics.get(key, 0.) + weight * group_metrics[key]
        return self.head(pooled), aux, metrics


# ------------------------------------------------------------------ 数据 ------
def load_sst2(train_size: int, max_len: int):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = None
    for spec in [("nyu-mll/glue", "sst2"), ("SetFit/sst2", None), ("glue", "sst2")]:
        try:
            ds = load_dataset(spec[0], spec[1]) if spec[1] else load_dataset(spec[0])
            break
        except Exception as e:  # noqa: BLE001
            print(f"  dataset {spec} 失败: {str(e)[:80]}", flush=True)
    if ds is None:
        raise RuntimeError("SST-2 加载失败")

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def enc(batch):
        text = batch["sentence"] if "sentence" in batch else batch["text"]
        return tok(text, truncation=True, max_length=max_len, padding="max_length")

    train = ds["train"].shuffle(seed=42).select(range(min(train_size, len(ds["train"]))))
    valid = ds["validation"] if "validation" in ds else ds["test"]
    # 只删文本/索引列，保留 label（此前把 label 一起删掉导致 set_format 报错）
    keep = {"label"}
    tr_drop = [c for c in train.column_names if c not in keep]
    va_drop = [c for c in valid.column_names if c not in keep]
    train = train.map(enc, batched=True, remove_columns=tr_drop)
    valid = valid.map(enc, batched=True, remove_columns=va_drop)
    train.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    valid.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    return train, valid


# ------------------------------------------------------------------ 训练 ------
def run(variant: str, train, valid, cfg_kwargs: dict, args, seed: int = 0):
    from transformers import AutoModel
    torch.manual_seed(seed)
    np.random.seed(seed)

    backbone = AutoModel.from_pretrained("distilbert-base-uncased")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(backbone, variant, 768, 2, cfg_kwargs).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()

    tr_loader = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True,
                                            drop_last=True, num_workers=0)
    va_loader = torch.utils.data.DataLoader(valid, batch_size=64, shuffle=False, num_workers=0)

    t0 = time.time()
    log = []
    for ep in range(args.epochs):
        model.train()
        model.backbone.eval()
        run_loss, seen, correct = 0.0, 0, 0
        for i, b in enumerate(tr_loader):
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            y = b["label"].to(device)
            logits, aux, _ = model(ids, mask)
            loss = loss_fn(logits, y) + 0.01 * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            run_loss += float(loss) * y.size(0)
            seen += y.size(0)
            correct += int((logits.argmax(-1) == y).sum())
            if i % 200 == 0:
                print(f"    [{variant}] ep{ep} step{i}/{len(tr_loader)} "
                      f"loss={float(loss):.4f} acc={correct / seen:.4f}", flush=True)
        tr_acc = correct / max(seen, 1)
        va_acc, routing = evaluate(model, va_loader, collect_routing=True)
        log.append({"epoch": ep, "train_loss": run_loss / max(seen, 1),
                    "train_acc": tr_acc, "val_acc": va_acc, "routing": routing})
        rs = ""
        if routing:
            rs = (" | load=%s ent=%.3f/%.3f bal=%.3f" % (
                routing["expert_load"], routing["routing_entropy"],
                routing["routing_entropy_max"], routing["balance_coeff"]))
        print(f"  [{variant}] epoch {ep}: loss={run_loss / max(seen, 1):.4f} "
              f"train_acc={tr_acc:.4f} val_acc={va_acc:.4f}{rs}", flush=True)

    return {"variant": variant, "trainable_params": n_train, "log": log,
            "final_val_acc": log[-1]["val_acc"], "minutes": (time.time() - t0) / 60}


@torch.no_grad()
def evaluate(model, loader, collect_routing: bool = False):
    device = next(model.parameters()).device
    model.eval()
    correct = seen = 0
    imp_sum = None
    n_batches = 0
    for b in loader:
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        y = b["label"].to(device)
        logits, _, metrics = model(ids, mask)
        correct += int((logits.argmax(-1) == y).sum())
        seen += y.size(0)
        if collect_routing and metrics and "proposal_importance" in metrics:
            v = metrics["proposal_importance"].detach().float().cpu()
            imp_sum = v if imp_sum is None else imp_sum + v
            n_batches += 1
    acc = correct / max(seen, 1)
    routing = None
    if imp_sum is not None and n_batches:
        imp = (imp_sum / n_batches).numpy()
        p = imp / max(float(imp.sum()), 1e-9)
        ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        bal = float(1.0 / (len(p) * float(np.sum(p ** 2)))) if len(p) > 1 else 1.0
        routing = {"expert_load": [round(float(x), 4) for x in imp],
                   "routing_entropy": round(ent, 4),
                   "routing_entropy_max": round(float(np.log(len(p))), 4),
                   "balance_coeff": round(bal, 4)}
    return acc, routing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--train-size", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--variants", default="full,cortex,base")
    ap.add_argument("--out", default="bench_end2end.json")
    ap.add_argument("--smoke", action="store_true", help="离线验证算子组合及梯度")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return 0

    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    train, valid = load_sst2(args.train_size, args.max_len)
    print(f"  train={len(train)} valid={len(valid)} max_len={args.max_len}", flush=True)

    cfg_kwargs = dict(n_heads=12, num_proposers=3, top_k_proposers=2, num_refinement_steps=2,
                      num_vacuum_modes=16, num_cross_modal_anchors=16, num_isa_anchors=16,
                      num_extra_dims=7, num_local_groups=16, local_rank=4, num_tulpas=4,
                      num_dream_anchors=16)
    cortex_kwargs = dict(n_heads=12, num_anchors=16, num_groups=16, local_rank=4,
                         refinement=2, top_k=2)

    results = []
    for v in args.variants.split(","):
        v = v.strip()
        print(f"\n=== 变体 {v} ===", flush=True)
        kw = cfg_kwargs if v == "full" else (cortex_kwargs if v != "base" else {})
        try:
            results.append(run(v, train, valid, kw, args))
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            results.append({"variant": v, "error": f"{type(e).__name__}: {e}"})

    print("\n=== 汇总 ===", flush=True)
    for r in results:
        if "error" in r:
            print(f"  {r['variant']}: FAILED {r['error']}", flush=True)
        else:
            rt = r["log"][-1].get("routing")
            rts = ""
            if rt:
                rts = (" 路由熵 %.3f/%.3f 均衡 %.3f 负载 %s" % (
                    rt["routing_entropy"], rt["routing_entropy_max"],
                    rt["balance_coeff"], rt["expert_load"]))
            print(f"  {r['variant']:8s} held-out acc = {r['final_val_acc']:.4f} | "
                  f"可训练参数 {r['trainable_params'] / 1e6:.2f}M | {r['minutes']:.1f} min{rts}",
                  flush=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    print("saved", args.out, flush=True)
    return int(any("error" in r for r in results))


if __name__ == "__main__":
    sys.exit(main())
