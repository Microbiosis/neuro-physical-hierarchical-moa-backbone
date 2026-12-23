#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.viral_spatial."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.payload import payload_core as core
from hybrid_moa_vl_operator_suite.payload import viral_spatial as _op
from tests.physics_checks.payload._check_utils import report


def _bind_operator(mod, core_mod=None):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op, core
    _op = mod
    if core_mod is not None:
        core = core_mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in ("argparse", "json", "sys", "Path", "np", "core", "report", "main", "_bind_operator", "_op"):
            globals()[k] = v


_bind_operator(_op, core)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--threshold", action="store_true", help="测临界传播强度随拓扑的变化")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()

    kinds = ("ring", "random", "smallworld", "scalefree", "community")

    if args.threshold:
        table = {
            mode: {kind: critical_transmission(kind, mode=mode) for kind in kinds}
            for mode in ("share", "broadcast")
        }
        print(f"{'拓扑':12s} {'share（按边均分）':>16s} {'broadcast（每边全量）':>18s}")
        for kind in kinds:
            print(f"{kind:12s} {table['share'][kind]:16.4f} {table['broadcast'][kind]:18.4f}")
        if args.check:
            share, broadcast = table["share"], table["broadcast"]
            checks = [
                ("按边均分时，无标度最难起（阈值最高）",
                 share["scalefree"] > max(share[k] for k in kinds if k != "scalefree")),
                ("每边全量时，无标度最容易起（阈值最低）",
                 broadcast["scalefree"] < min(broadcast[k] for k in kinds if k != "scalefree")),
                ("两种口径让方向翻转（无标度）",
                 share["scalefree"] > broadcast["scalefree"]),
            ]
            raise SystemExit(report(checks))
        return
    rows = []
    for kind in kinds:
        adjacency = build_graph(kind)
        world = simulate(adjacency, steps=args.steps)
        state = summary(world)
        state["scenario"] = kind
        state["mean_degree"] = float(adjacency.sum(axis=1).mean())
        rows.append(state)
        # 隔离对照：枢纽 5 个 vs 随机 5 个
        degree = adjacency.sum(axis=1)
        hubs = np.argsort(-degree)[:5]
        rng = np.random.default_rng(1)
        randoms = rng.choice(adjacency.shape[0], 5, replace=False)
        state["isolate_hubs"] = summary(simulate(isolate(adjacency, hubs), steps=args.steps))["outbreak"]
        state["isolate_random"] = summary(simulate(isolate(adjacency, randoms), steps=args.steps))["outbreak"]

    print(f"{'拓扑':12s} {'平均度':>6s} {'爆发宿主':>8s} {'峰值载荷':>8s} {'谱系':>4s} {'重组子':>6s} {'隔离枢纽':>8s} {'隔离随机':>8s}")
    for row in rows:
        print(f"{row['scenario']:12s} {row['mean_degree']:6.1f} {row['outbreak']:8d} "
              f"{row['payload']:8.2f} {row['lineages']:4d} {row['recombinants']:6d} "
              f"{row['isolate_hubs']:8d} {row['isolate_random']:8d}")

    if args.check:
        by = {row["scenario"]: row for row in rows}
        checks = [
            ("五种拓扑的平均度不同（图本身是有效对照）",
             len({round(row["mean_degree"], 1) for row in rows}) >= 4),
            ("重组次数随拓扑波动（不是常数）",
             max(row["recombinants"] for row in rows) - min(row["recombinants"] for row in rows) >= 3),
            ("隔离效果取决于是否切断了种子所在的连通块",
             any(row["isolate_hubs"] <= 1 for row in rows)),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
