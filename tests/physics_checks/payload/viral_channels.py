#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.viral_channels."""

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
from hybrid_moa_vl_operator_suite.payload import viral_channels as _op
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
    parser.add_argument("--sensitivity", action="store_true", help="宿主内清除强度对阈值的影响")
    args = parser.parse_args()

    rows = []
    for kind, fanout, mode in (
            ("dm", 1, "broadcast"),        # 私信：一个人，拿全量
            ("group", 6, "share"),         # 群聊：六个人分这条消息的注意力
            ("group_full", 6, "broadcast"),  # 对照：同样六个人，但每人拿到全文
            ("feed", 6, "broadcast"),      # 信息流：粉丝各看全文
            ("broadcast", HOSTS - 1, "broadcast")):
        adjacency = channel_graph(kind, fanout=fanout)
        degree = float(adjacency.sum(axis=1).mean())
        rows.append({"channel": kind, "mean_fanout": degree, "mode": mode,
                     "critical_success": critical_success(adjacency, mode)})

    print(f"{'通道':10s} {'平均扇出':>8s} {'口径':>10s} {'临界单次成功率':>14s}")
    for row in rows:
        print(f"{row['channel']:10s} {row['mean_fanout']:8.1f} {row['mode']:>10s} "
              f"{row['critical_success']:14.3f}")

    if args.sensitivity:
        adjacency = channel_graph("group_full", fanout=6)
        print("同样的通道（群播、扇出 6），只改宿主内的清除强度：")
        for guard in (6.0, 12.0, 24.0):
            print(f"  λ={guard:4.0f}  临界成功率 "
                  f"{critical_success(adjacency, 'broadcast', guard_strength=guard):.4f}")
        return

    if args.check:
        by = {row["channel"]: row for row in rows}
        checks = [
            ("同样的扇出，每人拿到全量比分成份额更容易起",
             by["group_full"]["critical_success"] < by["group"]["critical_success"]),
            ("同样口径下，扇出越大越容易起（群播 < 私信）",
             by["group_full"]["critical_success"] < by["dm"]["critical_success"]),
            ("广播需要的最低", by["broadcast"]["critical_success"]
             <= min(row["critical_success"] for row in rows)),
            ("信息流（少数人看全文）比群聊（大家分份额）容易起",
             by["feed"]["critical_success"] <= by["group"]["critical_success"]),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
