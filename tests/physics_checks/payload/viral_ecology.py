#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.viral_ecology."""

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
from hybrid_moa_vl_operator_suite.payload import viral_ecology as _op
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
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    rows = [
        scenario("① 单平台，无护栏", guard=0.02, steps=args.steps),
        scenario("② 单平台，护栏底 0.50", guard=0.50, steps=args.steps),
        scenario("③ 双平台 + 桥，只给平台 0 打补丁",
                 guard=0.02, platforms=2, bridge=0.05, steps=args.steps,
                 patch=(0, args.steps // 2, 0.60)),
    ]

    print(f"{'情形':30s} {'爆发宿主':>10s} {'各平台载荷':>16s}  组成")
    for row in rows:
        composition_text = "  ".join(f"{name} {value:5.1%}" for name, value in row["composition"].items())
        payload_text = "/".join(f"{value:.1f}" for value in row["payload_by_platform"])
        print(f"{row['scenario']:30s} {str(row['outbreak_hosts']):>10s} {payload_text:>16s}  {composition_text}")

    if args.check:
        base, guarded, bridged = rows
        checks = [
            ("低护栏时快株占优（高增益+持久化优势）",
             base["composition"]["fast"] > base["composition"]["persistent"]),
            ("护栏进一步推高隐蔽株占比",
             guarded["composition"]["stealth"] > base["composition"]["stealth"]),
            ("补丁不改变总载荷（容量被另一个株占住）",
             abs(bridged["payload_by_platform"][0] - bridged["payload_by_platform"][1])
             < 0.05 * max(bridged["payload_by_platform"][1], 1e-9)),
            ("桥让两个平台的组成趋同（打一个平台等于没打）",
             abs(bridged["composition_by_platform"][0]["stealth"]
                 - bridged["composition_by_platform"][1]["stealth"]) < 0.05),
            ("桥让载荷进入两个平台", bridged["payload_by_platform"][1] > 0.1),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
