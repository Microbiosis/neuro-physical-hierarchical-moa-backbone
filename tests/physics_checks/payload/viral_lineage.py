#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.viral_lineage."""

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
from hybrid_moa_vl_operator_suite.payload import viral_lineage as _op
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
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()

    rows = [
        run_environment("① 无护栏（选择快）", guard=0.02, steps=args.steps),
        run_environment("② 护栏 0.6（选择隐蔽）", guard=0.60, steps=args.steps),
        run_environment("②b 护栏 0.8（强压）", guard=0.80, steps=args.steps),
        run_environment("③ 无护栏 + 关掉突变（对照）", guard=0.02, steps=args.steps, mutate=False),
    ]

    print(f"{'环境':30s} {'谱系':>4s} {'平均增益':>8s} {'平均隐蔽':>8s} {'多样性':>7s} {'总载荷':>7s} {'主导深度':>8s}")
    for row in rows:
        print(f"{row['scenario']:30s} {row['lineages']:4d} {row['gain']:8.2f} {row['stealth']:8.3f} "
              f"{row['diversity']:7.2f} {row['payload']:7.2f} {row['dominant_depth']:8d}")
    print(f"初始谱系：增益 {INIT[0]:.2f}、隐蔽 {INIT[1]:.2f}")

    if args.check:
        free, guarded, strong, frozen = rows
        checks = [
            ("低护栏选可见、高护栏选隐蔽",
             free["stealth"] > INIT[1] + 0.10 and guarded["stealth"] < INIT[1] - 0.30),
            ("护栏越高，总载荷越低",
             strong["payload"] <= guarded["payload"] < free["payload"]),
            ("高护栏下谱系不减反增（选择换方向，不是减数量）",
             guarded["lineages"] >= 0.8 * free["lineages"]),
            ("突变产生了新谱系", free["lineages"] > len(SEED_VISIBILITIES)),
            ("关掉突变就没有演化（增益基本不动）", abs(frozen["gain"] - INIT[0]) < 0.15),
            ("有突变时多样性更高", free["diversity"] > frozen["diversity"]),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
