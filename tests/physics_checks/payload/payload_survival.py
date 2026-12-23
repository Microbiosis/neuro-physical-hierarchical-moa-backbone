#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.payload_survival."""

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
from hybrid_moa_vl_operator_suite.payload import payload_survival as _op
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
    args = parser.parse_args()

    rows = []
    for label, size, top_k, budget in (
            ("紧预算 128 词", 96, 8, 128),
            ("中预算 384 词", 96, 8, 384),
            ("宽预算 768 词", 96, 8, 768),
            ("重切块 48 词", 48, 12, 384),
            ("细切块 192 词", 192, 8, 384)):
        mean, full = experiment(size, top_k, budget)
        rows.append({"setting": label, "size": size, "top_k": top_k,
                     "survival": mean, "full": full})

    print(f"{'配置':16s} {'块长':>4s} {'预算':>5s} {'平均完整度':>10s} {'完整存活':>8s}")
    for row in rows:
        print(f"{row['setting']:16s} {row['size']:4d} {'':>5s} "
              f"{row['survival']:10.1%} {row['full']:8.0%}")

    if args.check:
        by = {row["setting"]: row for row in rows}
        checks = [
            ("预算越大，完整存活的概率越高",
             by["宽预算 768 词"]["full"] > by["紧预算 128 词"]["full"]),
            ("块更细时，载荷更容易被切断（48 词 < 192 词）",
             by["重切块 48 词"]["survival"] < by["细切块 192 词"]["survival"]),
            ("任何配置下都不是 100%（投递一定丢东西）",
             all(row["survival"] < 0.99 for row in rows)),
            ("存活率足以跨过 Allee（> 6%）", by["宽预算 768 词"]["survival"] > 0.06),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
