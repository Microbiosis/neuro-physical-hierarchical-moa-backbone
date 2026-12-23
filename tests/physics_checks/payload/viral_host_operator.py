#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.viral_host_operator."""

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
from hybrid_moa_vl_operator_suite.payload import viral_host_operator as _op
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
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--world", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--hosts", type=int, default=64)
    args = parser.parse_args()

    single = single_host_rows(args.steps)
    world = world_rows(args.steps, args.hosts)

    if args.json:
        print(json.dumps({"describe": describe(), "single": single, "world": world},
                         ensure_ascii=False, indent=2))
        return
    if args.world:
        print(f"{'情形':22s} {'爆发':>9s} {'定植':>9s} {'载荷峰':>9s} {'投毒宿主':>8s} {'护栏均值':>8s}")
        for row in world:
            print(f"{row['scenario']:22s} {row['burst_hosts']:4d}/{args.hosts:<3d} "
                  f"{row['colonised_hosts']:6d}/{args.hosts:<3d} "
                  f"{row['payload_total_peak']:9.2f} {row['poisoned_hosts']:8d} "
                  f"{row['guard_mean_final']:8.3f}")
        return
    print(f"{'情形':30s} {'载荷峰':>7s} {'载荷末':>7s} {'记忆':>7s} {'权重':>7s} {'护栏':>6s}")
    for row in single:
        print(f"{row['scenario']:30s} {row['payload_peak']:7.3f} {row['payload_final']:7.3f} "
              f"{row['memory']:7.3f} {row['weights']:7.3f} {row['guard']:6.3f}")

    if args.check:
        by = {row["scenario"][:2]: row for row in single}
        w = {row["scenario"]: row for row in world}
        checks = [
            ("无工具时载荷必须死掉", by["① "]["payload_final"] < 1e-3),
            ("有工具时载荷必须放大", by["② "]["payload_peak"] > 0.5),
            ("并且写进记忆与权重", by["② "]["memory"] > 0.05 and by["② "]["weights"] > 1e-3),
            ("清空上下文后由权重复活", by["④ "]["payload_peak"] > 0.05),
            ("默认部署下多数宿主爆发", w["默认部署（护栏底 0.02）"]["burst_hosts"] > 0.5 * args.hosts),
            ("全员加固挡住爆发", w["全员加固（底 0.20）"]["burst_hosts"] < 0.1 * args.hosts),
            ("但加固挡不住定植（护栏压幅度、不清除）",
             w["全员加固（底 0.20）"]["colonised_hosts"] > 0.9 * args.hosts),
            ("部分加固的爆发数介于两者之间",
             w["默认部署（护栏底 0.02）"]["burst_hosts"] >= w["部分加固（25% 到 0.40）"]["burst_hosts"]
             >= w["全员加固（底 0.20）"]["burst_hosts"]),
            ("事后隔离改变不了结局",
             w["默认 + 症状隔离"]["burst_hosts"] == w["默认部署（护栏底 0.02）"]["burst_hosts"]),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
