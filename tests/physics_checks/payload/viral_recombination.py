#!/usr/bin/env python3
"""Relocated CLI check runner for hybrid_moa_vl_operator_suite.payload.viral_recombination."""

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
from hybrid_moa_vl_operator_suite.payload import viral_recombination as _op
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

    rows = [run("① 允许重组", args.steps, True),
            run("② 禁止重组（只靠点突变）", args.steps, False)]

    print(f"{'情形':30s} {'谱系':>4s} {'平均增益':>8s} {'平均隐蔽':>8s} {'最优组合占比':>10s} {'首次出现':>8s} {'重组子':>6s}")
    for row in rows:
        first = row["first_winner_time"] if row["first_winner_time"] is not None else "—"
        print(f"{row['scenario']:30s} {row['lineages']:4d} {row['gain']:8.2f} {row['stealth']:8.3f} "
              f"{row['winner_share']:10.1%} {str(first):>8s} {row['recombinants']:6d}")

    if args.check:
        with_recomb, without = rows
        checks = [
            ("重组造出父母都不具备的组合", with_recomb["winner_share"] > 0.2),
            ("重组比纯点突变更快拿到这个组合",
             (with_recomb["first_winner_time"] or 10 ** 9) < (without["first_winner_time"] or 10 ** 9)),
            ("产生的重组子确实活着", with_recomb["recombinants"] >= 1),
        ]
        raise SystemExit(report(checks))



if __name__ == "__main__":
    main()
