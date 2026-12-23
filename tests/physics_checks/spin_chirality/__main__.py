# -*- coding: utf-8 -*-
"""`python -m tests.physics_checks.spin_chirality` → 运行 P1–P45 物理自检。

默认允许缺 torch / triton / CUDA 工具链 / scipy 的项标"跳过"，
按全部已执行指标的最大残差判定，部分跳过不能掩盖同项中的失败。
`--require-full`（别名 `--no-skip`）要求 P1–P45 全部实际执行：
注册表与报告都必须恰好覆盖这 45 个编号，各项均须有有效残差且未跳过。
"""

from __future__ import annotations

import sys

from . import physics_audit
from .physics_audit import run_physics_audit


_USAGE = "usage: python -m tests.physics_checks.spin_chirality [--require-full | --no-skip]"


def _check_ids(source, names):
    """固定清单独立于注册表，防止重复名称被报告字典覆盖。"""
    expected = {f"P{i}" for i in range(1, 46)}
    seen, duplicates = set(), set()
    for name in names:
        item = (name.split() or [""])[0] if isinstance(name, str) else ""
        if item in seen:
            duplicates.add(item)
        seen.add(item)
    if seen == expected and not duplicates:
        return True
    print(f"--require-full：{source}编号不完整，缺少 {sorted(expected - seen)}，"
          f"重复 {sorted(duplicates)}，多余 {sorted(seen - expected)}")
    return False


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    require_full = False
    for arg in args:
        if arg in ("--require-full", "--no-skip"):
            require_full = True
        elif arg in ("-h", "--help"):
            print(_USAGE)
            print("--require-full, --no-skip  要求 P1 至 P45 各执行一次，每项都有有效残差且无跳过")
            return 0
        else:
            print(_USAGE, file=sys.stderr)
            print(f"spin_chirality: error: unrecognized arguments: {arg}", file=sys.stderr)
            return 2

    report = run_physics_audit(verbose=True)
    complete = True
    if require_full:
        registered = _check_ids("注册表", (name for name, _ in physics_audit._AUDIT_CHECKS))
        complete = _check_ids("报告", report) and registered
    # 纯跳过项的残差为零。若有子检查已执行，保留其残差并拒绝任何非有限值。
    worst = 0.0
    skipped = []
    for name, entry in report.items():
        try:
            value = physics_audit._audit_worst({"worst": entry.get("worst")})
            if entry.get("skipped"):
                skipped.append(name)
            elif require_full:
                detail = entry.get("detail", {})
                if entry.get("exception") or any(k.startswith("skipped") for k in detail):
                    raise ValueError("含异常或跳过标记")
                # 汇总值可能过期。先检查明细是否有限，再与已报告的最大值合并。
                measured = physics_audit._audit_worst(detail)
                value = max(value, measured)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            print(f"{name} 检查结果无效，{exc}")
            value = float("inf")
        if not value < float("inf"):
            print(f"{name} 检查失败或残差非有限")
            value = float("inf")
        worst = max(worst, value)
    n_skip = len(skipped)
    print(f"共 {len(report)} 项（跳过 {n_skip} 项），最大残差 {worst:.2e}")
    if require_full and skipped:
        print(f"--require-full：{n_skip} 项被跳过，无法确认 P1–P45 全覆盖：")
        for name in skipped:
            print(f"  - {name}")
        return 1
    return 0 if complete and worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
