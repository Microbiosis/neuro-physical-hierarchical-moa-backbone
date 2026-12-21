"""补充反例检查。任一目标未满足时非零退出，不改动算子、权重文件或原始日志。"""
import argparse
import contextlib
import io
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_moa_vl_operator_suite.audit import operator_independence_verification as audit
from hybrid_moa_vl_operator_suite.spin_chirality import __main__ as cli, operator as spin
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import (
    vacuum_zpe_fluctuation_operators as optics,
)


def check_optics():
    paths = [("cpu", False)]
    if torch.cuda.is_available():
        paths.append(("cuda", False))
        if optics.HAS_TRITON:
            paths.append(("cuda", True))
    print("光学路径", paths)
    for device, triton in paths:
        for mixed in (False, True):
            for index in (8, 5):
                torch.manual_seed(0)
                dtype = torch.float32 if mixed else torch.float16
                m = optics.GaussianQuantumOpticsZPEBlock(
                    optics.GaussianQuantumOpticsConfig(d_model=2)
                ).to(device=device, dtype=dtype)
                with torch.no_grad():
                    b = m.drive_proj.bias.fill_(0.5)
                    b[index], b[index + 1] = -1e-4, 0
                x = torch.zeros(1, 1, 2, device=device, dtype=dtype, requires_grad=True)
                with torch.autocast(device, dtype=torch.float16, enabled=mixed):
                    y, _ = m(x, use_triton=triton)
                y.sum().backward()
                tensors = {"输出": y, "输入梯度": x.grad}
                tensors.update({name: p.grad for name, p in m.named_parameters()})
                bad = [k for k, t in tensors.items() if t is None or not torch.isfinite(t).all()]
                if bad:
                    yield f"{device} Triton={triton} 混合精度={mixed} 偏置索引={index} 失效项 {bad}"


def strict_exit(report):
    with patch.object(cli, "run_physics_audit", return_value=report), \
            contextlib.redirect_stdout(io.StringIO()):
        return cli.main(["--require-full"])


def check_spin(full):
    registered = list(spin._AUDIT_CHECKS)
    if full:
        report = spin.run_physics_audit(verbose=False)
    else:
        # 快速模式只测判定逻辑，保留真实的 P 编号及名称。
        report = {name: {"detail": {"err": 0.}, "worst": 0., "skipped": False}
                  for name, _ in registered}
    expected = {f"P{i}" for i in range(1, 46)}
    if len(report) != 45 or {name.split()[0] for name in report} != expected:
        yield "基准清单与 P1 至 P45 不符"
        return
    counts = [sum(not k.startswith("skipped") and not k.endswith("_magnitude")
                  for k in r["detail"]) for r in report.values()]
    print("真实自检" if full else "模拟基准", len(report), "项，残差数", sum(counts))
    if min(counts) == 0 or strict_exit(report) != 0:
        yield "基准报告自身缺少残差或未通过"
        return
    name, fn = next(row for row in registered if row[0].split()[0] == "P42")
    if strict_exit({k: v for k, v in report.items() if k != name}) == 0:
        yield "缺少 P42 仍通过"
    for result in ({}, {"info_magnitude": 22.}, {"err": 1e-5}, {"err": float("nan")}):
        # 由原始汇总函数计算这一项，保留其余 44 项不变。
        with patch.object(spin, "_AUDIT_CHECKS", [(name, fn)]), \
                patch.object(spin, fn, return_value=result):
            updated = spin.run_physics_audit(verbose=False)
        if strict_exit({**report, **updated}) == 0:
            yield f"P42 返回 {result} 仍通过"


def check_archive(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    revision = audit._suite_revision()
    expected = audit.STANDALONE_OPERATOR_FILES
    audit._validate_isolation_log(lines, revision, expected)
    removed = [line.replace("+self-test", "") for line in lines]
    extra = [line + "+self-test" if line.endswith("| family-import") else line for line in lines]
    for label, rows in (("抹去全部自检", removed), ("为仅导入模块补写自检", extra)):
        if lines == rows:
            raise ValueError(f"归档不适用于该反例 {label}")
        try:
            audit._validate_isolation_log(rows, revision, expected)
        except ValueError:
            continue
        yield f"{label}仍通过"


def check_child_status():
    # 只替换子进程输出，调用原审计主流程。第一条回复用于导入，第二条用于自检。
    path = "moa_operators/moa_operators.py"
    for message in ("[FAIL] 0 passed", "[PASS] A\n[FAIL] B"):
        replies = [subprocess.CompletedProcess([], 0, s, "") for s in ("", message)]
        with patch.object(audit, "STANDALONE_OPERATOR_FILES", (path,)), \
                patch.object(audit.subprocess, "run", side_effect=replies) as child, \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            try:
                audit.run_five_dimensional_operator_independence_verification()
            except (ValueError, AssertionError):
                if child.call_count != 2 or "[ISOLATED PASS]" in buf.getvalue():
                    raise
                continue
        if child.call_count != 2:
            raise RuntimeError("未实际触发自检子进程")
        yield f"子进程退出码为 0 且输出为 {message!r} 仍通过"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-spin", action="store_true", help="用真实的 P1 至 P45 替换模拟基准")
    parser.add_argument("--archive", type=Path,
                        default=ROOT / "docs" / "operator_independence_2026-12-21.log")
    args = parser.parse_args()
    groups = [
        ("半精度梯度", check_optics()), ("严格自检", check_spin(args.full_spin)),
        ("隔离方式", check_archive(args.archive)), ("子进程结论", check_child_status()),
    ]
    failed = 0
    for name, checks in groups:
        problems = list(checks)
        failed += bool(problems)
        print(f"{name} 发现 {len(problems)} 个反例")
        for problem in problems:
            print("  ", problem)
    print(f"{len(groups)} 组检查中有 {failed} 组未满足补充目标")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
