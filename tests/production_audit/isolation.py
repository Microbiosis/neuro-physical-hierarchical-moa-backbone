"""在独立进程临时扩充 WPDU 隔离计划，复用仓库的原判据。不能用本输出替换正式归档。"""
import argparse
from collections import Counter
import sys
from pathlib import Path

from inventory import ROOT, modules, sources
from hybrid_moa_vl_operator_suite.audit import operator_independence_verification as audit

NEW = "schrodinger_wpdu_operators/cross_modal_semigroup.py"


def extend():
    expected = Counter(modules(sources()))
    names = Counter(audit.STANDALONE_OPERATOR_FILES)
    if names == expected:
        print("原计划已经包含全部实现")
        return
    if names + Counter([NEW]) != expected or NEW in names:
        raise ValueError("本次只诊断一个特定清单差异，其他变化需单独审查")
    previous = audit._WPDU_FILES
    group = (*previous, NEW)
    audit._WPDU_PROBES[Path(NEW).stem] = (
        "s = op.InfoState(np.array([1., 0.]), dt=.25); "
        "y = op.semigroup_dissipate_np(s, gamma=.5); "
        "np.testing.assert_allclose(y.state, [np.exp(-.125), 0.], rtol=1e-12)"
    )
    audit._WPDU_FILES = group
    audit.MODULE_FAMILIES = tuple(group if fam == previous else fam for fam in audit.MODULE_FAMILIES)
    audit.STANDALONE_OPERATOR_FILES = (*audit.STANDALONE_OPERATOR_FILES, NEW)
    if audit._family_of(NEW) != group:
        raise ValueError("归组失败")
    print("对照实验只在当前进程增加跨模态模块和一个解析耗散探针，未修改原文件或阈值。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", action="store_true", help="第一维只运行 WPDU 族，后四维仍按原判据执行")
    parser.add_argument("--original", action="store_true", help="沿用原五文件清单")
    parser.add_argument("--validate", type=Path, help="复核已完成的完整对照日志及其 Lean 断言")
    args = parser.parse_args()
    if sys.flags.optimize:
        raise RuntimeError("需启用原审查脚本的断言")
    if not args.original:
        extend()
    if args.validate:
        if args.family or args.original:
            parser.error("只对补齐清单后的完整日志执行附加复核")
        sys.path.insert(0, str(ROOT / "tests"))
        import check_operator_coverage as checks
        from formal import verify_operator_goals as goals

        issues = [*checks.check_archive(args.validate), *checks.check_child_status()]
        if issues:
            raise ValueError(issues)
        print("对照日志逐路径检查通过，错误自检标记和子进程失败样例均被拒绝。")
        proof = goals.read_archive(args.validate, check_plan=True)
        goals.check_coverage(proof)
        goals.check_file(ROOT / "formal/LeanAudit.lean")
        return
    if args.family:
        audit.STANDALONE_OPERATOR_FILES = audit._WPDU_FILES
    audit.run_five_dimensional_operator_independence_verification()


if __name__ == "__main__":
    main()
