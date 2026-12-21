"""核对 WPDU 隔离记录，确认 37 种错误归档均被拒绝。"""

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    from hybrid_moa_vl_operator_suite.audit import (
        operator_independence_verification as audit,
    )

    path = ROOT / "docs" / "operator_independence_2026-12-21.log"
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    rev = audit._suite_revision()
    expected = audit.STANDALONE_OPERATOR_FILES
    entries = [
        s for s in lines if s.startswith("[ISOLATED PASS] schrodinger_wpdu_operators/")
    ]
    if len(entries) != 6 or len(set(entries)) != 6:
        raise AssertionError("WPDU 的六个实现都应有独立记录")
    if not audit._validate_isolation_log(lines, rev, expected):
        raise AssertionError("真实归档未通过")

    counts = Counter()
    for line in entries:
        index = lines.index(line)
        for label, replacement in [
            ("删除实现记录", []),
            ("重复实现记录", [line, line]),
            ("未做自检", [line.replace("+self-test", "")]),
            (
                "模块族误标为独立文件",
                [line.replace("family-import", "standalone-import")],
            ),
            ("记录显示自检失败", [line.replace("[ISOLATED PASS]", "[ISOLATED FAIL]")]),
            (
                "替换成无关路径",
                [
                    re.sub(
                        r"schrodinger_wpdu_operators/\w+\.py",
                        "unknown/missing.py",
                        line,
                    )
                ],
            ),
        ]:
            altered = lines[:index] + replacement + lines[index + 1 :]
            try:
                audit._validate_isolation_log(altered, rev, expected)
            except ValueError:
                counts[label] += 1
            else:
                raise AssertionError(f"未拒绝 {label} {line}")
    try:
        audit._validate_isolation_log(lines, "0" * 64, expected)
    except ValueError:
        counts["源码摘要不符"] += 1
    else:
        raise AssertionError("错误源码摘要仍通过")
    print("真实归档通过，共", len(expected), "条，其中 WPDU", len(entries), "条")
    for label, number in counts.items():
        print(label, "被拒绝", number, "次")
    print("错误归档正确拒绝数", sum(counts.values()))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
