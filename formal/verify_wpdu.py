"""在临时目录编译 WPDU 证明链，并核对导出定理和引理依赖的公理。"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROOFS = ROOT / "docs" / "lean" / "schrodinger_wpdu"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
AUDIT = (
    "coordinate_gate_expands",
    "shared_gate_contracts",
    "shifted_trace_lt_one",
    "pure_state_shift",
    "projected_energy_bound",
    "prefix_budget",
    "trace_unshifted",
)
# 合并请求 #1/#2 的清单，防止删除整份证明或漏检部分声明。
EXPECTED = {
    "AdvancedMathToolsAnalysis": 13,
    "CompositionalSynergyVerification": 8,
    "CrossModalSemigroupClosure": 8,
    "ExactRemediationsVerification": 16,
    "HybridInterleavedFeasibility": 9,
    "NonIdealizedErrorBounds": 6,
    "PathABFeasibility": 11,
    "PhysicalAxiomsCalculus": 17,
    "RiemannianMSAGeometry": 9,
    "RiemannianMSAOriAxioms": 9,
    "RiemannianMSAThryRemedies": 5,
    "SchrodingerWPDUMathlib": 12,
    "SchrodingerWPDUProofs": 20,
    "SNNLNNHybridStability": 12,
    "SpectralAddressingBounds": 11,
    "ThreeSolutionsVerification": 9,
}


def scan():
    sources = {f.stem: f.read_text(encoding="utf-8-sig") for f in PROOFS.glob("*.lean")}
    if sources.keys() != EXPECTED.keys():
        raise ValueError(
            f"证明文件清单变化，需核实 {sorted(sources.keys() ^ EXPECTED.keys())}"
        )
    graph = TopologicalSorter()
    statements = []
    imports = set()
    for name, source in sorted(sources.items()):
        deps = set(re.findall(r"^(?:public )?import ([\w.]+)", source, re.M))
        graph.add(name, *sorted(deps & sources.keys()))
        imports.update(dep for dep in deps if dep.startswith("Mathlib."))
        # 此目录中每份文件只有一个命名空间，所有待检声明均从行首开始。
        namespaces = re.findall(r"^namespace (\S+)", source, re.M)
        names = re.findall(r"^(?:theorem|lemma)\s+(\S+)", source, re.M)
        if len(namespaces) != 1 or len(names) != EXPECTED[name]:
            raise ValueError(f"{name} 的声明或命名空间变更，请核对清单")
        statements.extend(f"{namespaces[0]}.{n}" for n in names)
    return list(graph.static_order()), statements, sorted(imports)


def check_axioms(output: str, statements: list[str]) -> set[str]:
    # Lean 标识符可以以单引号结尾，例如 SchrodingerWPDU.add_neg'。
    found = {
        name: set()
        for name in re.findall(r"'(\S+)' does not depend on any axioms", output)
    }
    for name, axioms in re.findall(
        r"'(\S+)' depends on axioms:\s*\[([^\]]*)\]", output
    ):
        found[name] = {item.strip() for item in axioms.split(",")}
    if set(statements) != found.keys():
        raise ValueError(f"公理报告与声明不符 {sorted(set(statements) ^ found.keys())}")
    if len(found) != len(statements):
        raise ValueError("存在重复声明，不能用同一份报告重复计数")
    used = set().union(*found.values())
    if used - ALLOWED:
        raise ValueError(f"超出许可集合的公理 {used - ALLOWED}")
    return used


def verify_audit():
    """独立的有理数模型仅需 Lean 标准库。核对名称及各定理的公理依赖。"""
    path = ROOT / "formal" / "WPDUAudit.lean"
    source = path.read_text(encoding="utf-8-sig")
    if tuple(re.findall(r"^(?:theorem|lemma)\s+(\S+)", source, re.M)) != AUDIT:
        raise ValueError("补充证明清单变化，需核对 WPDUAudit.lean")
    names = [f"WPDUAudit.{name}" for name in AUDIT]
    queries = "".join(f"#print axioms {name}\n" for name in names)
    run = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin"],
        input=source + "\n" + queries,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
    )
    if run.returncode:
        print(run.stdout)
        run.check_returncode()
    used = check_axioms(run.stdout, names)
    print(f"补充模型已检查 {len(names)} 条定理，公理依赖 {', '.join(sorted(used))}")


def verify(modules: list[str], statements: list[str]):
    # 在已经配置好 Mathlib 的 lake env 中运行，无须修改当前工程或全局工具链。
    with tempfile.TemporaryDirectory(prefix="wpdu-proof-") as temp:
        path = os.pathsep.join(filter(None, (temp, os.getenv("LEAN_PATH"))))
        env = dict(os.environ, LEAN_PATH=path)
        lean = ["lean", "-DwarningAsError=true"]
        subprocess.run(["lean", "--version"], check=True, env=env)
        for module in modules:
            dst = str(Path(temp) / f"{module}.olean")
            print(f"编译 {module}", flush=True)
            subprocess.run(
                [*lean, "-o", dst, f"{module}.lean"], cwd=PROOFS, env=env, check=True
            )
        queries = "".join(f"import {m}\n" for m in modules)
        queries += "".join(f"#print axioms {name}\n" for name in statements)
        result = subprocess.run(
            [*lean, "--stdin"],
            cwd=temp,
            input=queries,
            env=env,
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
        )
        if result.returncode:
            print(result.stdout)
            result.check_returncode()
        used = check_axioms(result.stdout, statements)
        print(f"已检查 {len(modules)} 份 Lean 源文件、{len(statements)} 个声明")
        print("公理依赖", ", ".join(sorted(used)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--imports", action="store_true", help="仅列出需要预编译的 Mathlib 模块"
    )
    options.add_argument(
        "--audit-only", action="store_true", help="仅核对补充模型，无需 Mathlib"
    )
    args = parser.parse_args()
    if args.audit_only:
        verify_audit()
    else:
        modules, statements, imports = scan()
        if args.imports:
            print("\n".join(imports))
        else:
            verify(modules, statements)
            verify_audit()
