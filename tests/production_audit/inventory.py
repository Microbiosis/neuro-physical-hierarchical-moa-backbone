"""按文件系统重新发现实现、内核及证明，不以自检清单作为分母。"""
import argparse
import ast
import collections
import hashlib
import importlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PKG = "hybrid_moa_vl_operator_suite"
BASE = ROOT / PKG
sys.path.insert(0, str(ROOT))


def sources():
    return {p.relative_to(BASE).as_posix(): p.read_bytes() for p in BASE.rglob("*.py")}


def modules(files):
    return sorted(p for p in files if Path(p).stem not in ("__init__", "__main__")
                  and not p.startswith("audit/"))


def digest(files):
    # 与原归档相同的换行归一规则，独立从文件内容重算。
    h = hashlib.sha256()
    for p, data in sorted(files.items()):
        h.update(p.encode() + b"\0" + data.replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def kernels(data):
    nodes = list(ast.walk(ast.parse(data.decode("utf-8-sig"))))
    definitions = {n.name: n.lineno for n in nodes if isinstance(n, ast.FunctionDef)
                   and any(ast.unparse(d.func if isinstance(d, ast.Call) else d) == "triton.jit" for d in n.decorator_list)}
    launches, calls = collections.defaultdict(list), collections.defaultdict(list)
    for n in nodes:
        if not isinstance(n, ast.Call):
            continue
        if isinstance(n.func, ast.Subscript) and isinstance(n.func.value, ast.Name):
            launches[n.func.value.id].append(n.lineno)
        if isinstance(n.func, ast.Name):
            calls[n.func.id].append(n.lineno)
    return [{"name": name, "definition": line, "launch": sorted(launches[name]),
             "call": sorted(calls[name])} for name, line in sorted(definitions.items())]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def history():
    for rev in ("d59a65f", "8f7bddb", "c6ec154", "9f011b8"):
        data = git("archive", "--format=zip", rev, "--", PKG, "docs")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {p[len(PKG)+1:]: z.read(p) for p in z.namelist()
                     if p.startswith(PKG + "/") and p.endswith(".py")}
            sha = digest(files)
            matching = [p for p in z.namelist() if p.startswith("docs/operator_independence")
                        and p.endswith(".log") and f"[SOURCE SHA256] {sha}".encode() in z.read(p)]
            yield {"commit": git("rev-parse", rev).decode().strip(), "modules": len(modules(files)),
                   "sha256": sha, "matching_source": matching}


class BlockOptional:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"torch", "scipy", "triton"}:
            raise ModuleNotFoundError(f"审查时屏蔽 {fullname}", name=fullname)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimal", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.minimal:
        if {"torch", "triton", "scipy"} & sys.modules.keys():
            raise RuntimeError("可选依赖已在启动时加载")
        sys.meta_path.insert(0, BlockOptional())
    data = sources()
    rows = modules(data)
    pkg = importlib.import_module(PKG)
    for name in rows:
        importlib.import_module(PKG + "." + name[:-3].replace("/", "."))
    if args.minimal:
        print(json.dumps({"minimal_imports": rows, "exports": len(pkg.__all__)}))
        return
    import smoke_test
    from hybrid_moa_vl_operator_suite.audit import operator_independence_verification as audit

    declarations = {}
    for p in sorted((ROOT / "formal").glob("*.lean")) + sorted((ROOT / "docs/lean").rglob("*.lean")):
        src = p.read_text(encoding="utf-8-sig")
        declarations[p.relative_to(ROOT).as_posix()] = len(re.findall(r"^(?:theorem|lemma)\s+", src, re.M))
    entries = [{"path": p, "lines": len(data[p].splitlines()), "jit": kernels(data[p])} for p in rows]
    stats = collections.Counter("launch" if r["launch"] else "call" if r["call"] else "unseen"
                                for entry in entries for r in entry["jit"])
    own = set(rows)
    smoke = [k.replace(".", "/") + ".py" for k in smoke_test.STANDALONE]
    plan = list(audit.STANDALONE_OPERATOR_FILES)
    doc = {"revision": git("rev-parse", "HEAD").decode().strip(), "sha256": digest(data),
           "package_files": len(data), "lines": sum(len(f.splitlines()) for f in data.values()),
           "implementations": len(rows), "exports": len(pkg.__all__), "kernels": stats,
           "smoke_count": len(smoke), "smoke_difference": sorted(own ^ set(smoke)),
           "audit_count": len(plan), "audit_difference": sorted(own ^ set(plan)),
           "lean": declarations, "modules": entries}
    if args.history:
        doc["history"] = list(history())
    if doc["sha256"] != audit._suite_revision():
        raise ValueError("独立重算的源码摘要与原审计工具不同")
    print(json.dumps(doc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
