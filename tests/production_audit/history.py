"""从 Git 归档导出两个历史版本，以同一脚本重放。只在临时目录中放入审查脚本。"""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from run_review import ROOT, run, AUDIT, ARCHIVE

VERSIONS = ("8f7bddb88928341800664e18fbe40547acb8a3bd", "c6ec154f8301937f4e7e5d93d426a6695f281ab2")
TEST = "tests/check_wpdu_completeness.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    failed = []
    for rev in VERSIONS:
        with tempfile.TemporaryDirectory(prefix="moa-history-") as tmp:
            dest = Path(tmp)
            archive = subprocess.check_output(["git", "archive", "--format=zip", rev, "--",
                                               AUDIT.split("/")[0], "smoke_test.py", "tests",
                                               "formal", "docs/lean", "docs/*.log"], cwd=ROOT)
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                z.extractall(tmp)
            path = dest / TEST
            if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != (ROOT / TEST).read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError("历史脚本与当前探针不一致")
            path.write_bytes((ROOT / TEST).read_bytes())
            cases = {"contract": [TEST, "--device", "cpu"]}
            if (dest / ARCHIVE).exists():
                cases.update(archive=["tests/check_wpdu_archive.py"], lean=["formal/verify_wpdu.py", "--imports"])
            for key, command in cases.items():
                name = f"{rev[:7]}_{key}"
                failed.append(run(name, command, args.out, cwd=dest, env=env))
                meta = args.out / (name + ".meta")
                record = json.loads(meta.read_text(encoding="utf-8"))
                record["tested_commit"] = rev
                meta.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return int(any(failed))


if __name__ == "__main__":
    sys.exit(main())
