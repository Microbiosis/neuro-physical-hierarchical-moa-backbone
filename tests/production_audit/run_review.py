"""逐命令留存审查证据。某项失败时仍继续运行，整组返回非零。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.audit.operator_independence_verification import _review_revision
HERE = "tests/production_audit/"
ARCHIVE = "docs/operator_independence_2026-12-28.log"
AUDIT = "tests/audit/operator_independence_verification.py"
GOALS = ["formal/verify_operator_goals.py", "--coverage", "--gates", "--half", "--scores", "--spin"]
GROUPS = {
    "baseline": {
        "lean_plan": ["formal/verify_wpdu.py", "--imports"],
        "wpdu_archive": ["tests/check_wpdu_archive.py"],
        "archive": [AUDIT, "--check-log", ARCHIVE],
        "contract_cpu": ["tests/check_wpdu_completeness.py", "--device", "cpu"],
        "contract_cuda": ["tests/check_wpdu_completeness.py", "--device", "cuda"],
        "cross_suite": ["-m", "pytest", "-p", "no:cacheprovider", "-q", "tests/test_cross_modal_semigroup.py"],
        "minimal": [HERE + "inventory.py", "--minimal"],
        "inventory": [HERE + "inventory.py", "--history"],
    },
    "sample": {
        "probe_cpu": [HERE + "probe.py"],
        "probe_gpu": [HERE + "probe.py", "--device", "cuda"],
        "dist2": [HERE + "distributed.py"],
        "blocks_cpu": [HERE + "blocks.py"],
        "blocks17": [HERE + "blocks.py", "--cuda"],
        "blocks32": [HERE + "blocks.py", "--cuda", "--length", "32"],
    },
    "controls": {
        "control_cpu": [HERE + "probe.py", "--only", "controls"],
        "control_gpu": [HERE + "probe.py", "--only", "controls", "--device", "cuda"],
        "norm_devices": [HERE + "norm_devices.py"],
        "dispatch": [HERE + "dispatch.py"],
    },
    "replay": {
        "replay_cpu": [HERE + "replay.py"],
        "replay_gpu": [HERE + "replay.py", "--device", "cuda"],
    },
    "plugin": {
        "zero_gloo": ["tests/plugin_acceptance/worker_zero3_gloo.py"],
        "sequence": ["tests/plugin_acceptance/check_sequence_parallel.py"],
        "nbsc": ["tests/plugin_acceptance/test_nbsc_omega.py"],
        "gpu_viz": ["viz/check_gpu_launch.py"],
        "experiment": ["tests/exp_cross_modal_msa_vs_cosine.py"],
    },
    "regression": {
        "pytest": ["-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"],
        "smoke": ["smoke_test.py"],
    },
    "spin": {
        "spin_tables": ["tests/check_spin_tables.py"],
        "coverage": ["tests/check_operator_coverage.py", "--full-spin"],
        "spin_full": ["-m", "tests.physics_checks.spin_chirality", "--require-full"],
    },
    "lean": {
        "lean_archive": [*GOALS, "--archive", ARCHIVE],
        "lean_core": GOALS,
        "lean_extra": ["formal/verify_wpdu.py", "--audit-only"],
        "lean_audit": ["lean", "-DwarningAsError=true", "formal/LeanAudit.lean"],
    },
    "full": {"audit_native": [AUDIT]},
    "isolation": {
        "family_original": [HERE + "isolation.py", "--family", "--original"],
        "audit_expanded": [HERE + "isolation.py"],
    },
}


def run(name, args, base, cwd=ROOT, timeout=7200, env=None, python=True):
    started = datetime.now(timezone.utc).isoformat()
    clock = time.monotonic()
    path = base / (name + ".log")
    meta = base / (name + ".meta")
    if meta.exists() or path.exists():
        raise FileExistsError(f"已有同名证据，请另选输出目录 {name}")
    cmd = [sys.executable, "-B", "-u", *args] if python else list(args)
    print(f"运行 {name}", flush=True)
    with path.open("xb") as log:
        try:
            child = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, stdout=log, stderr=subprocess.STDOUT)
            code = child.returncode
        except subprocess.TimeoutExpired:
            code = 124
        except OSError as exc:
            log.write(str(exc).encode("utf-8"))
            code = -1
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    info = {"name": name, "code": code, "start": started,
            "seconds": round(time.monotonic() - clock, 2), "head": revision.stdout.strip() or None,
            "args": ["python", "-B", "-u", *args] if python else cmd,
            "review_revision": _review_revision(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    meta.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    print(f"{name} 退出码 {code}，用时 {info['seconds']} 秒", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", nargs="+", help="仅运行所选组内的命令名")
    args = parser.parse_args()
    plans = {k: v for g in args.groups for k, v in GROUPS[g].items()}
    if args.only and not set(args.only) <= plans.keys():
        parser.error("指定命令不在所选组内")
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    codes = []
    for name, cmd in plans.items():
        if args.only and name not in args.only:
            continue
        codes.append(run(name, cmd, args.out, python=cmd[0] != "lean", env=env))
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
