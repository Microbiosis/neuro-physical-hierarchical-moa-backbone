"""小规模数据流审查。退出码 0 表示所选断言通过，1 为反例，2 为执行异常。"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SEED = 20261220


class Evidence:
    def __init__(self, device):
        self.device = device
        self.rows = []

    def check(self, name, passed, **data):
        status = "观察" if passed is None else ("通过" if bool(passed) else "反例")
        self.rows.append({"id": name, "status": status, **data})

    def error(self, name, exc):
        self.rows.append({"id": name, "status": "异常", "reason": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc(file=sys.stderr)


def clean(x):
    if isinstance(x, (tuple, list)):
        return [clean(y) for y in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else str(x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--only", nargs="+", help="只运行指定组")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("请求运行显卡对照，但当前环境无可用显卡")
    evidence = Evidence(args.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    groups = ("cross", "streams", "numerics")
    selected = args.only or groups
    if any(m not in (*groups, "controls") for m in selected):
        parser.error("可用组为 " + ", ".join((*groups, "controls")))
    for module in selected:
        for fn in importlib.import_module(module).CASES:
            # 单项固定种子，避免因其他项提前结束而改变数据。
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            try:
                fn(evidence)
                if args.device == "cuda":
                    torch.cuda.synchronize()
            except Exception as exc:
                evidence.error(f"{module}.{fn.__name__}", exc)
    rows = evidence.rows
    ids = [r["id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError("证据为空或编号重复")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("通过", "反例", "观察", "异常")}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    data = {
        "revision": revision.stdout.strip() or None, "seed": SEED, "device": args.device,
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "groups": selected, "counts": counts, "items": rows,
    }
    print(json.dumps(clean(data), ensure_ascii=False, allow_nan=False, indent=2))
    return 2 if counts["异常"] else int(counts["反例"] > 0)


if __name__ == "__main__":
    sys.exit(main())
