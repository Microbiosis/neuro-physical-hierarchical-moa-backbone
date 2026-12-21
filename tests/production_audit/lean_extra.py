"""只在本进程登记合并请求 #2 的八条声明，沿用原编译和公理检查。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from formal import verify_wpdu as verifier

EXTRA = "CrossModalSemigroupClosure"
NAMES = (
    "info_state_unitary_norm_sq", "doubly_stochastic_mixing_contraction",
    "cptp_dissipation_preserves_psd", "cptp_dissipation_preserves_trace",
    "semigroup_depth_k_contraction", "negative_dt_dissipation_blowup",
    "common_support_sr_conformal_invariance", "private_fiber_energy_preserved",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imports", action="store_true")
    args = parser.parse_args()
    previous = verifier.EXPECTED
    try:
        if previous.get(EXTRA, len(NAMES)) != len(NAMES):
            raise ValueError("新增声明计数已变动，需要核对")
        verifier.EXPECTED = {**previous, EXTRA: len(NAMES)}
        modules, names, imports = verifier.scan()
    finally:
        verifier.EXPECTED = previous
    rows = [n for n in names if n.startswith(EXTRA + ".")]
    if rows != [f"{EXTRA}.{n}" for n in NAMES]:
        raise ValueError("声明与审查时的名称不符")
    if args.imports:
        print("\n".join(imports))
        return
    print("这是附加验证，仅在内存中扩充文件清单。没有修改原验证命令或证明。")
    verifier.verify(modules, names)
    verifier.verify_audit()


if __name__ == "__main__":
    main()
