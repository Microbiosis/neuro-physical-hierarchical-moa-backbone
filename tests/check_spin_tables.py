"""逐点核对 P42 的动量标签、30 个色散值与 42 个能隙值。"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybrid_moa_vl_operator_suite.spin_chirality import ks_omega as omega


def compare(name, actual, expected, tolerance, errors):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        errors.append(f"{name} 形状不符或含非有限值，形状为 {a.shape} 和 {b.shape}")
        return float("inf")
    delta = np.abs(a - b)
    worst = float(delta.max())
    if worst >= tolerance:
        i = int(delta.argmax())
        errors.append(f"{name} 第 {i + 1} 项为 {a.flat[i]}，预期为 {b.flat[i]}")
    return worst


def check_tables(grid_only=False):
    errors = []
    xs = (1., .7, .5, .4, .3, .2)
    ns = (8, 10, 12, 14, 16, 18)
    gap_xs = (*xs[:-1], .25, xs[-1])
    grid = 2 * np.pi * np.arange(5) / 16
    if omega.SCAN_N != 16 or set(omega.OMEGA_SCAN) != set(xs):
        errors.append("一维表需要 N=16 和六个指定耦合值")
    if tuple(omega.GAP_2D_NS) != ns or set(omega.GAP_2D) != set(gap_xs):
        errors.append("二维表需要指定的七个耦合值和六种格点尺寸")
    compare("SCAN_K", omega.SCAN_K, grid, 1e-9, errors)
    for key, values in omega.OMEGA_SCAN.items():
        if len(values) != 5 or not np.isfinite(values).all():
            errors.append(f"色散表 x={key} 应有 5 个有限读数")
    for key, values in omega.GAP_2D.items():
        if len(values) != 6 or not np.isfinite(values).all():
            errors.append(f"能隙表 x={key} 应有 6 个有限读数")
    if grid_only:
        return errors

    # 单独核对求解器给出的动量和频率，避免截短列表掩盖漏点。
    k_error = w_error = gap_error = 0.
    for x in xs:
        k, w, _ = omega.dispersion(16, x)
        k_error = max(k_error, compare(f"动量 x={x}", k, grid, 1e-9, errors))
        diff = compare(f"色散 x={x}", w, omega.OMEGA_SCAN.get(x, ()), 1e-5, errors)
        w_error = max(w_error, diff)
        print(f"色散 x={x} 最大差 {diff:.3e}", flush=True)
    for x in gap_xs:
        values = [omega.gap_2d(n, x) for n in ns]
        diff = compare(f"能隙 x={x}", values, omega.GAP_2D.get(x, ()), 1e-5, errors)
        gap_error = max(gap_error, diff)
        print(f"能隙 x={x} 最大差 {diff:.3e}", flush=True)
    print(f"求解器动量最大差 {k_error:.3e}，30 个色散值最大差 {w_error:.3e}，"
          f"42 个能隙值最大差 {gap_error:.3e}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-only", action="store_true", help="只查标签、表形状与有限性，跳过重算")
    errors = check_tables(parser.parse_args().grid_only)
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
