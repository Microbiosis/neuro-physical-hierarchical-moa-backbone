"""核对算子规格，可选检查半精度方向、门控、物理自检、四折分数和隔离归档。"""
from __future__ import annotations

import argparse
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
FILES = ("Consistency", "Geometry", "Training", "Checks", "Metrics")
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def check_file(path: Path, evidence: str = "", *, env=None) -> int:
    """原文件和实测断言在同一次 Lean 调用中检查，不产生编译文件。"""
    code = path.read_text(encoding="utf-8") + "\n" + evidence
    namespaces, names = [], []
    for line in code.splitlines():
        if line.startswith("namespace "):
            namespaces.append(line.split()[1])
        elif line.startswith("end "):
            namespaces.pop()
        elif line.startswith("theorem "):
            names.append(".".join([*namespaces, line.split()[1]]))
    if not names:
        raise ValueError(f"{path} 未找到定理")
    commands = "".join(f"\n#print axioms {name}" for name in names)
    run = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin"], input=code + commands + "\n",
        text=True, encoding="utf-8", capture_output=True, check=True, env=env,
    )
    used = {a.strip() for group in re.findall(r"depends on axioms: \[([^]]*)\]", run.stdout)
            for a in group.split(",")}
    if used - ALLOWED_AXIOMS or any(f"'{name}'" not in run.stdout for name in names):
        raise ValueError(f"{path} 公理检查异常\n{run.stdout}")
    print(f"{path.name} 通过 {len(names)} 条定理" + ("，含实测断言" if evidence else ""))
    return len(names)


def measure_gates():
    import numpy as np
    import torch
    from hybrid_moa_vl_operator_suite import HybridPhysicalMoABlock

    def errors(block):
        x = torch.ones(1, 4, 8, dtype=torch.float64, requires_grad=True)
        block.zero_grad(set_to_none=True)
        y = block(x)
        y.sum().backward()
        a, b = x.detach().numpy(), y.detach().numpy()
        dx, dp = block.backward_analytical(a, np.ones_like(b))
        params = dict(block.named_parameters())
        if dp.keys() != params.keys():
            raise ValueError("解析梯度与模型参数清单不匹配")

        def diff(left, right):
            if left.shape != right.shape:
                raise ValueError("对照张量形状不同")
            return np.max(np.abs(left - right))

        # np.max 会保留 NaN，避免 Python 的 max 因顺序问题遗漏异常。
        return (diff(block(a), b), diff(dx, x.grad.numpy()),
                np.max([diff(dp[k], p.grad.numpy()) for k, p in params.items()]))

    readings = {}
    for stage in (0, 1, 3, 6):
        model = HybridPhysicalMoABlock(8)
        with torch.no_grad():
            getattr(model, f"gate_stage{stage}").add_(1)
        readings[f".edit .s{stage}"] = errors(model)
    model = HybridPhysicalMoABlock(8)
    errors(model)
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    readings[".optimizerStep"] = errors(model)
    restored = HybridPhysicalMoABlock(8, seed=101).float().double()
    restored.load_state_dict(model.state_dict())
    readings[".reload"] = errors(restored)
    return readings


def gate_proof(readings) -> str:
    """用浮点数实际表示的有理值，禁止先四舍五入再验收。"""
    def encode(value):
        if not math.isfinite(value):
            return "none"
        n, d = float(value).as_integer_ratio()
        return f"some (({n} : Rat) / {d})"

    rows = []
    for key in (".edit .s0", ".edit .s1", ".edit .s3", ".edit .s6", ".optimizerStep", ".reload"):
        values = ", ".join(encode(x) for x in readings[key])
        rows.append(f"  | {key} => ⟨{values}⟩")
    return "\n".join([
        "namespace OperatorGoals.OP01",
        "def measured : Change → Errors", *rows,
        "example : Acceptance measured := by",
        "  intro action",
        "  cases action with",
        "  | edit i => cases i <;> simp [measured, within] <;> grind",
        "  | optimizerStep => simp [measured, within] <;> grind",
        "  | reload => simp [measured, within] <;> grind",
        "end OperatorGoals.OP01",
    ])


def archive_proof(revision, expected, observed, rows) -> str:
    methods = {
        "standalone-import": "standaloneImport", "family-import": "familyImport",
        "standalone-import+self-test": "selfTest", "family-import+self-test": "selfTest",
    }
    entries = ",\n".join(
        f"⟨{json.dumps(k)}, .ran .{methods[method]} true⟩" for k, method in rows
    )
    return f"""
namespace OperatorGoals.V05
def observed : Archive := ⟨{json.dumps(observed)}, [{entries}]⟩
set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
example : allPassed {json.dumps(revision)} {json.dumps(expected)} observed = true := by decide
end OperatorGoals.V05
"""


# 2026-12-13 完整环境下的隔离计划。仅这九个库模块按计划只检查导入。
# 计划独立于待验日志，lattice4d 在这份计划中必须实际执行 SciPy 自检。
IMPORT_ONLY = {
    "spin_chirality/ks_lanczos.py", "spin_chirality/ks_mps.py",
    "spin_chirality/ks_photon.py", "spin_chirality/ks_photon_weight.py",
    "spin_chirality/ks_photon_mass.py", "spin_chirality/ks_dispersion.py",
    "spin_chirality/ks_omega.py", "payload/payload_core.py", "payload/viral_operator.py",
}


def read_archive(path: Path, *, check_plan: bool = False) -> str:
    from hybrid_moa_vl_operator_suite.audit import operator_independence_verification as audit

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    expected = audit.STANDALONE_OPERATOR_FILES
    revision = audit._suite_revision()
    audit._validate_isolation_log(lines, revision, expected)
    observed = next(s.strip().removeprefix("[SOURCE SHA256] ") for s in lines
                    if s.strip().startswith("[SOURCE SHA256] "))
    rows = [s.strip().removeprefix("[ISOLATED PASS] ").split(" | ", 1)
            for s in lines if s.strip().startswith("[ISOLATED PASS] ")]
    proof = archive_proof(revision, expected, observed, rows)
    if not check_plan:
        return proof
    if not IMPORT_ONLY.issubset(expected):
        raise ValueError("隔离清单已变更，请核对仅导入模块的清单")
    plan = ",\n".join(f"({json.dumps(k)}, {json.dumps(k not in IMPORT_ONLY)})" for k in expected)
    return proof + f"""
namespace OperatorGoals.Coverage
def plan : List (String × Bool) := [{plan}]
set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
example : matchesPlan {json.dumps(revision)} plan V05.observed = true := by decide
end OperatorGoals.Coverage
"""


def check_coverage(evidence: str = "") -> int:
    """补充规格直接导入原有定义，临时编译产物只在本次检查中有效。"""
    with tempfile.TemporaryDirectory(prefix="lean-coverage-") as tmp:
        for name in ("OperatorChecks", "OperatorGeometry", "OperatorMetrics"):
            subprocess.run(
                ["lean", "-DwarningAsError=true", "-o", str(Path(tmp) / f"{name}.olean"), f"{name}.lean"],
                cwd=HERE, text=True, encoding="utf-8", capture_output=True, check=True,
            )
        env = dict(os.environ, LEAN_PATH=tmp)
        return check_file(HERE / "OperatorCoverage.lean", evidence, env=env)


def measure_half() -> str:
    """检查精确探针、斜向分量写回误差以及不同投影精度的适用范围。"""
    import torch
    from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import (
        vacuum_zpe_fluctuation_operators as optics,
    )

    def rat(value: float) -> str:
        if not math.isfinite(value):
            raise ValueError("半精度方向或局部导数不是有限数")
        n, d = value.as_integer_ratio()
        return f"(({n} : Rat) / {d})"

    info = torch.finfo(torch.float16)
    tiny = info.tiny
    rows = ["namespace OperatorGoals.Coverage",
            f"example : {rat(tiny)} = 1 / 16384 ∧ {rat(info.max)} = 65504 := by decide +kernel"]
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    # 正横轴取纵向扰动，正纵轴取横向扰动。阈值的前驱与阈值分别落入两个分支。
    radii = [0., tiny - 2.0 ** -24, tiny, 2 * tiny]
    controls = (torch.bfloat16, torch.float32, torch.float64)
    # 横纵坐标以 2⁻²⁴ 为单位。后两项来自网格中超出单次舍入估计的反例。
    oblique = ((13, 1024, 0.), (-1665, 1024, 1e-4), (-1444, 1011, 1e-4), (-830, 983, 1e-4))
    # 横纵坐标和半径以 2⁻²⁴ 为单位，最后一行用 3:4:5 验证斜向反传。
    dmax, pmax = 2047 / 512, 2047 / 256
    backward = ((0, 1023, 1023, dmax, 0., pmax), (1024, 0, 1024, 0., dmax, pmax),
                (0, 1024, 1024, -dmax, 0., -pmax), (768, 1024, 1280, 5/4, -15/16, 25/8))
    for device in devices:
        r = torch.tensor(radii, device=device, dtype=torch.float16)
        for dx, dy in ((0, 1), (1, 0)):
            x = (dy * r).requires_grad_()
            y = (dx * r).requires_grad_()
            c, s = optics._stokes_unit_coeffs(x, y)
            phase = optics._stokes_half_phase(x, y)
            variable = x if dx else y
            dc = torch.autograd.grad(c.sum(), variable, retain_graph=True)[0]
            ds = torch.autograd.grad(s.sum(), variable)[0]
            dt = torch.autograd.grad(phase.sum(), variable)[0]
            samples = torch.stack([x, y, r, c, s, dc, ds, dt], dim=1).detach().cpu().tolist()
            for sample in samples:
                a, b, radius, u, v, du, dv, angle = map(rat, sample)
                args = f"{a} {b} {radius} {dx} {dy}"
                rows.append(f"example : projectedStokes true {args} = (({u}, {v}), ({du}, {dv})) ∧ "
                            f"halfPhaseTangent {args} = {angle} := by decide +kernel")
        # 对角线上的半径为无理数，半角导数仍可用半径平方精确核对。
        x = torch.tensor([tiny / 2, tiny], device=device, dtype=torch.float16)
        y = x.clone().requires_grad_()
        dt = torch.autograd.grad(optics._stokes_half_phase(x, y).sum(), y)[0]
        for coord, slope in zip(x.tolist(), dt.tolist(), strict=True):
            a = rat(coord)
            rows.append(f"example : halfAngularRate {a} {a} 0 1 / 2 = {rat(slope)} := by decide +kernel")

        # 半精度会分别舍入各分量。实测横向单位扰动的方向导数，以及半角的两个偏导。
        for sx, sy, offset in oblique:
            x = torch.tensor(sx * 2.0 ** -24, device=device, dtype=torch.float16, requires_grad=True)
            y = torch.tensor(sy * 2.0 ** -24, device=device, dtype=torch.float16, requires_grad=True)
            c, s = optics._stokes_unit_coeffs(x, y, offset=offset)
            phase = optics._stokes_half_phase(x, y, offset=offset)
            dc = torch.autograd.grad(c, x, retain_graph=True)[0]
            ds = torch.autograd.grad(s, x)[0]
            tx, ty = torch.autograd.grad(phase, (x, y))
            args = " ".join(rat(v.item()) for v in (x.float() + offset, y, dc, ds, tx, ty))
            rows.append(f"example : writtenProbe {args} 5 3 := by unfold writtenProbe componentFits; decide +kernel")

        # 用实际的上游梯度反传，单独核对两处偏振投影的输入梯度。
        data = torch.tensor(backward, device=device, dtype=torch.float32)
        x, y, r = ((data[:, i] * 2.0 ** -24).half() for i in range(3))
        a, b, t = data[:, 3:].unbind(1)
        x.requires_grad_()
        y.requires_grad_()
        c, s = optics._stokes_unit_coeffs(x, y)
        phase = optics._stokes_half_phase(x, y)
        gx, gy = torch.autograd.grad((c, s), (x, y), (a, b))
        tx, ty = torch.autograd.grad(phase, (x, y), t)
        samples = torch.stack([x, y, r, a, b, t, gx, gy, tx, ty], dim=1).detach().cpu().tolist()
        for sample in samples:
            u, v, radius, ga, gb, gt, du, dv, tu, tv = map(rat, sample)
            rows.append(f"example : 0 ≤ {radius} ∧ {radius}^2 = {u}^2 + {v}^2 ∧ "
                        f"{ga}^2 + {gb}^2 ≤ (2047/512)^2 ∧ {gt}^2 ≤ (2047/256)^2 ∧ "
                        f"(halfStokes {u} {v} {radius} {ga} {gb}).2 = ({du}, {dv}) ∧ "
                        f"halfPhaseGradient {u} {v} {gt} = ({tu}, {tv}) := by decide +kernel")

        # 同一半径在其他投影精度下不回退，实际导数应仍为半径的倒数。
        for dtype in controls:
            x = torch.tensor(tiny / 2, device=device, dtype=dtype)
            y = torch.zeros_like(x, requires_grad=True)
            _, s = optics._stokes_unit_coeffs(x, y)
            ds = torch.autograd.grad(s, y)[0]
            a = rat(x.item())
            rows.append(f"example : (projectedStokes false {a} 0 {a} 0 1).2.2 = {rat(ds.item())} "
                        ":= by decide +kernel")
    print(f"已在 {'、'.join(devices)} 取得 {len(devices) * (2 * len(radii) + 2)} 组半精度精确对照、"
          f"{len(devices) * len(oblique)} 组写回误差样本、{len(devices) * len(backward)} 组反向梯度对照"
          f"和 {len(devices) * len(controls)} 组其他精度对照")
    return "\n".join([*rows, "end OperatorGoals.Coverage", ""])


def spin_proof(report) -> str:
    """传入原始残差，不依赖命令行退出码或 Python 汇总的最大值。"""
    expected = [f"P{i}" for i in range(1, 46)]
    rows = []
    for name, entry in report.items():
        if entry.get("exception"):
            raise ValueError(f"{name} 自检异常 {entry['exception']}")
        if entry.get("skipped"):
            skipped = [key for key in entry["detail"] if key.startswith("skipped")]
            raise ValueError(f"{name} 存在跳过项 {skipped}")
        metrics = []
        for key, value in entry["detail"].items():
            if key.startswith("skipped"):
                raise ValueError(f"{name} 包含跳过标记 {key}")
            if key.endswith("_magnitude"):
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} 的 {key} 不是有限数值残差")
            n, d = float(value).as_integer_ratio()
            metrics.append(f"⟨{json.dumps(key, ensure_ascii=False)}, .finite (({n} : Rat) / {d})⟩")
        identifier = json.dumps(name.split()[0], ensure_ascii=False)
        rows.append(f"⟨{identifier}, [{', '.join(metrics)}], [], []⟩")
    return f"""
namespace OperatorGoals.Coverage
set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
def measuredSpin : List V02.Check := [{', '.join(rows)}]
set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
example : fullAudit {json.dumps(expected)} measuredSpin := by
  unfold fullAudit hasResidual
  decide +kernel
end OperatorGoals.Coverage
"""


def measure_spin() -> str:
    from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin

    identifiers = [name.split()[0] for name, _ in spin._AUDIT_CHECKS]
    if len(identifiers) != 45 or set(identifiers) != {f"P{i}" for i in range(1, 46)}:
        raise ValueError("物理自检注册表必须各含一次 P1 至 P45")
    print("运行 P1 至 P45 物理自检，完整格点计算需要数分钟", flush=True)
    report = spin.run_physics_audit(verbose=False)
    if len(spin._AUDIT_CHECKS) != len(report):
        raise ValueError("自检注册项数量与报告不符，可能有重复名称")
    proof = spin_proof(report)
    count = sum(not key.endswith("_magnitude") for entry in report.values() for key in entry["detail"])
    print(f"已取得 {len(report)} 项、{count} 个残差，提交 Lean 检查", flush=True)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates", action="store_true", help="实测四路门控、优化器更新和载入后的误差")
    parser.add_argument("--archive", type=Path, help="用当前源码、清单与归档检查 V-05")
    parser.add_argument("--coverage", action="store_true", help="检查补充条件，提供归档时逐路径核对自检计划")
    parser.add_argument("--half", action="store_true", help="实测半精度方向及半角相位的局部导数")
    parser.add_argument("--spin", action="store_true", help="启用补充检查，实际执行 P1 至 P45 并核对逐项残差")
    parser.add_argument("--scores", action="store_true", help="启用补充检查，独立重算第五维并核对四折分数")
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parent))
    proofs = {}
    coverage = args.coverage or args.spin or args.scores or args.half
    extra = []
    if args.gates:
        proofs["Consistency"] = gate_proof(measure_gates())
    if args.half:
        extra.append(measure_half())
    if args.archive:
        archive = read_archive(args.archive, check_plan=coverage)
        if coverage:
            extra.append(archive)
        else:
            proofs["Checks"] = archive
    if args.scores:
        from formal.operator_scores import score_proof

        extra.append(score_proof(args.archive))
    if args.spin:
        extra.append(measure_spin())
    count = sum(check_file(HERE / f"Operator{name}.lean", proofs.get(name, "")) for name in FILES)
    if coverage:
        count += check_coverage("\n".join(extra))
    groups = len(proofs) + len(extra) + int(coverage and args.archive is not None)
    print(f"共 {count} 条定理，另检查 {groups} 组实测断言")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Lean 检查失败\n{exc.stdout}{exc.stderr}")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
