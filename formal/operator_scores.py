"""独立重算第五维的四折分数，供 Lean 验收使用。"""
import json
import math
from pathlib import Path
import re

import numpy as np


def measure_scores():
    """沿用审计样本和原始算子，以增广最小二乘独立重算岭回归。"""
    from tests.audit import operator_independence_verification as audit

    rng = np.random.default_rng(2026)
    x = rng.standard_normal((8, 24, 32)) * 0.7
    dy = rng.standard_normal(x.shape)
    outputs, _ = audit.evaluate_all_14_domain_operators_independently(x, dy)
    names = audit.DOMAIN_OPERATOR_NAMES
    if len(outputs) != 14 or len(names) != 14 or len(set(names)) != 14:
        raise ValueError("第五维需要 14 个不同的算子")
    noise = rng.standard_normal(x.shape) * 0.02
    folds = audit._cv_fold_indices(x.shape[0] * x.shape[1], 4)

    def score(columns, weights):
        width = len(columns)
        values = []
        for fit, valid in folds:
            # 加入 sqrt(1e-4) I 及相应零目标，避免复用原审计的正规方程求解。
            design, target, valid_design, valid_target = audit._fold_local_score_data(
                x, outputs, weights, noise, fit, valid
            )
            xt = design[:, :, columns].reshape(-1, width)
            yt = target.ravel()
            w = np.linalg.lstsq(np.vstack((xt, 0.01 * np.eye(width))),
                                np.concatenate((yt, np.zeros(width))), rcond=None)[0]
            xv = valid_design[:, :, columns].reshape(-1, width)
            yv = valid_target.ravel()
            values.append(1 - np.sum((yv - xv @ w) ** 2) / np.sum((yv - yv.mean()) ** 2))
        return float(np.mean(values))

    def reading(full, reduced):
        return full, reduced, full - reduced

    weights = np.ones(14) / math.sqrt(14)
    full = score(list(range(14)), weights)
    main = {name: reading(full, score([k for k in range(14) if k != i], weights))
            for i, name in enumerate(names)}
    weights[-1] = 0
    return main, reading(score(list(range(14)), weights), score(list(range(13)), weights))


def verify_logged_scores(lines, main, control):
    """八位小数允许半个末位的舍入差，另留 1e-14 给两种求解路径。"""
    full, observed, negative = [], {}, []
    for line in lines:
        line = line.strip()
        if line.startswith("合成目标的完整模型四折 R2"):
            full.append(float(line.split("=")[-1]))
        elif line.startswith("删除 ["):
            row = re.fullmatch(r"删除 \[([^\]]+)\] \| R2=(\S+) \| Delta R2 = (\S+)", line)
            if not row or row[1].strip() in observed:
                raise ValueError(f"第五维删列记录重复或格式错误 {line}")
            observed[row[1].strip()] = float(row[2]), float(row[3])
        elif line.startswith("负对照（第 14 路权重为零）"):
            negative.append(tuple(float(v.split("=")[-1]) for v in line.split("|")))
    if len(full) != 1 or set(observed) != set(main) or len(negative) != 1 or len(negative[0]) != 3:
        raise ValueError("第五维必须有唯一的完整分数、14 个删列结果和一个负对照")

    def compare(name, got, want, tolerance):
        for a, b, limit in zip(got, want, tolerance, strict=True):
            if not math.isfinite(a) or not abs(a - b) <= limit + 1e-14:
                raise ValueError(f"第五维 {name} 记录值 {a} 与独立重算值 {b} 不一致")

    for name, values in main.items():
        compare(name, (full[0], *observed[name]), values, (5e-9, 5e-9, 5e-9))
    compare("负对照", negative[0], control, (5e-9, 5e-9, 5e-17))


def score_proof(archive: Path | None = None) -> str:
    main, control = measure_scores()
    if archive is not None:
        verify_logged_scores(archive.read_text(encoding="utf-8-sig").splitlines(), main, control)

    def encode(scores):
        values = []
        for score in scores:
            if not math.isfinite(score):
                raise ValueError("第五维得分非有限")
            n, d = score.as_integer_ratio()
            values.append(f"(({n} : Rat) / {d})")
        return "⟨" + ", ".join(values) + "⟩"

    rows = ",\n".join(f"({json.dumps(name)}, {encode(scores)})" for name, scores in main.items())
    return f"""
namespace OperatorGoals.Coverage
def measuredScores : List (String × V04.Scores) := [{rows}]
def controlScores : V04.Scores := {encode(control)}
set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
example : measuredScores.length = 14 ∧ (measuredScores.map Prod.fst).Nodup ∧
    ∀ row ∈ measuredScores, scoresPass row.2 controlScores := by
  unfold scoresPass V04.Acceptance
  decide +kernel
end OperatorGoals.Coverage
"""
