"""在可识别的共享指标张量上检验几何代价与有限精度下界。"""

from __future__ import annotations

import math

import numpy as np
import torch

from hybrid_moa_vl_operator_suite.moa_operators import NumpyMoAOperatorKernels
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    compositional_synergy_operator as comp,
    cross_modal_semigroup as cm,
    snn_lnn_hybrid_operator as snn,
)
from tests.physics_checks.spin_chirality import ks_mps


def cut_bound(r: int, b: int, q: int, eps: float) -> float:
    """预印本第 2 节。仅当目标是共享指标之积并满足两项误差假设时适用。"""
    if r < 1 or b < 0 or q < 1 or not 0 <= eps < 1:
        raise ValueError("需要正秩、非负分母位数、正整除位数和小于一的相对误差")
    t = 1 - eps**2
    return t * r * (q - math.log2(1 + eps / math.sqrt(t))) / (q + b)


def mode_ranks(t: np.ndarray) -> list[int]:
    return [int(np.linalg.matrix_rank(np.moveaxis(t, i, 0).reshape(n, -1)))
            for i, n in enumerate(t.shape)]


def bilinear(d: int) -> np.ndarray:
    """隔离视觉、文本与输出三端共享的通道标签，去掉两条一元支路。"""
    a = np.zeros(d)
    v = np.broadcast_to(np.eye(d)[:, None], (d, d, d))
    t = v.transpose(1, 0, 2)

    def f(x, y):
        return NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
            x, y, np.zeros_like(v), a, a, np.ones(d), lam_norm=0.0
        )[0]

    return f(v, t) - f(v, 0 * t) - f(0 * v, t) + f(0 * v, 0 * t)


def three_sites() -> dict:
    d = 8
    target = bilinear(d)
    eye = np.eye(d)
    diagonal = np.einsum("ia,ib,ic->abc", eye, eye, eye)
    np.testing.assert_array_equal(target, diagonal)
    # 将第三腿送入仓库的混合器，是受控串接实验，库内没有默认编排。
    rows = {}
    for key, logit in (("equal", 0.0), ("biased", math.log(3))):
        z = comp.butterfly_cascade_apply_np(target, np.full((3, 4), logit))
        rows[key] = {"ranks": mode_ranks(z),
                     "relative_error": float(np.linalg.norm(z - target) / np.linalg.norm(target)),
                     "grid_1_over_8": bool(np.array_equal(8 * z, np.rint(8 * z)))}
    return {
        "target": mode_ranks(target), **rows,
        "unit_triangle_target": 1.5 * math.log2(d),
        "required_output_rank": cut_bound(d, b=3, q=8, eps=0.1),
    }


def butterfly() -> dict:
    """对全套基向量调用实际代码，区分液态支路和含脉冲旁路的总输出。"""
    rows = {}
    for d in (6, 8, 16, 32):
        mixer = comp.MultiscaleBirkhoffButterflyMixer(d).double()
        cell = snn.SNNLNNHybridBlock(snn.SNNLNNHybridConfig(embed_dim=d)).double()
        eye = torch.eye(d, dtype=torch.float64)
        u = torch.complex(eye, torch.zeros_like(eye))
        pair = mixer(u, return_error=True)
        mix = pair[0].real.detach().numpy()
        liquid = cell._butterfly_mix(eye, cell.butterfly_logits.sigmoid()).detach().numpy()
        logits = mixer.butterfly_logits.detach().numpy()
        direct = comp.butterfly_cascade_matrix_np(d, logits).T
        with torch.no_grad():
            mixer.butterfly_logits.fill_(math.log(3))
            control = mixer(u).real.numpy()
        rows[str(d)] = {
            "real_rank": int(np.linalg.matrix_rank(mix)),
            "liquid_rank": int(np.linalg.matrix_rank(liquid)),
            "doubly_stochastic_error": float(pair[1]),
            "max_diff_to_numpy": float(np.max(np.abs(direct - mix))),
            "control_rank": int(np.linalg.matrix_rank(control)),
            "control_min_sigma": float(np.linalg.svd(control, compute_uv=False)[-1]),
        }
    # 对六个排列权重做灵敏度分析。非均匀蝶形对照避免把通道秩损失归到 B3。
    psi = torch.complex(eye, eye)

    def readout(logits):
        out = torch.func.functional_call(mixer, {"b3_logits": logits}, (psi,))
        return torch.view_as_real(out)

    j = torch.autograd.functional.jacobian(readout, mixer.b3_logits).reshape(-1, 6)
    return {"channels": rows, "b3_singular_values": torch.linalg.svdvals(j).tolist()}


def modality() -> dict:
    """检查离散混合基线，以及连续整层在零/相等/单侧生成元下的复合关系。"""
    d = 8
    layer = cm.CrossModalSemigroupLayer(cm.CrossModalSemigroupConfig(d, lindblad_gamma=0)).double()
    eye = torch.eye(2 * d, dtype=torch.float64)
    rows = {}
    generator = torch.arange(d * d, dtype=torch.float64).reshape(d, d)
    generator = (generator - generator.transpose(-1, -2)) / generator.norm()

    def measure(model, logit, scale_a, scale_b):
        with torch.no_grad():
            model.mix_logit.fill_(logit)
            model.skew_a.copy_(scale_a * generator)
            model.skew_b.copy_(scale_b * generator)

            def step(x, t):
                return torch.cat(model(x[:, :d], x[:, d:], dt=t), dim=-1)

            a = step(eye, 0.0)
            diff = eye[:d] - eye[d:]
            common = eye[:d] + eye[d:]
            return {
                "rank": int(torch.linalg.matrix_rank(a)),
                "zero_time_relative_error": float(torch.linalg.norm(a - eye) / torch.linalg.norm(eye)),
                "composition_max_error": float((step(step(eye, .25), .5) - step(eye, .75)).abs().max()),
                "difference_gain": float(torch.linalg.norm(step(diff, .25)) / torch.linalg.norm(diff)),
                "common_gain": float(torch.linalg.norm(step(common, .25)) / torch.linalg.norm(common)),
            }

    for name, logit in (("equal", 0.0), ("biased", math.log(3))):
        rows[name] = measure(layer, logit, 0.0, 0.0)

    continuous = cm.CrossModalSemigroupLayer(
        cm.CrossModalSemigroupConfig(d, lindblad_gamma=0.0, mix_mode="continuous")
    ).double()
    rows["zero"] = measure(continuous, 0.0, 0.0, 0.0)
    rows["equal_nonzero"] = measure(continuous, 0.0, 1.0, 1.0)
    rows["one_sided"] = measure(continuous, 0.0, 1.0, 0.0)
    rows["discrete_one_sided"] = measure(layer, 0.0, 1.0, 0.0)
    return rows


def mps() -> dict:
    """四个独立二值标签，两种站点次序。直接调用两格点分解。"""
    rows = {}
    for name, axes in (("separated", range(8)), ("adjacent", [0, 4, 1, 5, 2, 6, 3, 7])):
        y = np.eye(16).reshape((2,) * 8).transpose(axes)
        ranks = [int(np.linalg.matrix_rank(y.reshape(2**k, -1))) for k in range(1, 8)]
        target = y.reshape(16, 16)
        errors = {}
        for chi in (1, 2, 4, 8, 16):
            left, right = ks_mps._split(target, 8, 8, chi, True)
            z = left.reshape(16, -1) @ right.reshape(-1, 16)
            errors[str(chi)] = float(np.linalg.norm(z - target) / np.linalg.norm(target))
        rows[name] = {"ranks": ranks, "unit_line_cost": sum(map(math.log2, ranks)),
                      "middle_relative_error": errors}
    return rows
