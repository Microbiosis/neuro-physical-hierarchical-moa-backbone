"""WPDU 声明与实现的对照检查。存在反例时返回非零，详见 docs/WPDU_COMPLETENESS.md。"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import smoke_test
from hybrid_moa_vl_operator_suite import schrodinger_wpdu_operators as wp
from hybrid_moa_vl_operator_suite.audit import (
    operator_independence_verification as audit,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    compositional_synergy_operator as cs,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    hybrid_interleaved_operator as hi,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    riemannian_msa_diagnostics as msa,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    snn_lnn_hybrid_operator as sl,
)

ROOT = Path(__file__).resolve().parents[1]


class WPDUContracts(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        torch.manual_seed(20261219)

    def test_01_optional_scipy(self):
        """只屏蔽 SciPy，项目主包仍应允许用户使用不依赖 SciPy 的算子。"""
        code = """
import sys
import numpy as np

# 与未安装时相同，缺失的模块名应是 scipy 本身，避免误报已有的 scipy.sparse 可选导入。
class WithoutScipy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "scipy":
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")

sys.meta_path.insert(0, WithoutScipy())
import hybrid_moa_vl_operator_suite
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import WPDUConfig
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import riemannian_msa_diagnostics as msa
WPDUConfig()
d, lo, hi = msa.spectral_ratio_distance_np(np.diag([1., 4.]), np.eye(2), ridge=0.)
np.testing.assert_allclose([d, lo, hi], [0.5, 1., 4.], atol=1e-12, rtol=0)
"""
        run = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True
        )
        self.assertEqual(
            run.returncode, 0, run.stderr.decode("utf-8", "replace")[-420:]
        )

    def test_02_isolation_plan(self):
        """动态发现新增模块，分别与两个独立清单对照。"""
        paths = {
            f"schrodinger_wpdu_operators/{p.name}"
            for p in Path(wp.__file__).parent.glob("*.py")
            if not p.name.startswith("_")
        }
        self.assertTrue(paths)
        smoke = {name.replace(".", "/") + ".py" for name in smoke_test.STANDALONE}
        missing = {
            "smoke": sorted(paths - smoke),
            "audit": sorted(paths - set(audit.STANDALONE_OPERATOR_FILES)),
        }
        self.assertFalse(any(missing.values()), missing)

    def test_03_hybrid_energy(self):
        """单位分支沿第一轴，稀疏读出沿第二轴，逐通道门选择各自的强分量。"""
        cfg = hi.HybridInterleavedConfig(
            embed_dim=2, block_size=1, woodbury_rank=1, top_k=1, alpha=0.0
        )
        z = np.array([[1, 0]], dtype=np.complex128)
        ref = hi.hybrid_interleaved_forward_np(
            z, np.zeros((1, 1, 1)), z, z, z[:, ::-1], np.array([[0.01, 0.99]]), cfg
        )
        layer = hi.HybridInterleavedBlock(cfg).double().to(self.device)
        with torch.no_grad():
            layer.path_a.v_proj.weight.copy_(torch.eye(4)[[1, 0, 3, 2]])
            b = math.log(99)
            layer.gate_proj.bias.copy_(torch.tensor([-b, b], dtype=torch.float64))
            out = layer(torch.tensor(z, device=self.device)[None])
        self.assertLessEqual(
            max(ref.energy_ratio, out.energy_ratio),
            1 + 1e-10,
            (ref.energy_ratio, out.energy_ratio),
        )

    def test_04_born_top_k(self):
        """能量最高与相关性最高的候选不同。不存在并列分数。"""
        x = torch.tensor([[[2.0], [-1.0]]], dtype=torch.complex128, device=self.device)
        p = x[0].cpu().numpy()
        ref = hi.causal_born_sparse_kv_np(p, p, p, p, top_k=1)
        layer = hi.CausalBornSparseKVLayer(1, top_k=1).double().to(self.device)
        with torch.no_grad():
            for proj in (layer.q_proj, layer.k_proj, layer.v_proj):
                proj.weight.copy_(torch.eye(2))
            out = layer(x)[0].cpu().numpy()
        np.testing.assert_allclose(out, ref, atol=1e-10, rtol=1e-10)

    def _swap(self, mode):
        """秩一 Kraus 族只有一个交换矩阵，随机轨迹也只有一种选择。"""
        cfg = cs.CompositionalSynergyConfig(
            embed_dim=2, low_rank=1, kraus_rank=1, dissipation_mode=mode
        )
        psi = np.array([[2.0, 0.0]], dtype=np.complex128)
        swap = np.array([[[0.0, 1.0], [1.0, 0.0]]])
        ref = cs.compositional_synergy_step_np(
            psi,
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.array([[1.0], [0.0]]),
            np.zeros((1, 1)),
            np.zeros(6),
            np.array([[30.0]]),
            swap,
            cfg,
        )
        layer = cs.CompositionalSynergyBlock(cfg).double().to(self.device)
        with torch.no_grad():
            for param in layer.parameters():
                param.zero_()
            layer.stage1_unitary.q_real[0, 0] = 1
            layer.stage2_mixer.butterfly_logits.fill_(30)
            layer.stage3_kraus.k_real.copy_(torch.tensor(swap))
            out = layer(torch.tensor(psi, device=self.device)[None])
        return ref, out

    def test_05_dissipation_modes(self):
        """每种模式分别与参考路径比对，不要求不同物理模型一定给出不同值。"""
        errors = {}
        for mode in ("kraus", "mcwf", "lindblad", "stinespring"):
            ref, out = self._swap(mode)
            errors[mode] = float(
                np.max(np.abs(out.output[0].cpu().numpy() - ref.output))
            )
        self.assertTrue(all(v <= 1e-9 for v in errors.values()), errors)

    def test_06_synergy_energy(self):
        """检验四阶段实现是否满足深层能量定理要求的单层前提。"""
        ref, out = self._swap("kraus")
        self.assertLessEqual(
            max(ref.energy_ratio, out.energy_ratio),
            1 + 1e-10,
            (ref.energy_ratio, out.energy_ratio),
        )

    def test_07_nonzero_pure_state(self):
        """两个相等振幅对应同一纯态，整体缩放不应改变精确互补性。"""
        z = torch.full((1, 2, 1), 1e-3, dtype=torch.complex128, device=self.device)
        _, metrics = wp.wave_particle_duality_loss(z)
        self.assertAlmostEqual(metrics["V2_plus_D2"].item(), 1.0, places=10)

    def test_08_complex_pullback(self):
        """从实空间到复空间的等距映射 x → i x 的拉回度量为单位阵。"""
        x = torch.tensor([1.0, 2.0], dtype=torch.float64, device=self.device)
        # 两端都关闭对角正则化，同时用解析结果核对数值差分。
        ref = msa.pullback_metric_np(lambda u: 1j * u, x.cpu().numpy(), ridge=0.0)
        np.testing.assert_allclose(ref, np.eye(2), atol=1e-9, rtol=0)
        g = msa.PullbackMSADiagnostic().pullback_metric(lambda u: 1j * u, x)
        np.testing.assert_allclose(g.cpu().numpy(), ref, atol=1e-9, rtol=0)
        torch.testing.assert_close(
            g, torch.eye(2, device=x.device, dtype=x.dtype), atol=1e-12, rtol=0
        )

    def test_09_snn_layer_energy(self):
        """从零输入出发，检查实际堆叠是否满足相对层输入的非扩张前提。"""
        layer = (
            sl.SNNLNNHybridBlock(sl.SNNLNNHybridConfig(embed_dim=3))
            .double()
            .to(self.device)
        )
        with torch.no_grad():
            layer.lnn_cell.pot_proj.bias.fill_(1)
            layer.lnn_cell.cond_proj.bias.zero_()
            x = torch.zeros(1, 6, 3, dtype=torch.float64, device=self.device)
            out = layer(x)
        self.assertLessEqual(
            out.output.norm().item(),
            x.norm().item() + 1e-12,
            f"输出范数 {out.output.norm().item()}，报告比值 {out.energy_ratio}",
        )

    def test_10_silent_bypass(self):
        """硬门全关时检查实际执行次数，不能仅从结果相等推断计算被跳过。"""
        cfg = sl.SNNLNNHybridConfig(embed_dim=3, hard_event_gate=True)
        layer = sl.SNNLNNHybridBlock(cfg).to(self.device)
        calls = []
        hook = layer.lnn_cell.cond_proj.register_forward_hook(
            lambda *_: calls.append(1)
        )
        self.addCleanup(hook.remove)
        out = layer(torch.zeros(1, 6, 3, device=self.device))
        self.assertEqual(out.active_event_rate, 0)
        self.assertEqual(len(calls), 0)

    def test_11_nonfinite_mixing_report(self):
        """注入异常值后应显式拒绝，或者报告非有限的双随机误差。"""
        layer = cs.CompositionalSynergyBlock(
            cs.CompositionalSynergyConfig(embed_dim=2, low_rank=1)
        ).to(self.device)
        with torch.no_grad():
            layer.stage2_mixer.b3_logits.fill_(float("nan"))
            try:
                out = layer(
                    torch.ones(1, 3, 2, device=self.device, dtype=torch.complex64)
                )
            except (ValueError, FloatingPointError):
                return
        self.assertFalse(
            math.isfinite(out.doubly_stochastic_error),
            f"输入含 NaN，报告值 {out.doubly_stochastic_error}",
        )

    def test_12_output_to_dict(self):
        """训练时转字典应保留原计算图。"""
        layer = wp.SchrodingerWPDUBlock(wp.SchrodingerWPDUConfig(d_model=3)).to(
            self.device
        )
        x = torch.ones(1, 4, 3, device=self.device, requires_grad=True)
        out = layer(x)
        self.assertIs(out.to_dict()["y"], out.y)

    def test_13_image_boundary(self):
        """非整块图像应保留尺寸或明确拒绝，不能静默裁掉边缘。"""
        cfg = wp.WorldModelConfig(img_size=6, patch_size=2, d_model=4, n_layers=1)
        layer = wp.MultimodalSchrodingerWorldModel(cfg).to(self.device)
        x = torch.randn(1, 3, 5, 7, device=self.device)
        try:
            out = layer(x, torch.tensor([[1, 2, 3]], device=self.device))
        except ValueError:
            return
        self.assertEqual(out.next_img.shape, x.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    WPDUContracts.device = parser.parse_args().device
    unittest.main(argv=[sys.argv[0]], verbosity=2)
