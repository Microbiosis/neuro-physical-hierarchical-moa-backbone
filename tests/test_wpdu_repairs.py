"""WPDU 修复回归，覆盖并列候选、跨样本隔离、随机轨迹、非有限值和梯度。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

from hybrid_moa_vl_operator_suite import schrodinger_wpdu_operators as wp
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
    compositional_synergy_operator as cs,
    hybrid_interleaved_operator as hi,
    riemannian_msa_diagnostics as msa,
    snn_lnn_hybrid_operator as sl,
)


class ReferenceTests(unittest.TestCase):
    def test_generalized_eigenvalues(self):
        # 共同的非正交合同变换不改变广义特征值，不要求安装 SciPy。
        a = np.array([[1.0, 2.0], [3.0, 5.0]])
        g = a.T @ np.diag([2.0, 8.0]) @ a
        d, lo, high = msa.spectral_ratio_distance_np(g, a.T @ a, ridge=0.0)
        np.testing.assert_allclose([d, lo, high], [0.5, 2.0, 8.0], atol=1e-10, rtol=0)

    def test_gate_projection_preserves_direction(self):
        cfg = hi.HybridInterleavedConfig(
            embed_dim=2, block_size=1, woodbury_rank=1, top_k=1, alpha=0
        )
        z = np.array([[1.0, 0]], dtype=complex)
        gate = np.array([0.01, 0.99])
        out = hi.hybrid_interleaved_forward_np(
            z, np.zeros((1, 1, 1)), z, z, z[:, ::-1], gate, cfg
        )
        raw = (1 - gate) * out.unitary_branch + gate * out.kv_branch
        self.assertGreater(np.linalg.norm(raw) ** 2, 1.96)
        np.testing.assert_allclose(
            out.output, raw / np.linalg.norm(raw), atol=1e-12, rtol=0
        )


@unittest.skipIf(torch is None, "需要 PyTorch")
class WPDURepairTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng()
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(20261220)
        self.devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def test_sparse_prefix_matches_reference(self):
        # 包括并列、全零前缀、长度非二次幂、k 大于序列长度。
        values = [[0, 0, 2, -2, 1j, 2j, -1], [1j, 2, -1j, 3j, 2, 2j, 5]]
        for device in self.devices:
            x = torch.tensor(values, device=device, dtype=torch.complex128).unsqueeze(
                -1
            )
            for k in (1, 3, 9):
                with self.subTest(device=device, k=k):
                    layer = hi.CausalBornSparseKVLayer(1, top_k=k).double().to(device)
                    with torch.no_grad():
                        for proj in (layer.q_proj, layer.k_proj, layer.v_proj):
                            proj.weight.copy_(torch.eye(2))
                    y = layer(x)
                    idx = layer._prefix_indices(
                        x[..., 0].abs().square(), min(k, x.shape[1])
                    )
                    for b, z in enumerate(x.cpu().numpy()):
                        ref = hi.causal_born_sparse_kv_np(z, z, z, z, top_k=k)
                        np.testing.assert_allclose(
                            y[b].detach().cpu().numpy(), ref, atol=1e-12, rtol=0
                        )
                        for t in range(len(z)):
                            order = np.argsort(-np.abs(z[: t + 1, 0]), kind="stable")[
                                :k
                            ]
                            row = idx[b, t]
                            self.assertEqual(row[row >= 0].tolist(), order.tolist())

    def test_partitioned_norm_and_future_gradients(self):
        for fmt in ("complex", "real_imag"):
            cfg = hi.HybridInterleavedConfig(
                embed_dim=3, block_size=3, woodbury_rank=2, interface=fmt
            )
            model = hi.HybridInterleavedStack(3, cfg).double()
            with torch.no_grad():
                for layer in model.layers:
                    layer.gate_proj.weight.normal_(std=5)
            z = torch.randn(2, 8, 3, dtype=torch.complex128)
            z[1, :3] = 0
            z.requires_grad_()
            out = model(z if fmt == "complex" else torch.view_as_real(z))
            y = out if fmt == "complex" else torch.view_as_complex(out)
            for pos in range(0, 8, 3):

                def energy(a):
                    return a[:, pos : pos + 3].abs().square().sum((1, 2))

                self.assertTrue((energy(y) <= energy(z) + 1e-11).all())
            y[:, :3].abs().sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertEqual(z.grad[:, 3:].abs().max().item(), 0)

    def test_deterministic_channels_and_density(self):
        for mode in ("kraus", "lindblad", "stinespring"):
            with self.subTest(mode=mode):
                cfg = cs.CompositionalSynergyConfig(
                    embed_dim=3, low_rank=2, kraus_rank=2, dissipation_mode=mode
                )
                layer = cs.CompositionalSynergyBlock(cfg).double()
                u = layer.stage1_unitary
                mixer = layer.stage2_mixer
                channel = layer.stage3_kraus
                with torch.no_grad():
                    u.v_pot.normal_()
                    mixer.b3_logits.normal_()
                    mixer.butterfly_logits.normal_()
                z = torch.randn(2, 5, 3, dtype=torch.complex128, requires_grad=True)
                y = layer(z)
                self.assertAlmostEqual(y.density_trace, 1, places=10)
                self.assertGreaterEqual(y.density_min_eig, -1e-12)
                for b, x in enumerate(z.detach().numpy()):

                    def arr(t):
                        return t.detach().numpy()

                    ref = cs.compositional_synergy_step_np(
                        x,
                        np.fft.fftfreq(len(x))[:, None] ** 2 * arr(u.k_scale),
                        arr(u.v_pot),
                        arr(u.q_real + 1j * u.q_imag),
                        arr(u.m_real + 1j * u.m_imag),
                        arr(mixer.b3_logits),
                        arr(mixer.butterfly_logits),
                        arr(channel.k_real + 1j * channel.k_imag),
                        cfg,
                    )
                    for key in ("mixed_state", "output", "density_matrix"):
                        np.testing.assert_allclose(
                            arr(getattr(y, key)[b]),
                            getattr(ref, key),
                            atol=1e-10,
                            rtol=0,
                        )
                y.output.abs().square().sum().backward()
                self.assertTrue(torch.isfinite(z.grad).all())

    def test_mcwf_sampling_and_zero_state(self):
        # K₀ = √(3/4) I、K₁ = X/2。用系综的实际频率和范数核对抽样。
        cfg = cs.CompositionalSynergyConfig(
            embed_dim=2, low_rank=1, kraus_rank=2, dissipation_mode="mcwf"
        )
        for device in self.devices:
            layer = cs.CompositionalSynergyBlock(cfg).double().to(device)
            with torch.no_grad():
                ops = layer.stage3_kraus
                ops.k_real[0].copy_(math.sqrt(0.75) * torch.eye(2, dtype=torch.float64))
                ops.k_real[1].copy_(0.5 * torch.eye(2).flip(0))
                ops.k_imag.zero_()
            psi = torch.zeros(1, 8193, 2, dtype=torch.complex128, device=device)
            psi[:, 1:, 0] = 2
            psi.requires_grad_()
            samples, rho = layer._open_channel(psi)
            self.assertIsNone(rho)
            torch.testing.assert_close(samples.norm(dim=-1), psi.norm(dim=-1))
            ensemble = samples[0].T @ samples[0].conj() / (8192 * 4)
            expected = torch.diag(
                torch.tensor([0.75, 0.25], dtype=psi.dtype, device=device)
            )
            torch.testing.assert_close(ensemble, expected, rtol=0, atol=0.025)
            samples.abs().square().sum().backward()
            self.assertTrue(torch.isfinite(psi.grad).all())
            self.assertTrue(torch.isfinite(ops.k_real.grad).all())

    def test_snn_silence_and_mixed_batch(self):
        cfg = sl.SNNLNNHybridConfig(embed_dim=2, hard_event_gate=True)
        cell = sl.EventTriggeredLiquidCell(cfg).double()
        sizes = []
        for proj in (cell.cond_proj, cell.pot_proj):
            hook = proj.register_forward_pre_hook(
                lambda _, inputs: sizes.append(len(inputs[0]))
            )
            self.addCleanup(hook.remove)
        h = torch.ones(3, 2, dtype=torch.float64)
        gates = torch.zeros_like(h)
        y, tau = cell(h, h, gates)
        self.assertFalse(sizes)
        torch.testing.assert_close(y, h * torch.exp(-cfg.dt / tau))
        gates[1, 0] = 1
        mixed, mixed_tau = cell(h, h, gates)
        self.assertEqual(sizes, [1, 1])
        torch.testing.assert_close(mixed[gates == 0], y[gates == 0])
        torch.testing.assert_close(mixed_tau[gates == 0], tau[gates == 0])

    def test_snn_energy_prefix_and_zero_gradients(self):
        cfg = sl.SNNLNNHybridConfig(embed_dim=3)
        model = sl.SNNLNNHybridStack(4, cfg).double()
        x = torch.zeros(3, 12, 3, dtype=torch.float64)
        x[0, 3, 0] = 0.02
        x[1, 6:] = 1
        x.requires_grad_()
        y = x
        for layer in model.layers:
            with torch.no_grad():
                layer.lnn_cell.pot_proj.bias.fill_(1)
            out = layer(y)
            actual = out.output.square().sum(-1).cumsum(-1)
            self.assertTrue((actual <= y.square().sum(-1).cumsum(-1) + 1e-14).all())
            self.assertAlmostEqual(
                out.energy_ratio,
                (out.output.norm() / y.norm()).square().item(),
                places=12,
            )
            y = out.output
        y[:, :6].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[:, 6:].abs().max().item(), 0)
        self.assertEqual(y[2].abs().max().item(), 0)

    def test_diagnostics_measure_actual_factors(self):
        layer = cs.CompositionalSynergyBlock(
            cs.CompositionalSynergyConfig(embed_dim=2, low_rank=1)
        ).double()
        x = torch.randn(1, 4, 2, dtype=torch.complex128)
        with torch.no_grad():
            layer.stage2_mixer.s3_basis.add_(0.1)
        self.assertAlmostEqual(layer(x).doubly_stochastic_error, 0.3, places=12)
        snn = sl.SNNLNNHybridBlock(sl.SNNLNNHybridConfig(embed_dim=2)).double()
        with torch.no_grad():
            snn.butterfly_logits.fill_(float("nan"))
        with self.assertRaises(ValueError):
            snn(x.real)

    def test_duality_zero_channels_and_scaling(self):
        for factor in (0, 1e-200, 1e-3, 1, 1e150):
            z = torch.tensor([[[1, 0], [1j, 0]]], dtype=torch.complex128) * factor
            z.requires_grad_()
            loss, m = wp.wave_particle_duality_loss(z)
            self.assertAlmostEqual(
                m["V2_plus_D2"].item(), float(factor != 0), places=12
            )
            loss.backward()
            self.assertTrue(torch.isfinite(z.grad).all())

    def test_gradients_through_output_mapping_and_input_validation(self):
        block = wp.SchrodingerWPDUBlock(wp.SchrodingerWPDUConfig(d_model=3))
        x = torch.randn(1, 4, 3, requires_grad=True)
        out = block(x)
        direct = block.schrodinger(out.psi, potential_ctx=x)
        self.assertIs(direct.to_dict()["psi"], direct.psi)
        self.assertIs(out.to_dict()["y"], out.y)
        (direct.to_dict()["psi"].abs().sum() + out.to_dict()["y"].sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        model = wp.WPDUOperator(wp.WPDUConfig(d_model=3))
        for bad, state in (
            (x[:, :0], None),
            (x, (torch.zeros(2, 3), torch.zeros(1, 3))),
        ):
            with self.assertRaises(ValueError):
                model(bad, state)
        image = wp.MultimodalSchrodingerWorldModel(
            wp.WorldModelConfig(d_model=4, n_layers=1, patch_size=2)
        )
        with self.assertRaises(ValueError):
            image(torch.zeros(1, 3, 5, 7), torch.ones(1, 2, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
