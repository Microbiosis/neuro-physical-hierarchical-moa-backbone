"""WPDU 实际前反向检查。和符号公式、NumPy 参考测试分开运行。"""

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


@unittest.skipIf(torch is None, "需要 PyTorch")
class WPDURuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hybrid_moa_vl_operator_suite import schrodinger_wpdu_operators as wp

        cls.wp = wp
        cls.devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def setUp(self):
        scope = torch.random.fork_rng()
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)
        torch.manual_seed(20261219)

    def finite(self, *tensors):
        for t in tensors:
            self.assertIsNotNone(t)
            self.assertTrue(torch.isfinite(t).all().item())

    def test_split_step_layouts_and_gradients(self):
        """同一组参数、非零 Kerr 系数和外势，两种表示的输出及反传应一致。"""
        for device in self.devices:
            for shape in ((2, 5, 3), (2, 3, 4, 3)):
                with self.subTest(device=device, shape=shape):
                    z = torch.randn(*shape, dtype=torch.complex128, device=device)
                    ctx = torch.randn_like(z.real)
                    weight = torch.randn_like(z)
                    runs = []
                    for fmt in ("complex", "real_imag"):
                        cfg = self.wp.UnitarySchrodingerConfig(
                            d_model=3, complex_format=fmt
                        )
                        layer = (
                            self.wp.UnitarySchrodingerOperator(cfg).double().to(device)
                        )
                        if not runs:
                            with torch.no_grad():
                                layer.raw_kerr.fill_(0.25)
                            state = layer.state_dict()
                        else:
                            layer.load_state_dict(state)
                        x = (
                            (z if fmt == "complex" else torch.view_as_real(z))
                            .detach()
                            .requires_grad_()
                        )
                        c = ctx.detach().requires_grad_()
                        result = layer(x, c)
                        y = (
                            result.psi
                            if fmt == "complex"
                            else torch.view_as_complex(result.psi)
                        )
                        (y.conj() * weight).real.sum().backward()
                        dx = (
                            x.grad
                            if fmt == "complex"
                            else torch.view_as_complex(x.grad.contiguous())
                        )
                        self.assertLess(result.norm_drift.item(), 1e-10)
                        torch.testing.assert_close(result.born_prob, y.abs().square())
                        grads = {k: p.grad for k, p in layer.named_parameters()}
                        if len(shape) == 3:
                            self.assertIsNone(grads.pop("raw_mass_y"))
                        self.finite(dx, c.grad, *grads.values())
                        runs.append((y, dx, c.grad, grads))
                    torch.testing.assert_close(*runs, atol=1e-9, rtol=1e-9)

    def test_split_step_finite_difference(self):
        """独立中心差分覆盖复输入、势场和 Cayley 参数，不对硬脉冲求差分。"""
        layer = self.wp.UnitarySchrodingerOperator(
            self.wp.UnitarySchrodingerConfig(d_model=2, n_steps=1)
        ).double()
        z = torch.randn(1, 4, 2, dtype=torch.complex128, requires_grad=True)
        c = torch.randn_like(z.real, requires_grad=True)
        weight = torch.randn_like(z)

        def loss():
            return (layer(z, c).psi.conj() * weight).real.sum()

        loss().backward()
        with torch.no_grad():
            for t in (z, c, layer.channel_mix.w_im, layer.raw_dt):
                v = torch.randn_like(t)
                original = t.clone()
                h = 1e-6
                t.copy_(original + h * v)
                plus = loss()
                t.copy_(original - h * v)
                minus = loss()
                t.copy_(original)
                slope = (v.conj() * t.grad).real.sum()
                torch.testing.assert_close(
                    slope, (plus - minus) / (2 * h), atol=2e-7, rtol=2e-6
                )

    def test_born_surrogate_and_threshold_broadcast(self):
        z = torch.tensor([[[0.25, 0.5], [0.75, 0.25]]], requires_grad=True)
        threshold = torch.full((1, 1, 2), 0.5, requires_grad=True)
        y = self.wp.BornSpikeCollapseFn.apply(z, threshold, 4.0)
        dy = torch.tensor([[[1.0, 2.0], [-3.0, 0.5]]])
        y.backward(dy)
        ref = dy / (1 + 4 * (z - threshold).abs()).square()
        torch.testing.assert_close(y, (z >= threshold).float())
        torch.testing.assert_close(z.grad, ref)
        torch.testing.assert_close(threshold.grad, -ref.sum(dim=1, keepdim=True))

    def test_wpdu_split_sequence_state_and_backprop(self):
        for device in self.devices:
            with self.subTest(device=device):
                cfg = self.wp.WPDUConfig(d_model=4, codebook_size=8, d_codebook=3)
                layer = self.wp.WPDUOperator(cfg).to(device)
                x = torch.randn(2, 7, 4, device=device, requires_grad=True)
                all_steps = layer(x)
                left = layer(x[:, :3])
                right = layer(x[:, 3:], left.state)
                torch.testing.assert_close(torch.cat((left.y, right.y), 1), all_steps.y)
                torch.testing.assert_close(right.state, all_steps.state)
                (right.y.square().mean() + right.vq_loss).backward()
                self.finite(
                    x.grad,
                    layer.raw_dt.grad,
                    layer.to_code.weight.grad,
                    layer.codebook.grad,
                )
                self.assertGreater(x.grad[:, :3].norm().item(), 0)

    def test_two_layer_world_model(self):
        for device in self.devices:
            for fmt in ("complex", "real_imag"):
                with self.subTest(device=device, fmt=fmt):
                    cfg = self.wp.WorldModelConfig(
                        img_size=6,
                        patch_size=2,
                        d_model=4,
                        n_layers=2,
                        vocab_size=7,
                        codebook_size=8,
                        d_codebook=3,
                        complex_format=fmt,
                    )
                    layer = self.wp.MultimodalSchrodingerWorldModel(cfg).to(device)
                    x = torch.randn(2, 3, 6, 6, device=device, requires_grad=True)
                    ids = torch.tensor([[1, 2, 3], [4, 5, 6]], device=device)
                    out = layer(x, ids)
                    self.assertEqual(out.next_img.shape, x.shape)
                    self.assertEqual(out.logits.shape, (2, 3, 7))
                    self.assertLess(max(out.drift_1d.item(), out.drift_2d.item()), 1e-4)
                    loss = (
                        out.next_img.square().mean()
                        + out.logits.square().mean()
                        + cfg.lambda_vq * out.vq_loss
                        + cfg.lambda_duality * out.duality_loss
                    )
                    loss.backward()
                    self.finite(
                        loss,
                        x.grad,
                        layer.tok_embed.weight.grad,
                        layer.layers[1].vis_block.state_carry_gate.grad,
                        layer.layers[1].txt_block.state_carry_gate.grad,
                    )
                    self.assertGreater(x.grad.norm().item(), 0)

    def test_interleaving_block_causality_and_padded_tail(self):
        """只在整块边界截断未来。块内允许双向作用。"""
        from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
            hybrid_interleaved_operator as hi,
        )

        for device in self.devices:
            with self.subTest(device=device):
                cfg = hi.HybridInterleavedConfig(
                    embed_dim=3, block_size=4, woodbury_rank=2
                )
                model = hi.HybridInterleavedStack(2, cfg).double().to(device)
                x = torch.randn(
                    2, 7, 3, dtype=torch.complex128, device=device, requires_grad=True
                )
                perturbed = x.detach().clone()
                perturbed[:, 4:] *= 30
                y = model(x)
                torch.testing.assert_close(
                    y[:, :4], model(perturbed)[:, :4], atol=1e-12, rtol=0
                )
                torch.testing.assert_close(model.layers[0].path_b(x).norm(), x.norm())
                y[:, :4].abs().square().sum().backward()
                self.finite(x.grad, model.layers[0].gate_proj.weight.grad)
                self.assertEqual(x.grad[:, 4:].abs().max().item(), 0)

    def test_synergy_unitary_and_kraus_completeness(self):
        from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
            compositional_synergy_operator as cs,
        )

        for device in self.devices:
            with self.subTest(device=device):
                cfg = cs.CompositionalSynergyConfig(
                    embed_dim=5, low_rank=2, kraus_rank=3
                )
                layer = cs.CompositionalSynergyBlock(cfg).double().to(device)
                x = torch.randn(
                    2, 3, 5, dtype=torch.complex128, device=device, requires_grad=True
                )
                out = layer(x)
                torch.testing.assert_close(out.unitary_state.norm(), x.norm())
                ops = layer.stage3_kraus.kraus_operators()
                eye = torch.eye(5, device=device, dtype=ops.dtype)
                torch.testing.assert_close((ops.mH @ ops).sum(0), eye)
                out.output.abs().square().sum().backward()
                self.finite(x.grad, *(p.grad for p in layer.parameters()))

    def test_snn_lnn_reference_with_matched_parameters(self):
        from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
            snn_lnn_hybrid_operator as sl,
        )

        for hard in (False, True):
            with self.subTest(hard=hard):
                cfg = sl.SNNLNNHybridConfig(
                    embed_dim=5, hard_event_gate=hard, snn_threshold=0.1
                )
                layer = sl.SNNLNNHybridBlock(cfg).double()
                cell = layer.lnn_cell
                # NumPy 参考路径没有偏置，显式消除两边参数化的差异。
                with torch.no_grad():
                    cell.cond_proj.bias.zero_()
                    cell.pot_proj.bias.zero_()
                    layer.butterfly_logits.normal_()
                x = torch.randn(1, 16, 5, dtype=torch.float64, requires_grad=True)
                y = layer(x)
                ref = sl.snn_lnn_hybrid_rollout_np(
                    x[0].detach().numpy(),
                    np.full(5, cfg.tau_min + math.log(2)),
                    cell.cond_proj.weight.detach().numpy().T,
                    cell.pot_proj.weight.detach().numpy().T,
                    layer.butterfly_logits.detach().numpy(),
                    layer.fusion_logit.sigmoid().item(),
                    cfg,
                )
                for name in ("output", "event_gates", "snn_membranes", "lnn_states"):
                    actual = getattr(y, name)[0].detach().numpy()
                    np.testing.assert_allclose(
                        actual, getattr(ref, name), atol=1e-12, rtol=1e-12
                    )
                y.output.sum().backward()
                self.finite(x.grad, cell.raw_tau.grad)

    def test_msa_autograd_and_reference(self):
        from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
            riemannian_msa_diagnostics as msa,
        )

        p = torch.tensor([0.2, -0.4], dtype=torch.float64)
        diag = msa.PullbackMSADiagnostic()
        actual = diag.pullback_metric(lambda t: t.sin() + t, p)
        ref = msa.pullback_metric_np(lambda t: np.sin(t) + t, p.numpy())
        np.testing.assert_allclose(actual.detach().numpy(), ref, atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
