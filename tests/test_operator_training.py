"""OP-04 至 OP-06 的训练、推理与 CPU 低精度验收。"""
import copy
import unittest

import numpy as np

import hybrid_moa_vl_operator_suite as ops

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "需要 PyTorch")
class HaltingTests(unittest.TestCase):
    def make_model(self, steps=2):
        torch.manual_seed(0)
        x = torch.randn(1, 4, 8)
        cfg = ops.MoAOperatorConfig(d_model=8, n_heads=2, d_ffn=16, num_refinement_steps=steps)
        return x, ops.HeterogeneousProposerOp(cfg)

    def test_task_loss_updates_gate_weight_and_bias(self):
        x, m = self.make_model()
        before = [p.detach().clone() for p in m.halting_gate.parameters()]
        m(x).sum().backward()
        torch.optim.SGD(m.parameters(), lr=0.1).step()
        for p, old in zip(m.halting_gate.parameters(), before):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertFalse(torch.equal(p, old))

    def test_auxiliary_loss_uses_linear_score(self):
        x, m = self.make_model()
        with torch.no_grad():
            m.halting_gate.weight.zero_()
            m.halting_gate.bias.fill_(2.)
        out, loss = m(x, halting_target=torch.full((1, 4, 1), -1.))
        self.assertEqual(tuple(out.shape), (1, 4, 4, 8))
        self.assertEqual(loss.item(), 9.)
        loss.backward()
        self.assertEqual(m.halting_gate.bias.grad.item(), 6.)

    def test_auxiliary_target_requires_training_shape_and_active_refinement(self):
        x, m = self.make_model()
        target = x.new_zeros(1, 4, 1)
        with self.assertRaises(ValueError):
            m(x, halting_target=target.squeeze(-1))
        with self.assertRaises(ValueError):
            m.eval()(x, halting_target=target)
        _, single = self.make_model(steps=1)
        with self.assertRaises(ValueError):
            single(x, halting_target=target)
        m.train()
        m.config.enable_adaptive_halting = False
        with self.assertRaises(ValueError):
            m(x, halting_target=target)
        m(x).sum().backward()
        self.assertIsNone(m.halting_gate.weight.grad)
        self.assertIsNotNone(m.refinement_projs[0].weight.grad)

    def test_all_halted_skips_refinement(self):
        x, m = self.make_model(steps=4)
        m.eval()
        with torch.no_grad():
            m.halting_gate.weight.zero_()
            m.halting_gate.bias.fill_(100)
            expected = m._single_pass(x)
            calls = []
            m.fused_in_proj.register_forward_hook(lambda *_: calls.append(1))
            torch.testing.assert_close(m(x), expected, rtol=0, atol=0)
            self.assertEqual(len(calls), 1)

    def test_stopped_position_is_frozen_while_others_refine(self):
        x, m = self.make_model(steps=3)
        m.eval()
        with torch.no_grad():
            first = m._single_pass(x)
            # 首轮只让第一个位置停下，第二轮门控即使改变也应保留它。
            masks = iter(([100., -100., -100., -100.], [-100.] * 4))
            m.halting_gate.register_forward_hook(
                lambda _m, _args, _out: x.new_tensor(next(masks)).view(1, 4, 1)
            )
            actual = m(x)
            torch.testing.assert_close(actual[:, :, 0], first[:, :, 0], rtol=0, atol=0)
            self.assertFalse(torch.equal(actual[:, :, 1:], first[:, :, 1:]))


@unittest.skipIf(torch is None, "需要 PyTorch")
class CompartmentTests(unittest.TestCase):
    def test_invalid_compartment_and_head_counts_fail(self):
        for d, h, c in ((8, 2, 0), (8, 2, 4), (8, 4, 3), (8, 3, 1), (0, 2, 1), (8, 0, 2)):
            with self.subTest(shape=(d, h, c)), self.assertRaises(ValueError):
                ops.DissociativeTraumaNeuroOp(ops.DissociativeTraumaConfig(d, h, c))

    def test_count_affects_barrier_and_forward(self):
        outputs = []
        for parts in (1, 2):
            torch.manual_seed(0)
            m = ops.DissociativeTraumaNeuroOp(ops.DissociativeTraumaConfig(8, 2, parts)).double()
            y, diag = m(torch.arange(24, dtype=torch.float64).reshape(1, 3, 8) / 24)
            outputs.append(y)
            self.assertEqual(m.amnestic_barrier_logits.shape, (parts, parts))
            if parts == 1:
                self.assertEqual(diag["mean_offdiag_amnestic_permeability"], 0.)
            else:
                weights = m.amnestic_barrier_logits.detach().sigmoid()
                perm = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
                offdiag = perm[~torch.eye(parts, dtype=torch.bool)]
                self.assertAlmostEqual(diag["mean_offdiag_amnestic_permeability"],
                                       offdiag.mean().item(), places=10)
            y.sum().backward()
            self.assertTrue((m.amnestic_barrier_logits.grad.abs() > 0).all())
        self.assertFalse(torch.equal(*outputs))

    def test_multi_head_groups_match_numpy_forward(self):
        torch.manual_seed(10)
        x = torch.randn(2, 3, 8, dtype=torch.float64)
        for parts in (1, 2, 4):
            with self.subTest(parts=parts), torch.no_grad():
                cfg = ops.DissociativeTraumaConfig(8, 4, parts)
                m = ops.DissociativeTraumaNeuroOp(cfg).double()
                m.amnestic_barrier_logits.normal_()
                captured = {}
                m.qkv_comp.register_forward_hook(
                    lambda _m, _args, out: captured.update(qkv=out))
                m.reintegration_proj.register_forward_pre_hook(
                    lambda _m, args: captured.update(mixed=args[0][..., 8:]))
                _, diag = m(x)
                qkv = captured["qkv"].reshape(2, 3, 3, 4, 2)
                q, k, v = (t.transpose(1, 2).numpy() for t in qkv.unbind(2))
                amyg = m.fused_circuit_proj(x).chunk(3, -1)[1]
                heads = amyg.reshape(2, 3, 4, 2).square().mean(-1).transpose(1, 2)
                kernel = ops.DissociativeTraumaAnalyticalKernels
                expected, info = kernel.structural_dissociation_amnestic_flashbulb_forward(
                    q, k, v, heads.numpy(), m.amnestic_barrier_logits.numpy(),
                    cfg.flashbulb_salience_scale)
                np.testing.assert_allclose(captured["mixed"].numpy(), expected,
                                           rtol=1e-10, atol=1e-10, equal_nan=False)
                self.assertAlmostEqual(diag["mean_offdiag_amnestic_permeability"],
                                       info["mean_cross_compartment_permeability"], places=12)

    def test_numpy_mixes_corresponding_heads_of_contiguous_groups(self):
        v = np.arange(4, dtype=np.float64).reshape(1, 4, 1, 1)
        out, _ = ops.DissociativeTraumaAnalyticalKernels.structural_dissociation_amnestic_flashbulb_forward(
            v, v, v, np.zeros((1, 4, 1)), np.zeros((2, 2))
        )
        np.testing.assert_allclose(out.ravel(), [1, 2, 1, 2], atol=3e-6)


@unittest.skipIf(torch is None, "需要 PyTorch")
class FallbackTests(unittest.TestCase):
    def test_bfloat16_output_and_gradients_match_float32(self):
        for cls in (ops.DistributedSequenceParallelModule, ops.CheckpointedAdaptiveStormerVerletModule,
                    ops.AdaptiveCrankNicolsonIMEX2DModule, ops.AdaptiveEmbeddedRK21ZPEWaveModule,
                    ops.AdaptiveDBIGaugeMembraneModule):
            with self.subTest(module=cls.__name__):
                torch.manual_seed(0)
                m = cls(8).bfloat16()
                ref = copy.deepcopy(m).float()
                x = torch.linspace(-1, 1, 32).view(1, 4, 8).bfloat16().requires_grad_()
                x32 = x.detach().float().requires_grad_()
                y = m(x)
                y32 = ref(x32)
                y.sum().backward()
                y32.sum().backward()
                grads = [x.grad, *(p.grad for p in m.parameters())]
                refs = [x32.grad, *(p.grad for p in ref.parameters())]
                for a, b in zip([y, *grads], [y32, *refs]):
                    self.assertIsNotNone(a)
                    self.assertEqual(a.dtype, torch.bfloat16)
                    self.assertTrue(torch.isfinite(a).all())
                    torch.testing.assert_close(a.float(), b, rtol=0.01, atol=0.002)


if __name__ == "__main__":
    unittest.main()
