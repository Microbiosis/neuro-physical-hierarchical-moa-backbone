"""独立差分检查输入与参数梯度，覆盖审计的 14 路算子、停止门和分区屏障。"""
import unittest

import numpy as np

import hybrid_moa_vl_operator_suite as ops
from hybrid_moa_vl_operator_suite.audit import operator_independence_verification as audit

try:
    import torch
except ModuleNotFoundError:
    torch = None


class DirectionalGradientTests(unittest.TestCase):
    def test_analytical_input_gradients_match_centered_differences(self):
        evaluate = audit.evaluate_all_14_domain_operators_independently
        for seed, shape in [(2026, (8, 24, 32)), (99, (1, 5, 8)),
                            (123, (2, 7, 12)), (42, (1, 1, 4))]:
            rng = np.random.default_rng(seed)
            x = rng.standard_normal(shape) * 0.7
            dy = rng.standard_normal(shape)
            _, gradients = evaluate(x, dy, seed=seed)
            self.assertEqual(len(gradients), 14)
            for direction in range(4):
                d = rng.standard_normal(shape)
                d /= np.linalg.norm(d)
                analytical = np.array([np.vdot(g, d) for g in gradients])
                for h in (1e-4, 1e-5, 1e-6):
                    with self.subTest(shape=shape, direction=direction, step=h):
                        plus, _ = evaluate(x + h * d, dy, seed=seed)
                        minus, _ = evaluate(x - h * d, dy, seed=seed)
                        numerical = np.array([np.vdot(p - m, dy) / (2 * h)
                                              for p, m in zip(plus, minus, strict=True)])
                        self.assertEqual(numerical.shape, analytical.shape)
                        scale = np.maximum(1, np.maximum(abs(analytical), abs(numerical)))
                        errors = abs(analytical - numerical) / scale
                        self.assertTrue(np.isfinite(errors).all())
                        self.assertLess(float(errors.max()), 1e-6,
                                        audit.DOMAIN_OPERATOR_NAMES[errors.argmax()])


@unittest.skipIf(torch is None, "需要 PyTorch")
class ParameterGradientTests(unittest.TestCase):
    def check_parameter(self, objective, parameter):
        gradient, = torch.autograd.grad(objective(), (parameter,))
        h = 1e-5
        numerical = torch.empty_like(gradient)
        with torch.no_grad():
            for i, entry in enumerate(parameter.view(-1)):
                before = entry.item()
                try:
                    entry.fill_(before + h)
                    plus = objective().item()
                    entry.fill_(before - h)
                    minus = objective().item()
                finally:
                    entry.fill_(before)
                numerical.view(-1)[i] = (plus - minus) / (2 * h)
        self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(gradient, numerical, rtol=1e-5, atol=1e-7)

    def test_halting_task_and_auxiliary_gradients(self):
        for steps in (2, 4):
            torch.manual_seed(31)
            x = torch.randn(2, 5, 12, dtype=torch.float64)
            config = ops.MoAOperatorConfig(d_model=12, n_heads=3, d_ffn=24,
                                           num_refinement_steps=steps)
            model = ops.HeterogeneousProposerOp(config).double()
            dy = torch.randn_like(model(x))
            target = torch.randn(2, 5, 1, dtype=x.dtype)
            for name, p in model.halting_gate.named_parameters():
                with self.subTest(steps=steps, parameter=name):
                    self.check_parameter(lambda: (model(x) * dy).sum(), p)
                    self.check_parameter(lambda: model(x, halting_target=target)[1], p)

    def test_barrier_gradients_including_multi_head_groups(self):
        for heads, parts in [(4, 1), (6, 2), (6, 3), (4, 4)]:
            with self.subTest(heads=heads, parts=parts):
                torch.manual_seed(31)
                x = torch.randn(2, 5, 12, dtype=torch.float64)
                model = ops.DissociativeTraumaNeuroOp(
                    ops.DissociativeTraumaConfig(12, heads, parts)
                ).double()
                dy = torch.randn_like(model(x)[0])
                self.check_parameter(lambda: (model(x)[0] * dy).sum(),
                                     model.amnestic_barrier_logits)


if __name__ == "__main__":
    unittest.main()
