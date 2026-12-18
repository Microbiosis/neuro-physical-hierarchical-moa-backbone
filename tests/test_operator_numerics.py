"""OP-01 至 OP-03、OP-07 与 OP-08 的算子级复验。"""
import unittest

import numpy as np

import hybrid_moa_vl_operator_suite as ops
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import (
    quantum_resource_phasing_operators as bloch,
)
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import (
    vacuum_zpe_fluctuation_operators as optics,
)

torch = getattr(bloch, "torch", None)


@unittest.skipUnless(bloch.HAS_TORCH, "需要 PyTorch")
class PluginConsistencyTests(unittest.TestCase):
    def check_paths(self, block):
        x = torch.ones(1, 4, 8, dtype=torch.float64, requires_grad=True)
        dy = torch.linspace(-1.0, 1.0, x.numel(), dtype=x.dtype).view_as(x)
        block.zero_grad(set_to_none=True)
        y = block(x)
        y.backward(dy)
        a = x.detach().numpy()
        dx, dp = block.backward_analytical(a, dy.numpy())
        self.assertEqual(set(dp), set(dict(block.named_parameters())))
        for t in (y, x.grad, *(p.grad for p in block.parameters())):
            self.assertTrue(torch.isfinite(t).all())
        np.testing.assert_allclose(block(a), y.detach().numpy(), rtol=0, atol=1e-10)
        np.testing.assert_allclose(dx, x.grad.numpy(), rtol=0, atol=1e-10)
        for name, p in block.named_parameters():
            np.testing.assert_allclose(dp[name], p.grad.numpy(), rtol=0, atol=1e-10,
                                       err_msg=name)

    def test_numpy_follows_individual_gate_edits(self):
        for stage in (0, 1, 3, 6):
            with self.subTest(stage=stage):
                block = ops.HybridPhysicalMoABlock(8)
                with torch.no_grad():
                    getattr(block, f"gate_stage{stage}").add_(1)
                self.check_paths(block)

    def test_numpy_follows_update_and_parameter_replacement(self):
        block = ops.HybridPhysicalMoABlock(8)
        self.check_paths(block)
        torch.optim.SGD(block.parameters(), lr=0.01).step()
        self.check_paths(block)
        restored = ops.HybridPhysicalMoABlock(8, seed=101).float().double()
        restored.load_state_dict(block.state_dict())
        self.check_paths(restored)

    def test_non_releasing_reduction_preserves_full_gradients(self):
        model = ops.HybridPhysicalMoABlock(8)
        wrapper = ops.DeepSpeedZeROCompatibleWrapper(model, num_ranks=2, rank=0)
        wrapper.partition_parameters_across_ranks()
        wrapper(torch.ones(1, 4, 8, dtype=torch.float64)).sum().backward()
        before = {name: p.grad.clone() for name, p in model.named_parameters()}
        shards = wrapper.reduce_scatter_gradients(release_params=False)
        for name, p in model.named_parameters():
            self.assertEqual(p.ds_status, "AVAILABLE")
            self.assertEqual(p.shape, p.ds_shape)
            torch.testing.assert_close(p.grad, before[name], atol=0, rtol=0)
            expected = before[name].flatten()[:shards[name].numel()]
            torch.testing.assert_close(shards[name], expected, atol=0, rtol=0)

    def test_sharded_sgd_uses_reduced_gradient(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                model = ops.HybridPhysicalMoABlock(8)
                wrapper = ops.DeepSpeedZeROCompatibleWrapper(model, num_ranks=2, rank=rank)
                wrapper.partition_parameters_across_ranks()
                opt = torch.optim.SGD(model.parameters(), lr=0.1)
                x = torch.ones(1, 4, 8, dtype=torch.float64)
                for _ in range(2):
                    opt.zero_grad(set_to_none=False)
                    wrapper(x).sum().backward()
                    grads = wrapper.reduce_scatter_gradients()
                    before = {k: p.detach().clone() for k, p in model.named_parameters()}
                    # 在更新前读两次当前权重，数值复核不能清空或替换待更新的分片。
                    array = x.numpy()
                    y = wrapper(array)
                    dx, _ = model.backward_analytical(array, np.ones_like(y))
                    self.assertTrue(np.isfinite(dx).all())
                    for k, p in model.named_parameters():
                        self.assertEqual(p.ds_status, "PARTITIONED", k)
                        self.assertIs(p.grad, grads[k], k)
                        self.assertEqual(p.grad.shape, p.shape, k)
                        torch.testing.assert_close(p.grad, grads[k])
                    opt.step()
                    for k, p in model.named_parameters():
                        torch.testing.assert_close(p, before[k] - 0.1 * grads[k])
                    if rank == 1:
                        self.assertEqual(model.gate_stage0.item(), 0.0)


@unittest.skipUnless(bloch.HAS_TORCH, "需要 PyTorch")
class ZeroGradientTests(unittest.TestCase):
    def test_half_and_autocast_stokes_cancellation_both_drives(self):
        routes = [("cpu", False)]
        if torch.cuda.is_available():
            routes.append(("cuda", False))
            if optics.HAS_TRITON:
                routes.append(("cuda", True))
        for device, triton in routes:
            for mixed in (False, True):
                for index in (5, 8):
                    for offset in (0., -1e-6, 1e-6):
                        with self.subTest(device=device, triton=triton, mixed=mixed,
                                          index=index, offset=offset):
                            torch.manual_seed(0)
                            dtype = torch.float32 if mixed else torch.float16
                            model = ops.GaussianQuantumOpticsZPEBlock(
                                ops.GaussianQuantumOpticsConfig(d_model=2)
                            ).to(device=device, dtype=dtype)
                            with torch.no_grad():
                                b = model.drive_proj.bias.fill_(.5)
                                b[index], b[index+1] = -1e-4 + offset, 0.
                            x = torch.zeros(1, 1, 2, device=device, dtype=dtype, requires_grad=True)
                            with torch.autocast(device, dtype=torch.float16, enabled=mixed):
                                y, _ = model(x, use_triton=triton)
                            y.sum().backward()
                            for t in (y, x.grad, *(p.grad for p in model.parameters())):
                                self.assertIsNotNone(t)
                                self.assertTrue(torch.isfinite(t).all())
                            self.assertGreater(x.grad.abs().max().item(), 0)
                            transverse = model.drive_proj.bias.grad[index + 1].item()
                            if mixed and offset != 0:
                                self.assertNotEqual(transverse, 0)
                            else:
                                self.assertEqual(transverse, 0)

    def test_mixed_stokes_keeps_large_finite_projection_gradient(self):
        # 半径 2⁻¹⁶ 对应的真实斜率超过 FP16 上限，不能将非零单精度梯度也清零。
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                torch.manual_seed(0)
                model = ops.GaussianQuantumOpticsZPEBlock(
                    ops.GaussianQuantumOpticsConfig(d_model=2)
                ).to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    bias = model.drive_proj.bias.fill_(.5)
                    bias[8], bias[9] = 2. ** -16 - 1e-4, 0.
                captured = []
                hook = model.drive_proj.register_forward_hook(lambda _, args, out: captured.append(out))
                try:
                    with torch.autocast(device, dtype=torch.float16):
                        model(torch.zeros(1, 1, 2, device=device), use_triton=False)
                finally:
                    hook.remove()
                drives, = captured
                self.assertEqual(drives.dtype, torch.float32)
                x, y = drives[..., 8], drives[..., 9]
                self.assertEqual((x + 1e-4).item(), 2. ** -16)
                _, s = optics._stokes_unit_coeffs(x, y, offset=1e-4)
                ds = torch.autograd.grad(s.sum(), y)[0].item()
                self.assertGreater(ds, torch.finfo(torch.float16).max)
                self.assertAlmostEqual(ds, 65536., delta=1 / 128)

    def test_half_stokes_cutoff_and_phase(self):
        # 阈值两侧取相邻的半精度数，垂直方向能区分回退和常规分支。
        tiny, step = 2. ** -14, 2. ** -24
        y = torch.tensor([tiny - step, tiny, tiny + step, 2*tiny], dtype=torch.float16)
        x = torch.zeros_like(y, requires_grad=True)
        c, s = optics._stokes_unit_coeffs(x, y)
        theta = optics._stokes_half_phase(x, y)
        dc = torch.autograd.grad(c.sum(), x)[0]
        dtheta = torch.autograd.grad(theta.sum(), x)[0]
        expected = (1 / y.float()).half()
        expected[0] = 0.
        torch.testing.assert_close(c, c.new_tensor([1., 0., 0., 0.]), atol=0, rtol=0)
        torch.testing.assert_close(s, s.new_tensor([0., 1., 1., 1.]), atol=0, rtol=0)
        torch.testing.assert_close(theta, theta.new_tensor([0.] + [torch.pi/4]*3))
        torch.testing.assert_close(dc, expected, atol=0, rtol=0)
        torch.testing.assert_close(dtheta, -expected / 2, atol=0, rtol=0)

    def test_half_stokes_origin_and_regular_direction(self):
        s = torch.tensor([[0., 0.], [1e-6, -1e-6], [0.003, 0.004]],
                         dtype=torch.float16, requires_grad=True)
        c, t = optics._stokes_unit_coeffs(*s.unbind(-1))
        (c + t).sum().backward()
        torch.testing.assert_close(c.float(), torch.tensor([1., 1., .6]), atol=1e-3, rtol=0.)
        torch.testing.assert_close(t.float(), torch.tensor([0., 0., .8]), atol=1e-3, rtol=0.)
        torch.testing.assert_close(s.grad[:2], torch.zeros_like(s.grad[:2]))
        torch.testing.assert_close(s.grad[2].float(), torch.tensor([32., -24.]), atol=.2, rtol=0.)

    def test_stokes_fallback_uses_radius_and_projection_dtype(self):
        # 两坐标都小于阈值，但第二点的半径超过阈值。
        tiny = 2. ** -14
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.tensor([tiny / 2, 3 * tiny / 4], dtype=dtype)
                y = x.clone().requires_grad_()
                c, s = optics._stokes_unit_coeffs(x, y)
                theta = optics._stokes_half_phase(x, y)
                slope = torch.autograd.grad(theta.sum(), y)[0]
                regular = 2. ** -0.5
                c0, s0, d0 = (1., 0., 0.) if dtype == torch.float16 else (regular, regular, 8192.)
                torch.testing.assert_close(c, c.new_tensor([c0, regular]))
                torch.testing.assert_close(s, s.new_tensor([s0, regular]))
                torch.testing.assert_close(slope, slope.new_tensor([d0, 16384. / 3]))

    def test_half_stokes_all_finite_axis_encodings(self):
        # 含正负零和次正规数。只穷举两条坐标轴，不推断任意二维输入。
        encodings = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
        values = torch.from_numpy(encodings[np.isfinite(encodings)])
        self.assertEqual(values.numel(), 63488)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            axis = values.to(device)
            for vertical, offset in ((True, 0.), (False, 0.), (False, 1e-4)):
                with self.subTest(device=device, vertical=vertical, offset=offset):
                    t = torch.zeros_like(axis, requires_grad=True)
                    x, y = (t, axis) if vertical else (axis, t)
                    c, s = optics._stokes_unit_coeffs(x, y, offset=offset)
                    theta = optics._stokes_half_phase(x, y, offset=offset)
                    dc = torch.autograd.grad(c.sum(), t, retain_graph=True)[0]
                    ds = torch.autograd.grad(s.sum(), t)[0]
                    dt = torch.autograd.grad(theta.sum(), t)[0]
                    a = axis.float() + offset
                    small = a.abs() < 2. ** -14
                    zero = torch.zeros_like(a)
                    u, v = (zero, a.sign()) if vertical else (a.sign(), zero)
                    self.assertTrue(torch.equal(c, u.masked_fill(small, 1)))
                    self.assertTrue(torch.equal(s, v.masked_fill(small, 0)))
                    self.assertTrue(torch.isfinite(theta).all())
                    slope, radial = (dc, ds) if vertical else (ds, dc)
                    self.assertTrue(radial.eq(0).all())
                    self.assertTrue(slope[small].eq(0).all() and dt[small].eq(0).all())
                    self.assertLessEqual(slope.abs().max().item(), 16384.)
                    self.assertLessEqual(dt.abs().max().item(), 8192.)
                    # 用偏移后的坐标在双精度下计算参照，再舍入一次到半精度。
                    safe = a.double().masked_fill(small, 1.)
                    for actual, ref in ((slope, 1 / safe.abs()), (dt, (-.5 if vertical else .5) / safe)):
                        expected = ref.masked_fill(small, 0.).half()
                        self.assertTrue(torch.equal(actual.sign(), expected.sign()))
                        # 同号时，绝对值的编码距离等于隔开的可表示数步数。
                        distance = actual.abs().view(torch.int16).int() - expected.abs().view(torch.int16).int()
                        self.assertLessEqual(distance.abs().max().item(), 1)

    def test_half_stokes_cutoff_grid_with_and_without_offset(self):
        # 只枚举两个坐标绝对值都不超过阈值的区域。其外至少有一个平方已超过阈值平方。
        tiny = 2. ** -14
        bits = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
        values = np.unique(bits[np.isfinite(bits)].astype(np.float32))
        ys = values[np.abs(values) <= tiny]
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            y = torch.tensor(ys, dtype=torch.float16, device=device)
            for offset, count in ((0., 4198401), (1e-4, 3526329)):
                with self.subTest(device=device, offset=offset):
                    xs = values[np.abs(values + np.float32(offset)) <= tiny]
                    self.assertEqual(xs.size * ys.size, count)
                    for start in range(0, len(xs), 128):
                        row = xs[start:start + 128, None]
                        # 横向偏移与实现同样按单精度计算，平方和用双精度独立核对。
                        shifted = (row + np.float32(offset)).astype(np.float64)
                        vertical = ys.astype(np.float64)
                        q = shifted**2 + vertical**2
                        fallback = q < tiny**2
                        mask = torch.from_numpy(fallback).to(device)
                        x = torch.tensor(row, dtype=torch.float16, device=device)
                        a, b = optics._stokes_pair(x.expand_as(mask), y.expand_as(mask), offset)
                        self.assertTrue(torch.equal(a, torch.where(mask, 1., x.float() + offset)))
                        self.assertTrue(torch.equal(b, torch.where(mask, 0., y.float())))
                        self._check_grid_gradients(x.expand_as(mask), y.expand_as(mask), offset,
                                                   shifted, vertical, np.where(fallback, np.inf, q))

    def _check_grid_gradients(self, x, y, offset, sx, sy, q):
        # 展开后再启用梯度，避免共享的行列把各个点的结果相加。
        x, y = x.detach().requires_grad_(), y.detach().requires_grad_()
        c, s = optics._stokes_unit_coeffs(x, y, offset=offset)
        theta = optics._stokes_half_phase(x, y, offset=offset)
        dc = torch.autograd.grad(c.sum(), (x, y), retain_graph=True)
        ds = torch.autograd.grad(s.sum(), (x, y))
        dt = torch.autograd.grad(theta.sum(), (x, y))
        actual = torch.stack([*dc, *ds, *dt]).cpu().numpy().astype(np.float64)
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue((actual[:, np.isinf(q)] == 0).all())

        # 回退点以无穷大作分母，参照导数恰为零。常规点直接用解析式。
        denominator = q * np.sqrt(q)
        cross = -sx * sy / denominator
        expected = np.stack([sy**2 / denominator, cross, cross, sx**2 / denominator,
                             -sy / (2*q), sx / (2*q)])
        error = np.abs(actual - expected)
        # 与 written_probe_bounds 的总误差预算一致，包含升精度计算和最终舍入。
        self.assertLessEqual(float(error[:4].max()), 5.)
        self.assertLessEqual(float(error[4:].max()), 3.)
        for i, j, upper in ((0, 2, 16394.), (1, 3, 16394.), (4, 5, 8198.)):
            self.assertLessEqual(float(np.hypot(actual[i], actual[j]).max()), upper)

    def test_zero_rotation_matches_analytic_derivative_and_centered_difference(self):
        for dtype in (torch.float32, torch.float64):
            v = torch.zeros(3, dtype=dtype, requires_grad=True)
            r = v.new_tensor([0, 1, 0])

            def z(axis):
                return bloch._rodrigues_rotate_torch(*axis, *r)[2]

            z(v).backward()
            torch.testing.assert_close(v.grad, v.new_tensor([1, 0, 0]), rtol=0, atol=0)
            self.assertTrue(torch.autograd.gradcheck(z, v.detach().double().requires_grad_()))

    def test_zero_stokes_fallback_and_nonzero_jacobian(self):
        s = torch.tensor([[0., 0.], [1e-6, 0.]], dtype=torch.float64, requires_grad=True)
        c2, s2 = optics._stokes_unit_coeffs(*s.unbind(-1))
        (c2 + s2).sum().backward()
        torch.testing.assert_close(s.grad, s.new_tensor([[0., 0.], [0., 1e6]]), atol=1e-8, rtol=0)
        xy = torch.tensor([0.3, -0.4], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda t: optics._stokes_unit_coeffs(*t), xy))

    def test_zero_and_near_zero_complete_blocks(self):
        for name in ("bloch", "stokes"):
            for offset in (0., 1e-6, -1e-6):
                with self.subTest(name=name, offset=offset):
                    self.run_case(name, offset)

    def run_case(self, name, offset):
        torch.manual_seed(0)
        with torch.no_grad():
            if name == "bloch":
                m = ops.LindbladBlochResourceBlock(ops.LindbladBlochResourceConfig(d_model=2)).double()
                m.in_proj.bias.zero_()
                m.omega0_z.fill_(offset)
            else:
                m = ops.GaussianQuantumOpticsZPEBlock(ops.GaussianQuantumOpticsConfig(d_model=2)).double()
                b = m.drive_proj.bias.fill_(0.5)
                b[8], b[9] = -1e-4 + offset, 0

        def run(device, triton):
            m.to(device).zero_grad(set_to_none=True)
            x = torch.zeros(1, 1, 2, device=device, dtype=torch.float64, requires_grad=True)
            y, _ = m(x, use_triton=triton)
            y.sum().backward()
            values = [y.detach(), x.grad, *(p.grad for p in m.parameters())]
            for t in values:
                self.assertIsNotNone(t)
                self.assertTrue(torch.isfinite(t).all(), (device, triton, name))
            return values

        run("cpu", False)
        if torch.cuda.is_available():
            reference = run("cuda", False)
            if (bloch if name == "bloch" else optics).HAS_TRITON:
                actual = run("cuda", True)
                for left, right in zip(reference, actual):
                    torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-9)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "需要 CUDA")
class DelayedGradientTests(unittest.TestCase):
    def test_batch_parameter_gradients_repeat_and_match_cpu(self):
        from hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators import (
            corticospinal_chaotic_operators as spinal,
        )
        if not spinal.HAS_TRITON:
            self.skipTest("需要 Triton")
        # 依次覆盖共享参数归约、单元素，以及超过 128 通道的尾块。
        for batch, dim in ((64, 13), (1, 1), (3, 129)):
            with self.subTest(batch=batch, dim=dim):
                self.check_gradients(spinal, batch, dim)

    def check_gradients(self, spinal, batch, dim):
        length = 24
        rng = torch.Generator().manual_seed(2026)

        def draw(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float32)

        values = [draw(batch, length, dim) * 0.4 for _ in range(3)]
        values.extend(draw(batch, dim) * 0.3 for _ in range(3))
        values.extend(torch.full((dim,), x, dtype=torch.float32)
                      for x in (0.18, 0.08, 2.4, 0.25, 0.22))
        values.extend(torch.linspace(start, end, dim, dtype=torch.float32)
                      for start, end in ((1.35, 8.75), (1.65, 7.45)))
        weights = [draw(batch, length, dim)] + [draw(batch, dim) for _ in range(3)]

        def gradients(device):
            args = [x.detach().to(device).requires_grad_() for x in values]
            outputs = spinal.FusedDelayedCorticospinalDDEFunction.apply(
                *args, 0.12, 1e-2, 10.0, 0.10
            )
            grads = torch.autograd.grad(outputs, args[6:], [w.to(device) for w in weights])
            return torch.stack(grads).cpu()

        ref = gradients("cpu")
        first = gradients("cuda")
        self.assertTrue((ref.abs().amax(dim=1) > 0).all())
        torch.testing.assert_close(first, ref, atol=1e-4, rtol=1e-4)
        for _ in range(4):
            torch.testing.assert_close(gradients("cuda"), first, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
