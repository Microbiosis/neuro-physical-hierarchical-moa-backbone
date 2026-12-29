"""用于区分时钟复位、共享缓存和低精度计算的原因对照。"""
import copy
from dataclasses import replace
import math

import numpy as np
import torch

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import adaptive_checkpointed_adjoint_megakernels as adaptive
from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import distributed_sequence_parallel_adjoint as ring
from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import high_order_pde_ode_megakernels as high
from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import physical_wave_dynamics_operators as wave
from streams import delta, parity


def clock(ev):
    """仅适用于各模态初始速率相同的对照，验证遗漏的时间偏移。"""
    cfg = parity.ChiralBoltzmannConfig(d_model=32)
    model = parity.ChiralBoltzmannBaryogenesisBlock(cfg).double().to(ev.device)
    x = torch.randn(2, 37, 32, dtype=torch.double).to(ev.device).requires_grad_()
    weight = torch.randn(2, 24, 32, dtype=torch.double).to(ev.device)
    whole, terminal, _ = model(x, return_state=True)
    _, state, _ = model(x[:, :13], return_state=True)
    gradient = torch.autograd.grad(whole[:, 13:], x, weight)[0]
    rates = torch.nn.functional.softplus(model.dz_rate_raw.detach())
    if not bool((rates == rates[0]).all()):
        raise ValueError("该对照只适用于各通道同速的初始值")
    for label, offset in (("reset", 0.), ("advance", 13 * cfg.dt_step * float(rates[0]))):
        nxt = copy.deepcopy(model)
        nxt.config = replace(cfg, z0_init=cfg.z0_init + offset)
        y, rest, _ = nxt(x[:, 13:], state=state, return_state=True)
        d, = torch.autograd.grad(y, x, weight, retain_graph=(label == "reset"))
        errors = [delta(y, whole[:, 13:]), max(delta(u, v) for u, v in zip(terminal, rest)),
                  delta(gradient, d)]
        ev.check("CLOCK-" + label, all(g < 1e-5 for g in errors), offset=offset,
                 output=errors[0], terminal=errors[1], input_gradient=errors[2])


def cached(ev):
    if ev.device != "cpu":
        return
    specs = [
        wave.SchwingerZPEWavePacketOp, wave.SymplecticDampedHarmonicHamiltonianOp,
        wave.ReactionDiffusionField2DOp, wave.DBIGaugeMembraneDampingOp,
        high.StormerVerletSymplecticMegakernelOp, high.CrankNicolsonIMEX2DMegakernelOp,
        high.RungeKuttaMidpointZPEWaveOp, high.DBIRelativisticVerletGaugeOp,
        adaptive.CheckpointedAdaptiveStormerVerletOp, adaptive.AdaptiveCrankNicolsonIMEX2DOp,
        adaptive.AdaptiveEmbeddedRK21ZPEWaveOp, adaptive.AdaptiveDBIGaugeMembraneOp,
        ring.DistributedSequenceParallelEngine,
    ]
    data = np.random.default_rng(20261220).normal(size=(3, 2, 16, 8))
    x, other, dy = data

    def diff(pair, base):
        dx, g = pair
        ref, h = base
        if g.keys() != h.keys() or not g:
            raise ValueError("参数梯度集合不匹配或为空")
        errors = [np.max(np.abs(dx - ref)), *(np.max(np.abs(g[n] - h[n])) for n in g)]
        if not np.isfinite(errors).all():
            raise ValueError("梯度非有限")
        return float(max(errors))

    for cls in specs:
        def run(*inputs, reuse=False):
            obj = cls(d_model=8)
            for buf in inputs:
                obj.forward(buf)
            if reuse:
                inputs[-1][...] = other
            return obj.backward(dy)

        ref_a = run(x.copy())
        ref_b = run(other.copy())
        mixed = run(x.copy(), other.copy())
        reused = run(x.copy(), reuse=True)
        # 接口名为 backward(dy)，不提供请求标识。第二次调用替换前次缓存属于适用边界。
        ev.check("CACHE-" + cls.__name__, None, error_for_A=diff(mixed, ref_a),
                 error_for_B=diff(mixed, ref_b), buffer_reuse_error=diff(reused, ref_a))


def rotation_reference(ev):
    # 对同一矩阵分别使用低精度、单精度和双精度求指数，输出写回同一个目标类型。
    for dtype in (torch.float16, torch.bfloat16):
        for math_type in (dtype, torch.float32, torch.float64):
            h = torch.tensor([[0., .5], [-.5, 0.]], device=ev.device, dtype=dtype, requires_grad=True)
            try:
                y = torch.matrix_exp(h.to(math_type)).to(dtype)[:, 0]
                y.sum().backward()
            except (RuntimeError, NotImplementedError) as exc:
                ev.check(f"EXP-{dtype}-{math_type}", None, unsupported=str(exc).splitlines()[0])
                continue
            target = y.double().new_tensor([math.cos(.5), -math.sin(.5)])
            gap = delta(y.double(), target)
            finite = bool(torch.isfinite(h.grad).all())
            ev.check(f"EXP-{dtype}-{math_type}", gap < .01 and finite, error=gap,
                     gradient_finite=finite, output=y.tolist())


def shut_gate(ev):
    module = wave.UnifiedPhysicalWaveDynamicsModule(wave.PhysicalWaveDynamicsConfig(d_model=8))
    module = module.double().to(ev.device)
    # 默认关断系数是诊断缓冲区。仅在探针中开启求导，仍测量默认主输出与诊断量的依赖性。
    parameter = module.kappa_shut_raw.requires_grad_(True)
    x = torch.randn(2, 16, 8, dtype=torch.double).to(ev.device)
    y, meta = module(x)
    gate = meta["g_shut_tensor"]
    (dy,) = torch.autograd.grad(y.sum(), parameter, allow_unused=True)
    (dg,) = torch.autograd.grad(gate.sum(), parameter)
    with torch.no_grad():
        parameter.add_(1.)
        y2, meta2 = module(x)
    ev.check("WAVE-gate", None, output_error=delta(y, y2), y_gradient=None if dy is None else float(dy),
             gate_error=delta(gate, meta2["g_shut_tensor"]), gate_gradient=float(dg),
             gate_shape=list(gate.shape))


CASES = [clock, cached, rotation_reference, shut_gate]
