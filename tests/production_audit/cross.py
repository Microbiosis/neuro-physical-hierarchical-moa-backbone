"""跨模态接口、边界条件与证明适用范围。"""
import math

import numpy as np
import torch

from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import cross_modal_semigroup as cm


def layer(ev, dt=0.25, gamma=0.0):
    cfg = cm.CrossModalSemigroupConfig(shared_dim=2, dt=dt, lindblad_gamma=gamma)
    return cm.CrossModalSemigroupLayer(cfg).double().to(ev.device)


def diagnostics(ev):
    eye = np.eye(3)
    info = cm.cross_modal_align_loss_np(eye, eye)
    got = [info["rank_a"], info["rank_b"]]
    partial = cm.cross_modal_align_loss_np(eye, np.diag([1., 1., 0.]))
    ev.check("CM-rank", got == [3, 3] and [partial["rank_a"], partial["rank_b"]] == [3, 2],
             identity=got, partial=[partial["rank_a"], partial["rank_b"]], expected=[[3, 3], [3, 2]])
    z = np.ones((8, 2))
    const = cm.cross_modal_align_loss_np(eye, eye, z, z)
    ev.check("CM-fiber", None, variance=z.var(0).tolist(), energy=const["fiber_energy_a"],
             penalty=const["fiber_collapse_penalty"])


def guards(ev):
    x = torch.tensor([[1., 0.]], dtype=torch.double, device=ev.device)
    for name, dt, gamma in (("normal", .25, .5), ("negative-rate", .25, -1.),
                            ("negative-time", -.25, .5), ("nan-time", math.nan, .5),
                            ("nan-rate", .25, math.nan)):
        valid = name == "normal"
        result = {}
        for backend in ("numpy", "torch"):
            try:
                if backend == "numpy":
                    state = cm.InfoState(np.array([1., 0.]), dt=dt)
                    y = cm.semigroup_dissipate_np(state, gamma=gamma).state
                    ratio = float(np.vdot(y, y).real)
                else:
                    with torch.no_grad():
                        a, b = layer(ev, dt, gamma)(x, x)
                        ratio = float((a.square().sum() + b.square().sum()) / 2)
                result[backend] = ratio
            except ValueError:
                result[backend] = "拒绝"
        ok = all(math.isclose(v, math.exp(-2 * dt * gamma), abs_tol=1e-12)
                 if valid and isinstance(v, float) else not valid and v == "拒绝"
                 for v in result.values())
        ev.check("CM-" + name, ok, dt=dt, gamma=gamma, energy_ratios=result)


def paired(ev):
    x = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.double, device=ev.device)
    b = x.clone().requires_grad_()
    m = layer(ev)
    ref, _ = m(x, b)
    dy, = torch.autograd.grad(ref[0].sum(), b)
    ev.check("CM-paired", ref.shape == x.shape and float(dy[1].abs().max()) == 0.,
             shape=list(ref.shape), other_gradient=dy[1].tolist())
    try:
        out, out_b = m(x[:, None, :], b)
        dy, = torch.autograd.grad(out[0].sum(), b)
    except (RuntimeError, ValueError):
        ev.check("CM-broadcast", True, rejected=True)
        return
    ratio = (out.square().sum() + out_b.square().sum()) / (x.square().sum() + b.square().sum())
    ev.check("CM-broadcast", float(dy[1].abs().max()) == 0. and float(ratio.detach()) <= 1 + 1e-12,
             a=[2, 1, 2], b=[2, 2], shape=list(out.shape), other_gradient=dy[1].tolist(),
             energy_ratio=float(ratio.detach()))


@torch.no_grad()
def mixing(ev):
    x, y = np.eye(2)
    a, b = cm.InfoState(x), cm.InfoState(y)
    tx, ty = (torch.tensor(v, device=ev.device) for v in (x, y))
    m = layer(ev)
    for name, value in (("zero", 0.), ("positive", math.log(3.))):
        expected, _ = cm.semigroup_mix_np(a, b, np.array([[value]]))
        m.mix_logit.fill_(value)
        got, _ = m(tx, ty)
        m.mix_logit.fill_(-value)
        flipped, _ = m(tx, ty)
        ev.check("CM-logit-" + name, np.allclose(got.cpu().numpy(), expected.state, atol=1e-12),
                 logit=value, numpy=expected.state.real.tolist(), torch=got.tolist(),
                 torch_opposite_sign=flipped.tolist())
    m.mix_logit.fill_(math.log(3.))
    t0, _ = m(tx, ty, dt=0.)
    one, _ = m(tx, ty, dt=1.)
    two, _ = m(*m(tx, ty, dt=.5), dt=.5)
    ev.check("CM-time-law", None, identity_gap=float((t0 - tx).abs().max()),
             composition_gap=float((one - two).abs().max()))


def projection(ev):
    psi = np.ones(2) / math.sqrt(2.)
    raw = np.array([np.diag([1., 0.]), np.diag([0., 1.])])
    full = cm.kraus_channel_apply_np(np.outer(psi, psi), cm.stiefel_kraus_operators_np(raw))
    reduced = cm.semigroup_dissipate_np(cm.InfoState(psi), raw_kraus_blocks=raw).state
    ev.check("CM-density", abs(np.trace(full).real - 1.) < 1e-12,
             trace=np.trace(full).real, eigenvalues=np.linalg.eigvalsh(full).tolist(),
             returned_energy=np.vdot(reduced, reduced).real)


CASES = [diagnostics, guards, paired, mixing, projection]
