"""Regression tests for Audit-123 Group D1 (#14-adaptive, #15, #16, #50-#54, #105, #106, #113)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import (  # noqa: E402
    adaptive_checkpointed_adjoint_megakernels as adaptive,
)
from hybrid_moa_vl_operator_suite.baryogenesis_parity_operators import (  # noqa: E402
    baryogenesis_parity_operators as parity,
)
from hybrid_moa_vl_operator_suite.dissociative_trauma_neuro_operators import (  # noqa: E402
    dissociative_trauma_neuro_operators as trauma,
)
from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import (  # noqa: E402
    high_order_pde_ode_megakernels as high,
)
from hybrid_moa_vl_operator_suite.local_self_modifying_operators import (  # noqa: E402
    local_self_modifying_operators as local,
)
from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import (  # noqa: E402
    physical_wave_dynamics_operators as wave,
)
from hybrid_moa_vl_operator_suite.tulpa_neuro_operators import (  # noqa: E402
    tulpa_neuro_operators as tulpa,
)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


# ==============================================================================
# #14 (adaptive_checkpointed_adjoint_megakernels): parameter width validation
# ==============================================================================
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "fn_cls,n_params,expected_from_d",
    [
        (adaptive.CheckpointedAdaptiveStormerVerletAutogradFn, 6, lambda d: d // 2),
        (adaptive.AdaptiveCrankNicolsonIMEX2DAutogradFn, 8, lambda d: d // 2),
        (adaptive.AdaptiveEmbeddedRK21ZPEWaveAutogradFn, 5, lambda d: d),
        (adaptive.AdaptiveDBIGaugeMembraneAutogradFn, 5, lambda d: d // 2),
    ],
)
def test_issue_014_adaptive_validates_parameter_widths(
    device: str, fn_cls, n_params: int, expected_from_d
) -> None:
    d_model = 8
    good_w = expected_from_d(d_model)
    x = torch.randn(2, 4, d_model, device=device, dtype=torch.float64)

    # Too short (input width larger than model parameter config)
    short_params = [torch.randn(good_w - 1, device=device, dtype=torch.float64) for _ in range(n_params)]
    with pytest.raises(ValueError, match="shape"):
        fn_cls.apply(x, *short_params)

    # Too long
    long_params = [torch.randn(good_w + 1, device=device, dtype=torch.float64) for _ in range(n_params)]
    with pytest.raises(ValueError, match="shape"):
        fn_cls.apply(x, *long_params)

    # Wrong rank (2D instead of 1D)
    bad_rank = [torch.randn(good_w, device=device, dtype=torch.float64) for _ in range(n_params)]
    bad_rank[0] = bad_rank[0].unsqueeze(0)
    with pytest.raises(ValueError, match="shape"):
        fn_cls.apply(x, *bad_rank)


# ==============================================================================
# #15: ChiralBoltzmann seven-tuple state validates first 6 tensors
# ==============================================================================
@pytest.mark.parametrize("idx", range(6))
def test_issue_015_chiral_boltzmann_validates_all_six_state_tensors(idx: int) -> None:
    cfg = parity.ChiralBoltzmannConfig(d_model=8)
    model = parity.ChiralBoltzmannBaryogenesisBlock(cfg).double()
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    _, state, _ = model(x, return_state=True)

    # Shape mismatch
    bad_shape = list(state)
    bad_shape[idx] = torch.zeros(2, model.n_modes + 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="shape"):
        model(x, state=tuple(bad_shape))

    # Non-tensor element
    bad_type = list(state)
    bad_type[idx] = "invalid"
    with pytest.raises(ValueError, match="shape"):
        model(x, state=tuple(bad_type))

    # Dtype mismatch
    bad_dtype = list(state)
    bad_dtype[idx] = state[idx].float()
    with pytest.raises(ValueError, match="device/dtype"):
        model(x, state=tuple(bad_dtype))

    if torch.cuda.is_available():
        bad_dev = list(state)
        bad_dev[idx] = state[idx].cuda()
        with pytest.raises(ValueError, match="device/dtype"):
            model(x, state=tuple(bad_dev))


# ==============================================================================
# #16: LocalNonlinearSelfModifyingOp validates groups and matrix widths
# ==============================================================================
def test_issue_016_local_self_mod_validates_state_group_and_matrix_dims() -> None:
    cfg = local.LocalSelfModConfig(d_model=8, num_local_groups=2, local_rank=2)
    model = local.LocalNonlinearSelfModifyingOp(cfg).double()
    x = torch.randn(2, 3, 8, dtype=torch.float64)

    for bad_shape in (
        (2, 3, 4, 4),  # wrong G
        (2, 2, 3, 4),  # wrong row width
        (2, 2, 4, 3),  # wrong col width
        (1, 3, 4, 4),  # shared batch with wrong G
    ):
        with pytest.raises(ValueError, match="state shape"):
            model(x, state=torch.zeros(bad_shape, dtype=torch.float64))

    # Valid shared batch state remains supported (contract #049)
    shared = model.init_state(1).double()
    out, next_state, _ = model(x, state=shared, return_state=True)
    assert out.shape == (2, 3, 8)
    assert next_state.shape == (2, 2, 4, 4)


# ==============================================================================
# #50: Custom eps_zpe propagates identically through CPU and GPU/Triton paths
# ==============================================================================
@pytest.mark.parametrize(
    "fn_cls,n_params,is_half_dim,extra_after_eps",
    [
        (wave.ReactionDiffusion2DAutogradFn, 6, True, (None,)),
        (wave.DBIGaugeMembraneAutogradFn, 5, True, ()),
        (high.CrankNicolsonIMEX2DAutogradFn, 7, True, (None,)),
        (high.RungeKuttaMidpointZPEWaveAutogradFn, 4, False, ()),
        (high.DBIRelativisticVerletGaugeAutogradFn, 5, True, ()),
        (adaptive.AdaptiveCrankNicolsonIMEX2DAutogradFn, 8, True, (None,)),
        (adaptive.AdaptiveEmbeddedRK21ZPEWaveAutogradFn, 5, False, ()),
        (adaptive.AdaptiveDBIGaugeMembraneAutogradFn, 5, True, ()),
    ],
)
def test_issue_050_custom_eps_zpe_cpu_and_gpu_parity(
    fn_cls, n_params: int, is_half_dim: bool, extra_after_eps: tuple
) -> None:
    torch.manual_seed(50)
    d_model = 8
    pw = d_model // 2 if is_half_dim else d_model
    x_cpu = torch.randn(2, 4, d_model, dtype=torch.float64)
    params_cpu = [torch.randn(pw, dtype=torch.float64) for _ in range(n_params)]

    y_low = fn_cls.apply(x_cpu, *params_cpu, 1e-4, *extra_after_eps)
    y_high = fn_cls.apply(x_cpu, *params_cpu, 0.25, *extra_after_eps)
    assert not torch.allclose(y_low, y_high)

    if torch.cuda.is_available():
        x_gpu = x_cpu.cuda()
        params_gpu = [p.cuda() for p in params_cpu]
        y_gpu = fn_cls.apply(x_gpu, *params_gpu, 0.25, *extra_after_eps)
        torch.testing.assert_close(y_gpu.cpu(), y_high, rtol=1e-12, atol=1e-12)


# ==============================================================================
# #51: CPU float64 in-place mutation after forward does not corrupt backward
# ==============================================================================
@pytest.mark.parametrize(
    "fn_cls,n_params,is_half_dim,extra_args",
    [
        (wave.SchwingerZPEWaveAutogradFn, 3, False, ()),
        (wave.SymplecticDampedHarmonicAutogradFn, 4, True, ()),
        (wave.ReactionDiffusion2DAutogradFn, 6, True, ()),
        (wave.DBIGaugeMembraneAutogradFn, 5, True, ()),
        (high.StormerVerletSymplecticAutogradFn, 5, True, ()),
        (high.CrankNicolsonIMEX2DAutogradFn, 7, True, ()),
        (high.RungeKuttaMidpointZPEWaveAutogradFn, 4, False, ()),
        (high.DBIRelativisticVerletGaugeAutogradFn, 5, True, ()),
        (adaptive.CheckpointedAdaptiveStormerVerletAutogradFn, 6, True, (2,)),
        (adaptive.AdaptiveCrankNicolsonIMEX2DAutogradFn, 8, True, ()),
        (adaptive.AdaptiveEmbeddedRK21ZPEWaveAutogradFn, 5, False, ()),
        (adaptive.AdaptiveDBIGaugeMembraneAutogradFn, 5, True, ()),
    ],
)
def test_issue_051_cpu_fp64_inplace_mutation_does_not_corrupt_backward(
    fn_cls, n_params: int, is_half_dim: bool, extra_args: tuple
) -> None:
    torch.manual_seed(51)
    d_model = 8
    pw = d_model // 2 if is_half_dim else d_model
    x0 = torch.randn(2, 4, d_model, dtype=torch.float64)
    p0 = [torch.randn(pw, dtype=torch.float64) for _ in range(n_params)]
    dy = torch.randn_like(x0)

    # Clean reference
    x_ref = x0.clone().requires_grad_(True)
    p_ref = [p.clone().requires_grad_(True) for p in p0]
    y_ref = fn_cls.apply(x_ref, *p_ref, *extra_args)
    y_ref.backward(dy)

    # Mutate input & first param in-place between forward and backward
    x_mut = x0.clone().requires_grad_(True)
    p_mut = [p.clone().requires_grad_(True) for p in p0]
    y_mut = fn_cls.apply(x_mut, *p_mut, *extra_args)
    with torch.no_grad():
        x_mut.add_(50.0)
        p_mut[0].add_(50.0)
    y_mut.backward(dy)

    torch.testing.assert_close(x_mut.grad, x_ref.grad, rtol=0.0, atol=0.0)
    for gm, gr in zip(p_mut, p_ref):
        torch.testing.assert_close(gm.grad, gr.grad, rtol=0.0, atol=0.0)


def test_issue_051_direct_numpy_schwinger_mutation_isolated() -> None:
    rng = np.random.default_rng(51)
    x = rng.normal(size=(2, 4, 8)).astype(np.float64)
    om = rng.normal(size=(8,)).astype(np.float64)
    mg = rng.normal(size=(8,)).astype(np.float64)
    al = rng.normal(size=(8,)).astype(np.float64)
    dy = rng.normal(size=(2, 4, 8)).astype(np.float64)

    _, cache_ref = wave.schwinger_zpe_wave_forward_numpy(x.copy(), om.copy(), mg.copy(), al.copy())
    ref = wave.schwinger_zpe_wave_backward_numpy(dy, cache_ref)

    x_buf = x.copy()
    om_buf = om.copy()
    _, cache = wave.schwinger_zpe_wave_forward_numpy(x_buf, om_buf, mg, al)
    x_buf[...] = 999.0
    om_buf[...] = -999.0
    got = wave.schwinger_zpe_wave_backward_numpy(dy, cache)

    for g, r in zip(got, ref):
        np.testing.assert_array_equal(g, r)


# ==============================================================================
# #52 & #53: Unified NumPy layers isolate public diagnostics & snapshot state
# ==============================================================================
def test_issue_052_053_physical_unified_layer_isolated_and_snapshotted() -> None:
    rng = np.random.default_rng(52)
    x = rng.normal(size=(2, 4, 8)).astype(np.float64)
    other = rng.normal(size=(2, 4, 8)).astype(np.float64)
    dy = rng.normal(size=(2, 4, 8)).astype(np.float64)

    cfg_ref = wave.PhysicalWaveDynamicsConfig(d_model=8, enable_schwinger_zpe=True)
    ref_layer = wave.UnifiedPhysicalWaveDynamicsLayer(cfg_ref)
    ref_layer.forward(x.copy())
    ref_dx, ref_grads = ref_layer.backward(dy)

    cfg = wave.PhysicalWaveDynamicsConfig(d_model=8, enable_schwinger_zpe=True)
    layer = wave.UnifiedPhysicalWaveDynamicsLayer(cfg)
    _, diag = layer.forward(x.copy())

    # #52: corrupt returned diagnostics and _stage_outputs
    diag["zpe"][...] = 12345.0
    diag.clear()
    layer._stage_outputs["ham"][...] = -12345.0

    # #53: mutate gates, flip branch flags, and run sub-ops on unrelated input
    layer.zpe_tunnel_gate[...] = 9.0
    layer.hamiltonian_symplectic_gate[...] = -9.0
    layer.config.enable_schwinger_zpe = False
    layer.config.enable_dbi_membrane = False
    layer.op_zpe.forward(other)
    layer.op_ham.forward(other)

    got_dx, got_grads = layer.backward(dy)
    np.testing.assert_array_equal(got_dx, ref_dx)
    for key in (
        "zpe_tunnel_gate",
        "hamiltonian_symplectic_gate",
        "reaction_diffusion_gate",
        "dbi_membrane_gate",
    ):
        np.testing.assert_array_equal(got_grads[key], ref_grads[key])
    for branch in ("zpe", "ham", "rd", "dbi"):
        for pname in ref_grads[branch]:
            np.testing.assert_array_equal(got_grads[branch][pname], ref_grads[branch][pname])

    # Flipping a branch from False (at forward) to True (at backward) must stay zero-grad
    disabled = wave.UnifiedPhysicalWaveDynamicsLayer(
        wave.PhysicalWaveDynamicsConfig(d_model=8, enable_schwinger_zpe=False)
    )
    disabled.forward(x.copy())
    disabled.config.enable_schwinger_zpe = True
    _, d_grads = disabled.backward(dy)
    assert float(d_grads["zpe_tunnel_gate"]) == 0.0
    assert all(np.all(v == 0.0) for v in d_grads["zpe"].values())


def test_issue_052_053_high_order_unified_layer_isolated_and_snapshotted() -> None:
    rng = np.random.default_rng(53)
    x = rng.normal(size=(2, 4, 8)).astype(np.float64)
    other = rng.normal(size=(2, 4, 8)).astype(np.float64)
    dy = rng.normal(size=(2, 4, 8)).astype(np.float64)

    ref_layer = high.UnifiedHighOrderPhysicsMegakernelLayer(8)
    ref_layer.forward(x.copy())
    ref_dx, ref_grads = ref_layer.backward(dy)

    layer = high.UnifiedHighOrderPhysicsMegakernelLayer(8)
    _, diag = layer.forward(x.copy())

    diag["verlet"][...] = 9999.0
    diag.clear()
    layer._outs["cn"][...] = -9999.0
    layer.gate_verlet[...] = 8.0
    layer.gate_cn[...] = -8.0
    layer.gate_rk2[...] = 7.0
    layer.gate_dbi[...] = -7.0
    layer.op_verlet.forward(other)
    layer.op_cn.forward(other)

    got_dx, got_grads = layer.backward(dy)
    np.testing.assert_array_equal(got_dx, ref_dx)
    for key in ("gate_verlet", "gate_cn", "gate_rk2", "gate_dbi"):
        np.testing.assert_array_equal(got_grads[key], ref_grads[key])
    for branch in ("verlet", "cn", "rk2", "dbi"):
        for pname in ref_grads[branch]:
            np.testing.assert_array_equal(got_grads[branch][pname], ref_grads[branch][pname])


# ==============================================================================
# #54: Empty sequences (L=0) return shaped empty tensors without crashing
# ==============================================================================
@pytest.mark.parametrize("device", _devices())
def test_issue_054_empty_sequence_recurrent_operators(device: str) -> None:
    B, L, G, D_g = 2, 0, 2, 4
    q = torch.empty((B, L, G, D_g), device=device, dtype=torch.float64, requires_grad=True)
    k = torch.empty_like(q, requires_grad=True)
    v = torch.empty_like(q, requires_grad=True)
    w_init = torch.randn((B, G, D_g, D_g), device=device, dtype=torch.float64, requires_grad=True)
    eta = torch.empty((B, L, G), device=device, dtype=torch.float64, requires_grad=True)
    gam = torch.empty_like(eta, requires_grad=True)

    y_rec, w_final = local.PersistentDeltaOjaSRAMFunction.apply(q, k, v, w_init, eta, gam, 0.1)
    assert y_rec.shape == (B, 0, G, D_g)
    assert y_rec.dtype == torch.float64 and y_rec.device.type == device
    torch.testing.assert_close(w_final, w_init)
    w_final.sum().backward()
    assert w_init.grad is not None
    torch.testing.assert_close(w_init.grad, torch.ones_like(w_init))

    # Dissociative trauma eager & Triton autograd function
    M = 4
    t_args_empty = [torch.empty((B, 0, M), device=device, dtype=torch.float64, requires_grad=True) for _ in range(7)]
    t_params = [torch.randn((M,), device=device, dtype=torch.float64, requires_grad=True) for _ in range(11)]
    t_outs = trauma.corticolimbic_bistable_mem_eager(*t_args_empty, *t_params, 0.1, 2.0, False)
    assert all(o.shape == (B, 0, M) and o.dtype == torch.float64 and o.device.type == device for o in t_outs)
    if device == "cuda":
        t_fn_outs = trauma.FusedCorticolimbicBistableMemFunction.apply(*t_args_empty, *t_params, 0.1, 2.0, False)
        assert all(o.shape == (B, 0, M) and o.dtype == torch.float64 and o.is_cuda for o in t_fn_outs)
        sum(o.sum() for o in t_fn_outs).backward()
        assert all(p.grad is not None and torch.all(p.grad == 0) for p in t_params)

    # Tulpa multi-agent active inference eager & Triton autograd function
    u_args_empty = [torch.empty((B, 0, M), device=device, dtype=torch.float64, requires_grad=True) for _ in range(5)]
    u_params = [torch.randn((M,), device=device, dtype=torch.float64, requires_grad=True) for _ in range(16)]
    u_outs = tulpa.active_inference_star_cn_eager(*u_args_empty, *u_params, 0.1, False)
    assert all(o.shape == (B, 0, M) and o.dtype == torch.float64 and o.device.type == device for o in u_outs)
    if device == "cuda":
        u_fn_outs = tulpa.FusedActiveInferenceStarCNFunction.apply(*u_args_empty, *u_params, 0.1, False)
        assert all(o.shape == (B, 0, M) and o.dtype == torch.float64 and o.is_cuda for o in u_fn_outs)
        sum(o.sum() for o in u_fn_outs).backward()
        assert all(p.grad is not None and torch.all(p.grad == 0) for p in u_params)


# ==============================================================================
# #105: Full-trajectory adaptive Verlet reference is independent & keeps eps_zpe
# ==============================================================================
def test_issue_105_uncheckpointed_reference_is_independent_and_preserves_eps_zpe(
    monkeypatch,
) -> None:
    rng = np.random.default_rng(105)
    B, L, D = 2, 7, 8
    Dh = D // 2
    eps_custom = 0.25
    x_np = rng.normal(size=(B, L, D)).astype(np.float64)
    om_np = rng.normal(size=(Dh,)).astype(np.float64)
    ga_np = rng.normal(size=(Dh,)).astype(np.float64)
    dt_np = rng.normal(size=(Dh,)).astype(np.float64)
    et_np = rng.normal(size=(Dh,)).astype(np.float64)
    lm_np = rng.normal(size=(Dh,)).astype(np.float64)
    kp_np = rng.normal(size=(Dh,)).astype(np.float64)
    dy_np = rng.normal(size=(B, L, D)).astype(np.float64)

    _, cache = adaptive.checkpointed_adaptive_verlet_forward_numpy(
        x_np, om_np, ga_np, dt_np, et_np, lm_np, kp_np, seg_len=3, eps_zpe=eps_custom
    )
    assert cache["eps_zpe"] == pytest.approx(eps_custom)
    ckpt_grads = adaptive.checkpointed_adaptive_verlet_backward_numpy(dy_np, cache)

    # Forbid calling checkpointed forward/backward or _anharmonic_force_and_derivs
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("reference must not reuse checkpointed helpers")

    with monkeypatch.context() as mp:
        mp.setattr(adaptive, "checkpointed_adaptive_verlet_forward_numpy", _forbidden)
        mp.setattr(adaptive, "checkpointed_adaptive_verlet_backward_numpy", _forbidden)
        mp.setattr(adaptive, "_anharmonic_force_and_derivs", _forbidden)
        ref_grads = adaptive.uncheckpointed_full_traj_adaptive_verlet_backward_numpy(dy_np, cache)

    # Verify against independent PyTorch float64 autograd graph
    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    om_t = torch.tensor(om_np, dtype=torch.float64, requires_grad=True)
    ga_t = torch.tensor(ga_np, dtype=torch.float64, requires_grad=True)
    dt_t = torch.tensor(dt_np, dtype=torch.float64, requires_grad=True)
    et_t = torch.tensor(et_np, dtype=torch.float64, requires_grad=True)
    lm_t = torch.tensor(lm_np, dtype=torch.float64, requires_grad=True)
    kp_t = torch.tensor(kp_np, dtype=torch.float64, requires_grad=True)
    dy_t = torch.tensor(dy_np, dtype=torch.float64)

    om = torch.nn.functional.softplus(om_t) + eps_custom
    ga = torch.sigmoid(ga_t)
    dt0 = torch.sigmoid(dt_t)
    et = torch.nn.functional.softplus(et_t) + eps_custom
    lm = torch.nn.functional.softplus(lm_t) + eps_custom
    kp = torch.nn.functional.softplus(kp_t) + eps_custom

    def _force_t(q):
        q2 = q * q
        s = 1.0 / (1.0 + kp * q2)
        return -(om * om) * q - lm * q * q2 * s * s * (1.0 + 0.5 * kp * q2), s

    qp = torch.zeros(B, Dh, dtype=torch.float64)
    pp = torch.zeros(B, Dh, dtype=torch.float64)
    yq_list, yp_list = [], []
    for t in range(L):
        ut, vt = x_t[:, t, :Dh], x_t[:, t, Dh:]
        eloc = ut * ut + vt * vt + (om * om) * qp * qp + pp * pp
        dtt = dt0 / torch.sqrt(1.0 + et * eloc)
        fp, _ = _force_t(qp)
        ph = (1.0 - 0.5 * ga) * pp + 0.5 * dtt * fp + 0.5 * vt
        qn = qp + dtt * ph + ut
        fn, sn = _force_t(qn)
        pn = (1.0 - 0.5 * ga) * ph + 0.5 * dtt * fn + 0.5 * vt
        eham = 0.5 * (pn * pn + (om * om) * qn * qn) + 0.25 * lm * (qn ** 4) * sn
        env = 1.0 / torch.sqrt(1.0 + kp * eham)
        yq_list.append(env * pn)
        yp_list.append(-env * om * qn)
        qp, pp = qn, pn
    y_t = torch.cat([torch.stack(yq_list, dim=1), torch.stack(yp_list, dim=1)], dim=-1)
    y_t.backward(dy_t)
    auto_grads = [t.grad.numpy() for t in (x_t, om_t, ga_t, dt_t, et_t, lm_t, kp_t)]

    for r, c, a in zip(ref_grads, ckpt_grads, auto_grads):
        np.testing.assert_allclose(r, a, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(r, c, rtol=1e-11, atol=1e-11)

    # Confirm custom eps_zpe actually differs from default EPS_ZPE
    default_grads = adaptive.uncheckpointed_full_traj_adaptive_verlet_backward_numpy(
        dy_np, cache, eps_zpe=adaptive.EPS_ZPE
    )
    assert not np.allclose(ref_grads[1], default_grads[1])


# ==============================================================================
# #106: Local self-modifying HBM diagnostics use dtype.itemsize and w_hist bytes
# ==============================================================================
@pytest.mark.parametrize("np_dtype", [np.float16, np.float32, np.float64])
def test_issue_106_delta_oja_hbm_diagnostics_exact(np_dtype) -> None:
    B, L, G, D_g = 2, 8, 2, 4
    rng = np.random.default_rng(106)
    q = rng.normal(size=(B, L, G, D_g)).astype(np_dtype)
    k = rng.normal(size=(B, L, G, D_g)).astype(np_dtype)
    v = rng.normal(size=(B, L, G, D_g)).astype(np_dtype)
    w_init = rng.normal(size=(G, D_g, D_g)).astype(np_dtype)
    eta = rng.uniform(0.1, 0.9, size=(B, L, G)).astype(np_dtype)
    gam = rng.uniform(0.5, 0.99, size=(B, L, G)).astype(np_dtype)

    _, _, diag = local.LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass(
        q, k, v, w_init, eta, gam
    )
    itemsize = np.dtype(np_dtype).itemsize
    w_hist = diag["w_hist"]
    assert diag["elem_bytes"] == itemsize
    assert diag["history_buffer_kb"] == pytest.approx(w_hist.nbytes / 1024.0)
    expected_eager_kb = (2 * B * L * G * D_g * D_g + 4 * B * L * G * D_g) * itemsize / 1024.0
    expected_inf_kb = (2 * B * G * D_g * D_g + 4 * B * L * G * D_g) * itemsize / 1024.0
    expected_actual_kb = expected_inf_kb + w_hist.nbytes / 1024.0

    assert diag["eager_hbm_kb"] == pytest.approx(expected_eager_kb)
    assert diag["theoretical_inference_hbm_kb"] == pytest.approx(expected_inf_kb)
    assert diag["persistent_hbm_kb"] == pytest.approx(expected_actual_kb)
    assert diag["hbm_saved_pct"] == pytest.approx(
        (1.0 - expected_actual_kb / expected_eager_kb) * 100.0
    )
    assert diag["hbm_saved_pct"] < diag["theoretical_inference_hbm_saved_pct"]


# ==============================================================================
# #113: Benchmark instantiates real ChiralBoltzmannBaryogenesisBlock & honest backend
# ==============================================================================
def test_issue_113_benchmark_uses_real_full_block_and_honest_backend_label(
    monkeypatch, capsys
) -> None:
    calls = []
    orig_forward = parity.ChiralBoltzmannBaryogenesisBlock.forward

    def spy_forward(self, *args, **kwargs):
        calls.append(True)
        return orig_forward(self, *args, **kwargs)

    monkeypatch.setattr(parity.ChiralBoltzmannBaryogenesisBlock, "forward", spy_forward)
    results = parity.run_chiral_p_cp_sequence_benchmark(
        device=torch.device("cpu"), epochs=2, seed=42, verbose=True
    )
    captured = capsys.readouterr().out

    assert len(calls) > 0
    assert set(results.keys()) == {"legacy_stateless", "chiral_no_cp", "full_chiral_boltzmann"}
    assert all(math.isfinite(val) and 0.0 <= val <= 1.0 for val in results.values())
    assert "PyTorch-Ref/cpu" in captured
    assert "(Triton)" not in captured
