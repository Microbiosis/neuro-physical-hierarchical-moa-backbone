"""Group D2 regressions for the 123-item static audit (#17, #23, #55-#67, #72-tidal/supermembrane)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.nbsc_omega_operator import nbsc_omega_operator as nbsc
from hybrid_moa_vl_operator_suite.neuro_nonlinear_operators import (
    neuro_nonlinear_operators as neuro,
)
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import (
    quantum_resource_phasing_operators as qrp,
)
from hybrid_moa_vl_operator_suite.quantum_tidal_operators import (
    quantum_tidal_operators as tidal,
)
from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin
from hybrid_moa_vl_operator_suite.spinal_cord_pathway_operators import (
    spinal_cord_pathway_operators as spinal,
)
from hybrid_moa_vl_operator_suite.supermembrane_spacetime_operators import (
    supermembrane_spacetime_operators as brane,
)
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import (
    vacuum_zpe_fluctuation_operators as zpe,
)

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


# ---------------------------------------------------------------------------
# Item #17: External potential/force broadcast safety across eager and Triton
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_item_017_quantum_tidal_broadcast_v_ext_parity_and_validation(device: str) -> None:
    torch.manual_seed(17)
    cfg = tidal.SplitStepSchrodingerConfig(d_model=8, n_steps=2, dt_step=0.1, dx_grid=0.25)
    block = tidal.SplitStepSchrodingerTidalBlock(cfg).to(device=device, dtype=torch.float64)
    x = torch.randn(3, 6, 8, device=device, dtype=torch.float64)
    v_small_eager = torch.randn(1, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    v_small_tri = v_small_eager.detach().clone().requires_grad_(True)

    out_eager, _ = block(x, v_ext_override=v_small_eager, use_triton=False)
    out_tri, _ = block(x, v_ext_override=v_small_tri, use_triton=True)
    torch.testing.assert_close(out_tri, out_eager, rtol=1e-10, atol=1e-10)

    out_eager.square().mean().backward()
    out_tri.square().mean().backward()
    assert v_small_eager.grad.shape == (1, 6, 4)
    assert v_small_tri.grad.shape == (1, 6, 4)
    torch.testing.assert_close(v_small_tri.grad, v_small_eager.grad, rtol=1e-10, atol=1e-10)

    # Direct autograd function call with smaller batch tensor.
    pr = torch.randn(3, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    pi = torch.randn(3, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    ve_e = torch.randn(1, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    ve_t = ve_e.detach().clone().requires_grad_(True)
    or_e, oi_e = tidal.FusedSchrodingerPotentialKickFunction.apply(
        pr, pi, ve_e, block.omega, block.harm_weights, block.harm_phases, block.tidal_freq,
        0.05, 0.25, 0.1, False,
    )
    or_t, oi_t = tidal.FusedSchrodingerPotentialKickFunction.apply(
        pr.detach().clone().requires_grad_(True),
        pi.detach().clone().requires_grad_(True),
        ve_t, block.omega, block.harm_weights, block.harm_phases, block.tidal_freq,
        0.05, 0.25, 0.1, True,
    )
    torch.testing.assert_close(or_t, or_e, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(oi_t, oi_e, rtol=1e-10, atol=1e-10)
    (or_e.square().sum() + oi_e.square().sum()).backward()
    (or_t.square().sum() + oi_t.square().sum()).backward()
    assert ve_t.grad.shape == (1, 6, 4)
    torch.testing.assert_close(ve_t.grad, ve_e.grad, rtol=1e-10, atol=1e-10)

    with pytest.raises(ValueError, match="broadcast"):
        block(x, v_ext_override=torch.zeros(2, 6, 4, device=device, dtype=torch.float64))
    with pytest.raises(ValueError, match="broadcast"):
        block(x, v_ext_override=torch.zeros(1, 3, 6, 4, device=device, dtype=torch.float64))


@pytest.mark.parametrize("device", DEVICES)
def test_item_017_supermembrane_broadcast_f_ext_parity_and_validation(device: str) -> None:
    torch.manual_seed(171)
    cfg = brane.SymplecticRelativisticBraneConfig(d_model=8, n_steps=2, dt_step=0.05, dx_grid=0.25)
    block = brane.SymplecticRelativisticBraneBlock(cfg).to(device=device, dtype=torch.float64)
    x = torch.randn(3, 6, 8, device=device, dtype=torch.float64)
    f_small_eager = torch.randn(1, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    f_small_tri = f_small_eager.detach().clone().requires_grad_(True)

    out_eager, _ = block(x, f_ext_override=f_small_eager, use_triton=False)
    out_tri, _ = block(x, f_ext_override=f_small_tri, use_triton=True)
    torch.testing.assert_close(out_tri, out_eager, rtol=1e-10, atol=1e-10)

    out_eager.square().mean().backward()
    out_tri.square().mean().backward()
    assert f_small_eager.grad.shape == (1, 6, 4)
    assert f_small_tri.grad.shape == (1, 6, 4)
    torch.testing.assert_close(f_small_tri.grad, f_small_eager.grad, rtol=1e-10, atol=1e-10)

    phi = torch.randn(3, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    pi = torch.randn(3, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    fe_e = torch.randn(1, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    fe_t = fe_e.detach().clone().requires_grad_(True)
    ts = torch.ones(4, device=device, dtype=torch.float64)
    m2 = torch.full((4,), 0.2, device=device, dtype=torch.float64)
    op_e = brane.FusedBraneSymplecticKickFunction.apply(
        phi, pi, fe_e, ts, m2, block.w_kk, block.kappa_warp, block.omega_kk,
        0.05, 0.25, 1e-4, False,
    )
    op_t = brane.FusedBraneSymplecticKickFunction.apply(
        phi.detach().clone().requires_grad_(True),
        pi.detach().clone().requires_grad_(True),
        fe_t, ts, m2, block.w_kk, block.kappa_warp, block.omega_kk,
        0.05, 0.25, 1e-4, True,
    )
    torch.testing.assert_close(op_t, op_e, rtol=1e-10, atol=1e-10)
    op_e.square().sum().backward()
    op_t.square().sum().backward()
    assert fe_t.grad.shape == (1, 6, 4)
    torch.testing.assert_close(fe_t.grad, fe_e.grad, rtol=1e-10, atol=1e-10)

    with pytest.raises(ValueError, match="broadcast"):
        block(x, f_ext_override=torch.zeros(2, 6, 4, device=device, dtype=torch.float64))
    with pytest.raises(ValueError, match="broadcast"):
        block(x, f_ext_override=torch.zeros(1, 3, 6, 4, device=device, dtype=torch.float64))


# ---------------------------------------------------------------------------
# Item #23: Spin Triton/adjoint sequence entries validate input width vs M
# ---------------------------------------------------------------------------
def test_item_023_spin_sequence_gpu_and_adjoint_validate_shapes() -> None:
    u_bad = torch.randn(2, 3, 4, dtype=torch.complex128)
    M_two = torch.eye(4, dtype=torch.complex128).repeat(2, 1, 1)
    M_tv_two = M_two.unsqueeze(0).repeat(3, 1, 1, 1)
    M_bad_inner = torch.eye(3, dtype=torch.complex128).unsqueeze(0)

    if spin.HAS_TRITON and torch.cuda.is_available():
        u_cuda = u_bad.cuda()
        for M in (M_two.cuda(), M_tv_two.cuda(), M_bad_inner.cuda()):
            with pytest.raises(ValueError):
                spin.sequence_triton_forward(u_cuda, M, 1.0)
            with pytest.raises(ValueError):
                spin.sequence_triton_backward(u_cuda, u_cuda, u_cuda, M, 1.0)
        with pytest.raises(ValueError):
            spin.sequence_triton_backward(
                torch.randn(2, 3, 8, dtype=torch.complex128, device="cuda"),
                u_cuda,
                u_cuda,
                torch.eye(4, dtype=torch.complex128, device="cuda").unsqueeze(0),
                1.0,
            )

    ur = torch.randn(2, 3, 8, dtype=torch.float64)
    Mr_two = torch.eye(8, dtype=torch.float64).repeat(2, 1, 1)
    with pytest.raises(ValueError):
        spin.sequence_adjoint_real(ur, ur, ur, Mr_two, 1.0)
    with pytest.raises(ValueError):
        spin.sequence_adjoint_real(
            torch.randn(2, 3, 16, dtype=torch.float64),
            ur,
            ur,
            torch.eye(8, dtype=torch.float64).unsqueeze(0),
            1.0,
        )


# ---------------------------------------------------------------------------
# Item #55: Empty sequence rejected cleanly in QuantumResourcePhasingOp
# ---------------------------------------------------------------------------
def test_item_055_qrp_rejects_empty_sequence_and_batch() -> None:
    op = qrp.QuantumResourcePhasingOp(qrp.QuantumResourcePhasingConfig(d_model=16, n_heads=4))
    with pytest.raises(ValueError, match="Empty sequence|batch"):
        op(torch.empty(2, 0, 16))
    with pytest.raises(ValueError, match="Empty sequence|batch"):
        op(torch.empty(0, 4, 16))


# ---------------------------------------------------------------------------
# Item #56: reliability_eps validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_eps", [0.0, -1e-3, -1.0, float("nan"), float("inf")])
def test_item_056_qrp_rejects_invalid_reliability_eps(bad_eps: float) -> None:
    with pytest.raises(ValueError, match="reliability_eps"):
        qrp.QuantumResourcePhasingConfig(d_model=16, n_heads=4, reliability_eps=bad_eps)

    op = qrp.QuantumResourcePhasingOp(qrp.QuantumResourcePhasingConfig(d_model=16, n_heads=4))
    op.config.reliability_eps = bad_eps
    with pytest.raises(ValueError, match="reliability_eps"):
        op(torch.randn(1, 3, 16))

    q = np.ones((1, 2, 3, 4), dtype=np.float64)
    rel = np.ones((1, 3), dtype=np.float64)
    lam = np.zeros(2, dtype=np.float64)
    with pytest.raises(ValueError, match="reliability_eps"):
        qrp.QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_forward(
            q, q, q, rel, lam, lam, reliability_eps=bad_eps
        )
    attn = np.full((1, 2, 3, 3), 1.0 / 3.0, dtype=np.float64)
    with pytest.raises(ValueError, match="reliability_eps"):
        qrp.QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_backward(
            q, q, q, q, rel, lam, lam, attn, reliability_eps=bad_eps
        )


# ---------------------------------------------------------------------------
# Item #57: Half-precision / tiny energy_eps stability in backward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device", DEVICES)
def test_item_057_qrp_tiny_energy_eps_no_nan_backward(dtype: torch.dtype, device: str) -> None:
    if device == "cpu" and dtype == torch.float16:
        pytest.skip("CPU fp16 smoke covered on CUDA; still test bf16/fp32 on CPU") if torch.cuda.is_available() else None
    energy_eps = 1e-25 if dtype == torch.float32 else 1e-8
    a = torch.full((2, 4, 8), -10.0, device=device, dtype=dtype, requires_grad=True)
    p = torch.zeros((2, 4, 8), device=device, dtype=dtype, requires_grad=True)
    s = torch.full((2, 4, 8), -10.0, device=device, dtype=dtype, requires_grad=True)
    u = torch.full((2, 4, 8), -100.0, device=device, dtype=dtype, requires_grad=True)
    v = torch.full((2, 4, 8), -100.0, device=device, dtype=dtype, requires_grad=True)

    out_r, out_i, rel = qrp.FusedQuantumResourcePhasingFunction.apply(
        a, p, s, u, v, 1e-3, 0.05, energy_eps
    )
    assert torch.isfinite(out_r).all()
    assert torch.isfinite(out_i).all()
    assert torch.isfinite(rel).all()

    (out_r.float().sum() + out_i.float().sum() + rel.float().sum()).backward()
    for tensor in (a, p, s, u, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


# ---------------------------------------------------------------------------
# Items #58 & #59: NBSC refractory and return_strong validation
# ---------------------------------------------------------------------------
def test_item_058_nbsc_validates_refractory_dtype_and_range() -> None:
    op = nbsc.NBSCOperator()
    state = op.initial_state(2)
    drive = torch.zeros(2, op.neuron_count)
    load = torch.zeros(2, op.segments)

    for bad_dtype in (torch.float32, torch.bool, torch.uint8, torch.int32):
        bad_ref = torch.zeros_like(state.refractory, dtype=bad_dtype)
        with pytest.raises(TypeError, match="refractory"):
            op(state._replace(refractory=bad_ref), drive, load)

    bad_float_inf = torch.full_like(state.refractory, float("inf"), dtype=torch.float32)
    with pytest.raises(TypeError, match="refractory"):
        op(state._replace(refractory=bad_float_inf), drive, load)

    for bad_val in (-1, op.refractory_steps + 1, 10**12):
        bad_ref = torch.full_like(state.refractory, bad_val)
        with pytest.raises(ValueError, match="refractory"):
            op(state._replace(refractory=bad_ref), drive, load)

    # Boundary valid refractory counter recovers normally.
    valid_ref = torch.full_like(state.refractory, op.refractory_steps)
    out = op(state._replace(refractory=valid_ref), drive, load)
    assert torch.all(out.state.refractory == op.refractory_steps - 1)


def test_item_059_nbsc_validates_return_strong_bool_dtype() -> None:
    op = nbsc.NBSCOperator()
    state = op.initial_state(2)
    drive = torch.zeros(2, op.neuron_count)
    load = torch.zeros(2, op.segments)

    for bad_dtype in (torch.float32, torch.int64, torch.uint8):
        bad_strong = torch.zeros_like(state.return_strong, dtype=bad_dtype)
        with pytest.raises(TypeError, match="return_strong"):
            op(state._replace(return_strong=bad_strong), drive, load)


# ---------------------------------------------------------------------------
# Item #60: NeuroNonlinearConfig STP time constants must be finite and positive
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_tau", [0.0, -1.0, float("nan"), float("inf")])
def test_item_060_neuro_rejects_invalid_stp_time_constants(bad_tau: float) -> None:
    with pytest.raises(ValueError, match="stp_tau_facil"):
        neuro.NeuroNonlinearConfig(d_model=16, n_heads=4, stp_tau_facil=bad_tau)
    with pytest.raises(ValueError, match="stp_tau_rec"):
        neuro.NeuroNonlinearConfig(d_model=16, n_heads=4, stp_tau_rec=bad_tau)

    op = neuro.NonlinearDendriticNeuroOp(neuro.NeuroNonlinearConfig(d_model=16, n_heads=4))
    op.config.stp_tau_facil = bad_tau
    with pytest.raises(ValueError, match="stp_tau_facil"):
        op(torch.randn(1, 3, 16))
    op.config.stp_tau_facil = 4.0
    op.config.stp_tau_rec = bad_tau
    with pytest.raises(ValueError, match="stp_tau_rec"):
        op(torch.randn(1, 3, 16))


# ---------------------------------------------------------------------------
# Item #61: SpinalCPGReflexODEConfig phi_beta must be finite and positive
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_beta", [0.0, -2.0, float("nan"), float("inf")])
def test_item_061_spinal_rejects_invalid_phi_beta(bad_beta: float) -> None:
    with pytest.raises(ValueError, match="phi_beta"):
        spinal.SpinalCPGReflexODEConfig(d_model=8, phi_beta=bad_beta)

    block = spinal.SpinalCPGReflexODEBlock(spinal.SpinalCPGReflexODEConfig(d_model=8, phi_beta=2.0))
    x = torch.randn(1, 3, 8)
    block.phi_beta = bad_beta
    with pytest.raises(ValueError, match="phi_beta"):
        block(x, use_triton=False)

    ia = torch.zeros(1, 3, 4)
    with pytest.raises(ValueError, match="phi_beta"):
        spinal.spinal_cpg_renshaw_ode_eager(
            ia, ia, ia, ia, ia,
            block.tau_u_raw, block.tau_v_raw, block.tau_r_raw,
            block.b_adapt_raw, block.w_ia_raw, block.w_rc_raw, block.kappa_raw,
            block.i_tonic, block.init_uf, block.init_ue,
            0.2, 0.5, bad_beta, False,
        )


# ---------------------------------------------------------------------------
# Item #62: Positive/finite hbar and dx_grid across tidal, supermembrane, vacuum
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_val", [0.0, -0.25, float("nan"), float("inf")])
def test_item_062_hbar_and_dx_grid_validation(bad_val: float) -> None:
    # Quantum tidal
    with pytest.raises(ValueError, match="dx_grid"):
        tidal.SplitStepSchrodingerConfig(d_model=8, dx_grid=bad_val)
    with pytest.raises(ValueError, match="hbar"):
        tidal.SplitStepSchrodingerConfig(d_model=8, hbar=bad_val)
    with pytest.raises(ValueError, match="dx_grid"):
        tidal.compute_schrodinger_k2(8, bad_val, torch.device("cpu"), torch.float64)

    t_cfg = tidal.SplitStepSchrodingerConfig(d_model=8, n_steps=1)
    t_blk = tidal.SplitStepSchrodingerTidalBlock(t_cfg)
    psi = torch.zeros(1, 4, 4)
    with pytest.raises(ValueError, match="dx_grid"):
        tidal.strang_ssfm_propagate(
            psi, psi, psi, torch.ones(4), t_blk.omega, t_blk.harm_weights,
            t_blk.harm_phases, t_blk.tidal_freq, n_steps=1, dt_step=0.1,
            dx_grid=bad_val, hbar=1.0, use_triton=False,
        )
    with pytest.raises(ValueError, match="hbar"):
        tidal.strang_ssfm_propagate(
            psi, psi, psi, torch.ones(4), t_blk.omega, t_blk.harm_weights,
            t_blk.harm_phases, t_blk.tidal_freq, n_steps=1, dt_step=0.1,
            dx_grid=0.25, hbar=bad_val, use_triton=False,
        )

    # Supermembrane
    with pytest.raises(ValueError, match="dx_grid"):
        brane.SymplecticRelativisticBraneConfig(d_model=8, dx_grid=bad_val)
    b_cfg = brane.SymplecticRelativisticBraneConfig(d_model=8, n_steps=1)
    b_blk = brane.SymplecticRelativisticBraneBlock(b_cfg)
    ones4 = torch.ones(4)
    with pytest.raises(ValueError, match="dx_grid"):
        brane.brane_hamiltonian_energy(
            psi, psi, psi, ones4, ones4, ones4, ones4,
            b_blk.w_kk, b_blk.kappa_warp, b_blk.omega_kk, dx_grid=bad_val,
        )
    with pytest.raises(ValueError, match="dx_grid"):
        brane.symplectic_brane_propagate(
            psi, psi, psi, ones4, ones4, ones4, ones4,
            b_blk.w_kk, b_blk.kappa_warp, b_blk.omega_kk,
            n_steps=1, dt_step=0.1, dx_grid=bad_val, use_triton=False,
        )

    # Vacuum ZPE
    with pytest.raises(ValueError, match="hbar"):
        zpe.GaussianQuantumOpticsConfig(d_model=8, hbar=bad_val)
    with pytest.raises(ValueError, match="dt_step"):
        zpe.GaussianQuantumOpticsConfig(d_model=8, dt_step=bad_val)
    with pytest.raises(ValueError, match="hbar"):
        zpe.gaussian_state_vn_entropy(torch.ones(2, 2), hbar=bad_val)
    z_blk = zpe.GaussianQuantumOpticsZPEBlock(zpe.GaussianQuantumOpticsConfig(d_model=8))
    z_blk.config.hbar = bad_val
    with pytest.raises(ValueError, match="hbar"):
        z_blk(torch.randn(1, 2, 8), use_triton=False)


# ---------------------------------------------------------------------------
# Item #63: Exact contraction bound 0 <= max_squeezing_frac < 0.5
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_frac", [-0.1, 0.5, 0.51, 0.8, 1.0, float("nan"), float("inf")])
def test_item_063_vacuum_rejects_unstable_max_squeezing_frac(bad_frac: float) -> None:
    with pytest.raises(ValueError, match="max_squeezing_frac"):
        zpe.GaussianQuantumOpticsConfig(d_model=8, max_squeezing_frac=bad_frac)

    blk = zpe.GaussianQuantumOpticsZPEBlock(zpe.GaussianQuantumOpticsConfig(d_model=8))
    blk.config.max_squeezing_frac = bad_frac
    with pytest.raises(ValueError, match="max_squeezing_frac"):
        blk(torch.randn(1, 2, 8), use_triton=False)


def test_item_063_vacuum_valid_boundary_enforces_strict_contraction() -> None:
    for frac in (0.0, 0.45, 0.499):
        cfg = zpe.GaussianQuantumOpticsConfig(d_model=8, max_squeezing_frac=frac, gamma_init=1.2, dt_step=0.25)
        gam = 1.2
        lam = math.exp(-0.5 * gam * cfg.dt_step)
        r_max = min(cfg.max_squeezing_frac * gam * cfg.dt_step, 0.45)
        assert lam * math.exp(r_max) < 1.0
        blk = zpe.GaussianQuantumOpticsZPEBlock(cfg)
        out, diag = blk(torch.randn(1, 4, 8), use_triton=False)
        assert torch.isfinite(out).all()
        assert diag["min_heisenberg_margin"] >= -1e-6


# ---------------------------------------------------------------------------
# Item #64: Single-group (L, 1) angles and (L, 3, 1) axes are time-varying
# ---------------------------------------------------------------------------
def test_item_064_single_group_2d_angle_and_3d_axis_are_time_varying() -> None:
    L = 4
    th_l = np.linspace(0.1, 0.4, L)
    th_r = np.linspace(-0.3, 0.0, L)
    ax_l = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    ax_r = np.tile(np.array([[0.0, 0.0, 1.0]]), (L, 1))
    b_vec = np.linspace(0.0, 0.3, L)[:, None] * np.array([[0.0, 0.0, 1.0]])

    seq_compact = {
        "theta_L": th_l,
        "theta_R": th_r,
        "axis_L": ax_l,
        "axis_R": ax_r,
        "B": b_vec,
        "mu": np.ones(L),
        "mass": np.full(L, 0.1),
        "gamma": np.full(L, 0.02),
    }
    seq_explicit_g = {
        "theta_L": th_l[:, None],
        "theta_R": th_r[:, None],
        "axis_L": ax_l[:, :, None],
        "axis_R": ax_r[:, :, None],
        "B": b_vec[:, :, None],
        "mu": np.ones((L, 1)),
        "mass": np.full((L, 1), 0.1),
        "gamma": np.full((L, 1), 0.02),
    }
    M_compact = spin.propagator_sequence_numpy(seq_compact, dt=0.1, n_groups=1)
    M_explicit = spin.propagator_sequence_numpy(seq_explicit_g, dt=0.1, n_groups=1)
    assert M_explicit.shape == (L, 1, 4, 4)
    np.testing.assert_allclose(M_explicit, M_compact, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Item #65: fit_chiral_procrustes and fit_procrustes share attenuation floor
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale_val", [1e-14, 1e-16])
def test_item_065_chiral_fit_report_matches_written_gamma_at_tiny_scale(scale_val: float) -> None:
    cfg = spin.SpinChiralityConfig(dim=4, dt=1.0, absorption=True)
    op = spin.RealSpinChiralityOperator(cfg, representation="chiral4", dtype=torch.float64)
    x = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]], dtype=torch.float64)
    y = scale_val * x
    report = op.fit_procrustes(x, y, update=True)
    written_gamma = float(op.inner._gamma_eff()[0].detach())
    assert written_gamma == pytest.approx(float(report["gamma"][0]), rel=1e-12, abs=1e-12)

    op_q = spin.RealSpinChiralityOperator(cfg, representation="su2_quat4", dtype=torch.float64)
    op_q.fit_procrustes(x, y, update=True)
    written_q = float(op_q.inner._gamma_eff()[0].detach())
    expected_q = -math.log(max(scale_val, 1e-15))
    assert written_q == pytest.approx(expected_q, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# Item #66: propagator_torch uses O(G) basis probe instead of O(G^2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("quaternion", [True, False])
@pytest.mark.parametrize("splitting_order", [1, 2])
def test_item_066_propagator_torch_is_linear_in_groups_and_exact(
    quaternion: bool, splitting_order: int
) -> None:
    torch.manual_seed(66)
    G = 8
    cfg = spin.SpinChiralityConfig(
        dim=4 * G, dt=0.1, absorption=True, quaternion=quaternion, splitting_order=splitting_order
    )
    op = spin.SpinChiralityOperator(cfg, dtype=torch.complex128)
    with torch.no_grad():
        op.theta_L.uniform_(-0.7, 0.7)
        op.theta_R.uniform_(-0.7, 0.7)
        op.axis_L.normal_()
        op.axis_R.normal_()
        op.B.normal_()
        op.mu.uniform_(0.2, 1.5)
        op.mass.uniform_(-0.3, 0.3)
        op.gamma.uniform_(-2.0, 0.5)

    # Brute-force reference using (4G, 1, 4G) basis.
    x_ref = torch.zeros(4 * G, 1, 4 * G, dtype=torch.complex128)
    for k in range(4 * G):
        x_ref[k, 0, k] = 1.0
    y_ref = op(x_ref)
    M_ref = torch.stack(
        [y_ref[4 * g:4 * g + 4, 0, 4 * g:4 * g + 4].transpose(-1, -2) for g in range(G)]
    )

    seen_batches = []
    orig_forward = op.forward

    def spy_forward(x, overrides=None):
        seen_batches.append(x.shape[0])
        return orig_forward(x, overrides=overrides)

    op.forward = spy_forward  # type: ignore[method-assign]
    M_fast = spin.propagator_torch(op, dtype=torch.complex128)
    assert seen_batches == [4]
    torch.testing.assert_close(M_fast, M_ref, rtol=1e-13, atol=1e-13)

    M_fast.real.sum().backward()
    assert op.theta_L.grad is not None and torch.isfinite(op.theta_L.grad).all()


# ---------------------------------------------------------------------------
# Item #67: Coupling tensor handling (int scalar, 1-elem non-0D, non-scalar)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("analytic", [False, True])
def test_item_067_spin_coupling_tensor_handling(analytic: bool) -> None:
    cfg = spin.SpinChiralityConfig(dim=8, dt=0.1, absorption=False)
    op = spin.SpinChiralityOperator(cfg, dtype=torch.complex128)
    u = torch.randn(2, 4, 8, dtype=torch.complex128, requires_grad=True)

    # Integer scalar tensor through forward_sequence.
    c_int = torch.tensor(2, dtype=torch.int64)
    y_int = op.forward_sequence(u, coupling=c_int, analytic=analytic)
    y_int.real.sum().backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()

    # Direct SequenceFunction / AnalyticSequenceFunction call with raw int tensor.
    M = spin.propagator_torch(op, dtype=u.dtype).detach().requires_grad_(True)
    u2 = u.detach().clone().requires_grad_(True)
    fn = spin.AnalyticSequenceFunction if analytic else spin.SequenceFunction
    y_raw = fn.apply(u2, M, c_int)
    y_raw.real.sum().backward()
    assert u2.grad is not None and torch.isfinite(u2.grad).all()
    assert M.grad is not None and torch.isfinite(M.grad).all()

    # 1-element non-0D float tensors return matching gradient shape.
    for shape in ((1,), (1, 1)):
        c_box = torch.full(shape, 1.5, dtype=torch.float64, requires_grad=True)
        u3 = u.detach().clone().requires_grad_(True)
        y_box = op.forward_sequence(u3, coupling=c_box, analytic=analytic)
        y_box.real.sum().backward()
        assert c_box.grad is not None
        assert tuple(c_box.grad.shape) == shape
        assert torch.isfinite(c_box.grad).all()

    # Non-scalar tensor rejected.
    with pytest.raises(ValueError, match="scalar"):
        op.forward_sequence(u.detach(), coupling=torch.tensor([1.0, 2.0]), analytic=analytic)
    with pytest.raises(TypeError, match="bool"):
        op.forward_sequence(u.detach(), coupling=torch.tensor(True), analytic=analytic)


def test_item_067_analytic_rejects_complex_coupling() -> None:
    cfg = spin.SpinChiralityConfig(dim=8, dt=0.1, absorption=False)
    op = spin.SpinChiralityOperator(cfg, dtype=torch.complex128)
    u = torch.randn(2, 4, 8, dtype=torch.complex128)
    with pytest.raises(TypeError, match="real"):
        op.forward_sequence(u, coupling=torch.tensor(1.0 + 0.5j, dtype=torch.complex128), analytic=True)


# ---------------------------------------------------------------------------
# Item #72 (quantum_tidal and supermembrane only): Reject negative n_steps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_steps", [-1, -5, True, False])
def test_item_072_tidal_and_supermembrane_reject_invalid_n_steps(bad_steps) -> None:
    with pytest.raises(ValueError, match="n_steps"):
        tidal.SplitStepSchrodingerConfig(d_model=8, n_steps=bad_steps)
    with pytest.raises(ValueError, match="n_steps"):
        brane.SymplecticRelativisticBraneConfig(d_model=8, n_steps=bad_steps)

    t_blk = tidal.SplitStepSchrodingerTidalBlock(tidal.SplitStepSchrodingerConfig(d_model=8, n_steps=0))
    b_blk = brane.SymplecticRelativisticBraneBlock(brane.SymplecticRelativisticBraneConfig(d_model=8, n_steps=0))
    psi = torch.randn(1, 4, 4)
    ones4 = torch.ones(4)
    with pytest.raises(ValueError, match="n_steps"):
        tidal.strang_ssfm_propagate(
            psi, psi, psi, ones4, t_blk.omega, t_blk.harm_weights,
            t_blk.harm_phases, t_blk.tidal_freq, n_steps=bad_steps, dt_step=0.1, use_triton=False,
        )
    with pytest.raises(ValueError, match="n_steps"):
        brane.symplectic_brane_propagate(
            psi, psi, psi, ones4, ones4, ones4, ones4,
            b_blk.w_kk, b_blk.kappa_warp, b_blk.omega_kk,
            n_steps=bad_steps, dt_step=0.1, use_triton=False,
        )

    # Zero steps remains valid (identity evolution).
    pr_0, pi_0 = tidal.strang_ssfm_propagate(
        psi, psi, psi, ones4, t_blk.omega, t_blk.harm_weights,
        t_blk.harm_phases, t_blk.tidal_freq, n_steps=0, dt_step=0.1, use_triton=False,
    )
    torch.testing.assert_close(pr_0, psi)
    torch.testing.assert_close(pi_0, psi)
    ph_0, pp_0 = brane.symplectic_brane_propagate(
        psi, psi, psi, ones4, ones4, ones4, ones4,
        b_blk.w_kk, b_blk.kappa_warp, b_blk.omega_kk,
        n_steps=0, dt_step=0.1, use_triton=False,
    )
    torch.testing.assert_close(ph_0, psi)
    torch.testing.assert_close(pp_0, psi)
