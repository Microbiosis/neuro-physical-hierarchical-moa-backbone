"""Regression tests for blocking ATG audit fixes (A1, A2, A3, A4, A5, A11)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
AT_AUDIT_DIR = Path(__file__).resolve().parent
if str(AT_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AT_AUDIT_DIR))

import hybrid_moa_vl_operator_suite as ops
from hybrid_moa_vl_operator_suite.local_self_modifying_operators import (
    local_self_modifying_operators as lsm,
)
from hybrid_moa_vl_operator_suite.moa_triton_kernels import moa_triton_kernels as kernels
from hybrid_moa_vl_operator_suite.payload import payload_core as core
from hybrid_moa_vl_operator_suite.payload import viral_spatial as spatial
import labels as atg_labels


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def test_a1_simulator_tie_aware_hbm_accounting() -> None:
    x = np.eye(3)[None, :, None, :]
    scores = np.zeros((1, 1, 3))
    gamma = np.ones(3)
    scale = np.ones((3, 3))
    tie, report = kernels.TritonTileSimulator.simulate_persistent_norm_sparse_topk_megakernel(
        x, gamma, scale, scores, top_k=1, bytes_per_elem=8
    )
    active_io_bytes = int(x.nbytes + tie.nbytes)
    assert report.max_abs_diff_vs_ref < 1e-14
    assert report.triton_fused_hbm_bytes >= active_io_bytes


@pytest.mark.skipif(
    not (kernels.HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required for A1 persistent MoA backward check",
)
@pytest.mark.parametrize(
    ("dtype", "tol"),
    [
        (torch.float64, 1e-12),
        (torch.float32, 1e-5),
        (torch.float16, 1e-2),
        (torch.bfloat16, 2e-2),
    ],
)
@pytest.mark.parametrize("idx_pair", ([0, 1], [0, 0]))
def test_a1_moa_bwd_duplicate_topk_accumulates(
    dtype: torch.dtype, tol: float, idx_pair: list[int]
) -> None:
    p_np = np.array(
        [[[[1.0, 0.2, -0.3]], [[-0.4, 0.8, 0.5]], [[0.3, -0.7, 0.9]]]],
        dtype=np.float64,
    )
    g_np = np.array([1.1, 0.9, 1.3], dtype=np.float64)
    s_np = np.array([[0.7, 1.2, 0.8], [1.3, 0.6, 1.0], [0.9, 1.1, 0.5]], dtype=np.float64)
    p = torch.tensor(p_np, device="cuda", dtype=dtype)
    g = torch.tensor(g_np, device="cuda", dtype=dtype)
    s = torch.tensor(s_np, device="cuda", dtype=dtype)
    ids = torch.tensor([[idx_pair]], device="cuda", dtype=torch.int64)
    w = torch.tensor([[[0.25, 0.75]]], device="cuda", dtype=dtype)
    grad_out = torch.tensor([[[0.6, -0.4, 0.8]]], device="cuda", dtype=dtype)

    # fp64/fp32 reference computed in float64 for clean accuracy verification.
    p_ref = torch.tensor(p_np, device="cuda", dtype=torch.float64, requires_grad=True)
    g_ref = torch.tensor(g_np, device="cuda", dtype=torch.float64, requires_grad=True)
    s_ref = torch.tensor(s_np, device="cuda", dtype=torch.float64, requires_grad=True)
    w_ref = torch.tensor([[[0.25, 0.75]]], device="cuda", dtype=torch.float64, requires_grad=True)
    sel = p_ref[:, idx_pair, 0]
    norm = sel * (sel.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    y_ref = (norm * g_ref[None, None, :] * s_ref[idx_pair][None, :, :] * w_ref[:, 0, :, None]).sum(
        1, keepdim=True
    )
    dout_ref = grad_out.to(torch.float64)
    y_ref.backward(dout_ref)

    y_tri = kernels.launch_persistent_moa_megakernel_triton(p, g, s, ids, w)
    dp, dg, ds, dw = kernels._launch_persistent_moa_megakernel_bwd_triton(
        grad_out, p, g, s, ids, w
    )
    assert float((y_tri.double() - y_ref.detach()).abs().max()) < tol
    assert float((dp.double() - p_ref.grad).abs().max()) < tol
    assert float((dg.double() - g_ref.grad).abs().max()) < tol
    assert float((ds.double() - s_ref.grad).abs().max()) < tol
    assert float((dw.double() - w_ref.grad).abs().max()) < tol


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bias", (0.0, -2.0, 3.0, -math.inf))
def test_a2_generate_preserves_float_additive_mask_left_aligned(
    device: str, bias: float
) -> None:
    torch.manual_seed(20261223)
    model = ops.LLMHierarchyOperator(
        ops.LLMHierarchyConfig(
            dim=16, n_heads=4, n_kv_heads=2, ffn_dim=32, vocab_size=32, n_layers=2, use_triton=False
        )
    ).double().to(device).eval()
    ids = torch.arange(32, device=device).reshape(-1, 4)
    mask = torch.zeros_like(ids, dtype=torch.double)
    mask[:, 0] = bias

    ref = model(ids, attention_mask=mask)[0][:, -1].argmax(-1)
    gen = model.generate(ids, max_new_tokens=1, attention_mask=mask, greedy=True)[:, -1]
    assert torch.equal(gen, ref)


@pytest.mark.parametrize("device", _devices())
def test_a2_generate_preserves_float_bias_with_right_padding(device: str) -> None:
    torch.manual_seed(77)
    model = ops.LLMHierarchyOperator(
        ops.LLMHierarchyConfig(
            dim=16, n_heads=4, n_kv_heads=2, ffn_dim=32, vocab_size=32, n_layers=2, use_triton=False
        )
    ).double().to(device).eval()
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]], device=device)
    # 第一行末尾有效且带有限偏置；第二行为右填充且有效槽位带 +3.0 偏置。
    mask = torch.tensor([[0.0, -2.0, 3.0, 0.0], [3.0, -2.0, -math.inf, -math.inf]], dtype=torch.double, device=device)
    aligned_ids = torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]], device=device)
    aligned_mask = torch.tensor([[0.0, -2.0, 3.0, 0.0], [-math.inf, -math.inf, 3.0, -2.0]], dtype=torch.double, device=device)

    ref_logits, _ = model(aligned_ids, attention_mask=aligned_mask)
    ref_next = ref_logits[:, -1].argmax(-1)
    gen_out = model.generate(ids, max_new_tokens=3, attention_mask=mask, greedy=True)
    assert gen_out.shape == (2, 7)
    assert torch.equal(gen_out[:, 4], ref_next)
    assert torch.equal(
        gen_out[:, 4:],
        model.generate(aligned_ids, max_new_tokens=3, attention_mask=aligned_mask, greedy=True)[:, 4:],
    )


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("iters", (1, 2, 8))
def test_a3_implicit_fixedpoint_grad_matches_fd(device: str, iters: int) -> None:
    model = ops.ImplicitFixedPointRooflineBlock(
        ops.ImplicitFixedPointRooflineConfig(d_model=2, num_pairs=1, max_newton_iters=iters)
    ).double().to(device)
    x = torch.tensor([[[3.0, -2.0]]], dtype=torch.double, device=device, requires_grad=True)
    modes = [False, True] if (device == "cuda" and kernels.HAS_TRITON) else [False]
    h = 1e-6

    for fused in modes:
        def solve(v: torch.Tensor) -> torch.Tensor:
            return torch.cat(model.solve_equilibrium(v[..., :1], v[..., 1:], use_triton=fused), dim=-1)

        y = solve(x)
        params = [
            model.alpha_raw,
            model.gpp_raw,
            model.gpq_raw,
            model.gqp_raw,
            model.gqq_raw,
        ]
        grads = torch.autograd.grad(y[..., 0].sum(), [x, *params])
        with torch.no_grad():
            basis = h * torch.eye(2, dtype=x.dtype, device=device).view(2, 1, 2)
            fd_x = (solve(x + basis) - solve(x - basis))[:, 0, 0] / (2.0 * h)
            assert float((fd_x - grads[0].flatten()).abs().max()) < 1e-8

            for p, g in zip(params, grads[1:]):
                old = p.clone()
                p.copy_(old + h)
                yp = solve(x.detach())[..., 0].sum()
                p.copy_(old - h)
                ym = solve(x.detach())[..., 0].sum()
                p.copy_(old)
                fd_p = (yp - ym) / (2.0 * h)
                assert float((fd_p - g.sum()).abs().max()) < 1e-8


@pytest.mark.skipif(
    not (kernels.HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required for A3 fp32/fp16/bf16 check",
)
@pytest.mark.parametrize("iters", (1, 2, 8))
def test_a3_implicit_fixedpoint_fp32_matches_fd(iters: int) -> None:
    model = ops.ImplicitFixedPointRooflineBlock(
        ops.ImplicitFixedPointRooflineConfig(d_model=2, num_pairs=1, max_newton_iters=iters)
    ).float().to("cuda")
    x = torch.tensor([[[3.0, -2.0]]], dtype=torch.float32, device="cuda", requires_grad=True)
    y = torch.cat(model.solve_equilibrium(x[..., :1], x[..., 1:], use_triton=True), dim=-1)
    y_ref = torch.cat(model.solve_equilibrium(x[..., :1], x[..., 1:], use_triton=False), dim=-1)
    (g_tri,) = torch.autograd.grad(y[..., 0].sum(), x)
    (g_ref,) = torch.autograd.grad(y_ref[..., 0].sum(), x)
    assert torch.isfinite(y).all() and torch.isfinite(g_tri).all()
    assert float((g_tri - g_ref).abs().max()) < 1e-4


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("lam", (0.15, 0.0, -0.999, -1.0, -1.001))
def test_a4_local_oja_pole_guarded(device: str, lam: float) -> None:
    model = ops.LocalNonlinearSelfModifyingOp(
        ops.LocalSelfModConfig(d_model=2, num_local_groups=2, local_rank=1)
    ).double().to(device)
    with torch.no_grad():
        model.w_base.fill_(1.0)
        model.u_gen_weight.zero_()
        model.v_gen_weight.fill_(1.0)
        model.lambda_oja.fill_(lam)

    x = torch.ones((1, 1, 2), dtype=torch.float64, device=device, requires_grad=True)
    y, _, diag = model(x, return_state=True)
    gx, glam = torch.autograd.grad(y.sum(), (x, model.lambda_oja))
    assert bool(y.isfinite().all())
    assert bool(gx.isfinite().all())
    assert bool(glam.isfinite().all())
    if lam < 0.0:
        with torch.no_grad():
            model.lambda_oja.fill_(0.0)
        x0 = torch.ones((1, 1, 2), dtype=torch.float64, device=device, requires_grad=True)
        y0 = model(x0)[0]
        assert torch.allclose(y, y0, atol=1e-13, rtol=0.0)
        assert float(glam.abs().max()) == 0.0
        assert diag["mean_oja_homeostasis_scale"] == pytest.approx(1.0)


def test_a4_numpy_and_tile_simulator_match_clamped_oja() -> None:
    rng = np.random.default_rng(123)
    B, L, G, D_g, R = 1, 2, 2, 2, 1
    y_base = rng.normal(size=(B, L, G, D_g))
    u_basis = rng.normal(size=(B, L, G, D_g, R))
    z_proj = np.ones((B, L, G, R))
    eta = np.full((G, R), 0.5)
    lam_neg = np.array([-1.0, 0.15])
    lam_pos = np.array([0.0, 0.15])
    alpha = np.full((G, D_g), 0.4)

    out_neg, cache_neg = lsm.LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
        y_base, u_basis, z_proj, eta, lam_neg, alpha
    )
    out_pos, _ = lsm.LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
        y_base, u_basis, z_proj, eta, lam_pos, alpha
    )
    sim_neg, _ = lsm.simulate_triton_local_self_mod_kernel(
        y_base, u_basis, z_proj, eta, lam_neg, alpha
    )
    bwd_neg = lsm.LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_backward(
        np.ones_like(out_neg), cache_neg
    )
    np.testing.assert_allclose(out_neg, out_pos, atol=1e-14)
    np.testing.assert_allclose(sim_neg, out_pos, atol=1e-14)
    assert np.isfinite(out_neg).all()
    assert bwd_neg["d_lambda_oja"][0] == 0.0
    assert np.isfinite(bwd_neg["d_lambda_oja"][1])


@pytest.mark.parametrize("field", ("resource", "plasticity", "activation", "angle", "velocity"))
def test_a5_nbsc_state_batch_mismatch_rejected(field: str) -> None:
    model = ops.NBSCOperator().double()
    state = model.initial_state(2)
    drive = torch.zeros_like(state.voltage)
    load = torch.zeros_like(state.fiber_reference)

    term = getattr(state, field).clone().requires_grad_()
    next_state = model(state._replace(**{field: term}), drive, load).state
    (grad,) = torch.autograd.grad(getattr(next_state, field)[1].sum(), term)
    assert float(grad[0].abs().max()) == 0.0

    with pytest.raises(ValueError, match="emission-payload layout"):
        model(state._replace(**{field: term[:1]}), drive, load)


@pytest.mark.parametrize("hosts", (8, 12, 40))
def test_a11_viral_spatial_arbitrary_host_count(hosts: int) -> None:
    adj = core.ring(hosts, 1)
    world = spatial.simulate(adj, steps=20, mode="share")
    assert world["payload"].shape[0] == hosts
    assert world["guard"].shape == (hosts,)
    assert world["output"].shape[0] == hosts
    assert np.isfinite(world["payload"]).all()


@pytest.mark.parametrize("bad_mode", ("bogus_mode", "fanout", "SHARE"))
def test_a11_viral_spatial_rejects_unknown_mode(bad_mode: str) -> None:
    adj = core.ring(8, 1)
    with pytest.raises(ValueError, match="Unsupported mode"):
        spatial.simulate(adj, steps=1, mode=bad_mode)


def test_a11_viral_spatial_rejects_bad_adjacency() -> None:
    for bad in (np.zeros((4, 3)), np.zeros((4,)), np.zeros((0, 0))):
        with pytest.raises(ValueError, match="square 2D matrix"):
            spatial.initial_world(adjacency=bad)
    world = spatial.initial_world(adjacency=core.ring(8, 1))
    world["adjacency"] = core.ring(6, 1)
    with pytest.raises(ValueError, match="does not match payload host count"):
        spatial.step(world)


def test_atg_labels_core_invariants() -> None:
    three = atg_labels.three_sites()
    assert three["target"] == [8, 8, 8]
    assert three["unit_triangle_target"] == pytest.approx(4.5)
    mps = atg_labels.mps()
    assert mps["separated"]["ranks"] == [2, 4, 8, 16, 8, 4, 2]
    assert mps["adjacent"]["ranks"] == [2, 1, 2, 1, 2, 1, 2]


def test_a1_simulator_first_tie_mode_matches_topk_one() -> None:
    x = np.eye(3)[None, :, None, :]
    scores = np.zeros((1, 1, 3))
    gamma = np.ones(3)
    scale = np.ones((3, 3))
    out_first, _ = kernels.TritonTileSimulator.simulate_persistent_norm_sparse_topk_megakernel(
        x, gamma, scale, scores, top_k=1, bytes_per_elem=8, tie_mode="first"
    )
    assert out_first.flatten()[0] == pytest.approx(1.0 / math.sqrt(1.0 / 3.0 + 1e-6), rel=1e-6)
    assert float(np.max(np.abs(out_first.flatten()[1:]))) == 0.0
    with pytest.raises(ValueError, match="Unsupported tie_mode"):
        kernels.TritonTileSimulator.simulate_persistent_norm_sparse_topk_megakernel(
            x, gamma, scale, scores, top_k=1, tie_mode="invalid"
        )


def test_a4_config_rejects_negative_lambda_oja_init() -> None:
    with pytest.raises(ValueError, match="lambda_oja_init"):
        ops.LocalSelfModConfig(d_model=2, num_local_groups=2, local_rank=1, lambda_oja_init=-0.1)


def test_a6_common_subspace_congruence_invariance() -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        riemannian_msa_diagnostics as msa,
    )

    a = np.diag([1.0, 1.0, 1.0, 0.0])
    b = np.diag([1.0, 1.0, 0.0, 1.0])
    h = np.eye(4)
    h[0, 2] = 1.0
    d_orig, r_orig, mm_orig = msa.common_subspace_spectral_ratio_np(a, b)
    d_shear, r_shear, mm_shear = msa.common_subspace_spectral_ratio_np(h @ a @ h.T, h @ b @ h.T)
    assert d_orig == pytest.approx(0.0, abs=1e-12)
    assert d_shear == pytest.approx(0.0, abs=1e-12)
    assert (r_orig, mm_orig) == (2, 0)
    assert (r_shear, mm_shear) == (2, 0)


def test_a7_a8_b3_full_polytope_and_symmetry_breaking_inits() -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        compositional_synergy_operator as comp,
        cross_modal_semigroup as cm,
        schrodinger_wpdu_operators as wp,
        snn_lnn_hybrid_operator as snn,
    )

    mixer = comp.MultiscaleBirkhoffButterflyMixer(8).double()
    eye = torch.eye(8, dtype=torch.float64)
    psi = torch.complex(eye, eye)
    out = mixer(torch.complex(eye, torch.zeros_like(eye))).real.detach().numpy()
    assert int(np.linalg.matrix_rank(out)) == 8

    def readout(logits: torch.Tensor) -> torch.Tensor:
        return torch.view_as_real(torch.func.functional_call(mixer, {"b3_logits": logits}, (psi,)))

    jac = torch.autograd.functional.jacobian(readout, mixer.b3_logits).reshape(-1, 6)
    svals = torch.linalg.svdvals(jac)
    # B_3 凸多胞体固有维数为 (3-1)^2 = 4，修复前仅 1/6。
    assert int((svals > 1e-10).sum().item()) == 4

    cell = snn.SNNLNNHybridBlock(snn.SNNLNNHybridConfig(embed_dim=8)).double()
    liq = cell._butterfly_mix(eye, cell.butterfly_logits.sigmoid()).detach().numpy()
    assert int(np.linalg.matrix_rank(liq)) == 8

    cm_layer = cm.CrossModalSemigroupLayer(cm.CrossModalSemigroupConfig(8, lindblad_gamma=0)).double()
    assert float(cm_layer.mix_logit.item()) == pytest.approx(math.log(3.0))

    x = torch.randn((2, 8, 8), dtype=torch.float64)
    dy = torch.randn_like(x)
    for layer in (
        wp.WPDUOperator(wp.WPDUConfig(d_model=8)).double().eval(),
        wp.SchrodingerWPDUBlock(wp.SchrodingerWPDUConfig(d_model=8)).double().eval(),
    ):
        g_static, g_dyn = torch.autograd.grad(
            (layer(x).y * dy).sum(), (layer.m_static, layer.m_dyn_proj.weight)
        )
        assert float(g_static.norm()) > 1e-3
        assert float(g_dyn.norm()) > 1e-3


def test_a9_explicit_2d_grid_shape() -> None:
    for mod in (
        ops.ReactionDiffusionField2DModule(d_model=4).double(),
        ops.CrankNicolsonIMEX2DModule(d_model=4).double(),
        ops.AdaptiveCrankNicolsonIMEX2DModule(d_model=4).double(),
    ):
        x = torch.randn((1, 12, 4), dtype=torch.float64, requires_grad=True)
        y_26 = mod(x, grid_shape=(2, 6))
        y_34 = mod(x, grid_shape=(3, 4))
        assert float((y_26.detach() - y_34.detach()).abs().max()) > 1e-6
        y_26.sum().backward()
        assert x.grad is not None and bool(x.grad.isfinite().all())
        with pytest.raises(ValueError, match="grid_shape"):
            mod(x, grid_shape=(5, 3))


def test_a10_a12_a13_a14_a16_validations_and_dream_forward() -> None:
    from hybrid_moa_vl_operator_suite.payload import (
        payload_survival as ps,
        viral_ecology as ve,
        viral_lineage as vl,
        viral_operator as vo,
        viral_recombination as vr,
    )
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        cross_modal_semigroup as cm,
    )
    from tests.physics_checks.spin_chirality import fock, ks_mps

    # A10
    with pytest.raises(ValueError):
        core.saturate(-0.5, 0.5)
    with pytest.raises(ValueError):
        core.shannon([-1.0, 2.0])
    with pytest.raises(ValueError):
        core.bisect(lambda v: v, 1.0, 0.0, 0.5)
    adj_rand = core.random_graph(16, mean_degree=4, seed=0)
    deg = adj_rand.sum(axis=1)
    assert float(deg.min()) >= 1.0

    # A12
    op = vo.ViralHostOperator()
    st = op.initial_state(2)
    with pytest.raises(ValueError, match="dt must be"):
        op.forward(st, dt=-0.5)
    with pytest.raises(ValueError, match="dt must be"):
        op.simulate(st, steps=2, dt=-0.5)
    with pytest.raises(ValueError, match="final_payload"):
        ve.composition(np.array([-1.0, 2.0, 0.0]))
    lw = vl.initial_world()
    with pytest.raises(ValueError, match="mutate must be a bool"):
        vl.step(lw, mutate=-0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alleles last dimension"):
        vr.traits(np.zeros(4))
    with pytest.raises(ValueError, match="chunk size"):
        ps.chunk(["a b c"], size=0)
    with pytest.raises(ValueError, match="chunk stride"):
        ps.chunk(["a b c"], size=2, stride=-1)

    # A13
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        cm.adapt_discrete_event_to_info_state_np(np.array([-0.5, 1.5]), np.eye(2))

    # A14
    with pytest.raises(ValueError, match="Pauli exclusion"):
        fock.occupancy_state(4, [1, 1])
    with pytest.raises(ValueError, match="identically zero"):
        ks_mps.xi_from_corr(np.zeros(8), 8)

    # A16
    ws = ops.WakeSleepConsolidationOp(
        ops.WakeSleepCLSConfig(d_in=4, d_out=4, d_neo=8, d_dg=8, n_dream_anchors=2, n_ca3_slots=2)
    )
    x_d = torch.randn(3, 4)
    rec, mu, logvar = ws.dream_gen(x_d)
    assert rec.shape == x_d.shape and mu.shape == logvar.shape


def test_a8_continuous_cross_modal_semigroup_law() -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        cross_modal_semigroup as cm,
    )

    with pytest.raises(ValueError, match="mix_mode"):
        cm.CrossModalSemigroupConfig(shared_dim=4, mix_mode="invalid")  # type: ignore[arg-type]

    d = 8
    layer = cm.CrossModalSemigroupLayer(
        cm.CrossModalSemigroupConfig(d, lindblad_gamma=0.0, mix_mode="continuous")
    ).double()
    eye = torch.eye(2 * d, dtype=torch.float64)

    def step(x: torch.Tensor, dt: float) -> torch.Tensor:
        return torch.cat(layer(x[:, :d], x[:, d:], dt=dt), dim=-1)

    a0 = step(eye, 0.0)
    assert float((a0.detach() - eye).abs().max()) < 1e-15
    assert float((step(step(eye, 0.25), 0.5).detach() - step(eye, 0.75).detach()).abs().max()) < 1e-15
    assert int(torch.linalg.matrix_rank(step(eye, 0.25).detach()).item()) == 2 * d


def test_a9_hybrid_interleaved_causality_contract_flags() -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        hybrid_interleaved_operator as inter,
    )

    layer = inter.HybridInterleavedBlock(
        inter.HybridInterleavedConfig(embed_dim=4, block_size=4, top_k=2)
    )
    assert layer.is_block_causal is True
    assert layer.is_intra_block_causal is False


def test_a15_three_dbi_standalone_mirrors_stay_identical() -> None:
    from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import (
        adaptive_checkpointed_adjoint_megakernels as ac,
    )
    from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import (
        high_order_pde_ode_megakernels as ho,
    )
    from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import (
        physical_wave_dynamics_operators as pw,
    )

    rng = np.random.default_rng(20261223)
    x = rng.normal(size=(2, 8, 8))
    dy = rng.normal(size=(2, 8, 8))
    ops_dbi = (
        pw.DBIGaugeMembraneDampingOp(d_model=8, seed=404),
        ho.DBIRelativisticVerletGaugeOp(d_model=8, seed=404),
        ac.AdaptiveDBIGaugeMembraneOp(d_model=8, seed=404),
    )
    for cls in (
        pw.DBIGaugeMembraneDampingOp,
        ho.DBIRelativisticVerletGaugeOp,
        ac.AdaptiveDBIGaugeMembraneOp,
    ):
        with pytest.raises(ValueError, match="even"):
            cls(d_model=5)

    for op in ops_dbi:
        with pytest.raises(RuntimeError, match="forward"):
            op.backward(dy)

    ref_y, ref_ctx = ops_dbi[0].forward_with_context(x)
    ref_dx, ref_g = ops_dbi[0].backward(dy, ctx=ref_ctx)
    for op in ops_dbi[1:]:
        y, ctx = op.forward_with_context(x)
        dx, g = op.backward(dy, ctx=ctx)
        assert float(np.max(np.abs(y - ref_y))) == 0.0
        assert float(np.max(np.abs(dx - ref_dx))) == 0.0
        assert g.keys() == ref_g.keys()
        for k in ref_g:
            assert float(np.max(np.abs(g[k] - ref_g[k]))) == 0.0
