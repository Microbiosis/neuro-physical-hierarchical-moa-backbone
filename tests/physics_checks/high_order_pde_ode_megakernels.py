#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels.high_order_pde_ode_megakernels."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.high_order_pde_ode_megakernels import high_order_pde_ode_megakernels as _op

_OWN_NAMES = set(['_bind_operator', '_central_finite_diff', '_op', '_rel_error', 'run_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def _rel_error(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.max(np.abs(a - b))
    denom = np.maximum(np.max(np.abs(a)) + np.max(np.abs(b)), 1e-12)
    return float(diff / denom)


def _central_finite_diff(
    loss_fn: Callable[[], float],
    param: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    grad_num = np.zeros_like(param, dtype=np.float64)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig_val = float(param[idx])
        param[idx] = orig_val + eps
        loss_plus = loss_fn()
        param[idx] = orig_val - eps
        loss_minus = loss_fn()
        param[idx] = orig_val
        grad_num[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        it.iternext()
    return grad_num


def run_verification_suite() -> Dict[str, Any]:
    print("=" * 88)
    print("  High-Order PDE/ODE Physical Megakernels (Störmer-Verlet / Crank-Nicolson / RK2)")
    print("=" * 88)

    rng = np.random.default_rng(20261108)
    B, L, D = 2, 16, 8
    x_input = rng.normal(0.15, 0.85, size=(B, L, D)).astype(np.float64)
    dy_upstream = rng.normal(0.20, 0.75, size=(B, L, D)).astype(np.float64)

    op_verlet = StormerVerletSymplecticMegakernelOp(D, seed=101)
    op_cn = CrankNicolsonIMEX2DMegakernelOp(D, seed=202)
    op_rk2 = RungeKuttaMidpointZPEWaveOp(D, seed=303)
    op_dbi = DBIRelativisticVerletGaugeOp(D, seed=404)

    # 1. Forward Bit-Level Equivalence
    y_v_vec = op_verlet.forward(x_input)
    y_v_sram = stormer_verlet_sram_tiled_numpy(
        x_input, op_verlet.omega_raw, op_verlet.gamma_raw, op_verlet.dt_raw, op_verlet.lam_raw, op_verlet.kappa_raw
    )
    err_v = float(np.max(np.abs(y_v_vec - y_v_sram)))

    y_cn_vec = op_cn.forward(x_input)
    y_cn_sram = crank_nicolson_imex_2d_sram_tiled_numpy(
        x_input, op_cn.du_raw, op_cn.dv_raw, op_cn.dt_raw, op_cn.mu_imp_raw, op_cn.eps_raw, op_cn.b_raw, op_cn.kappa_raw
    )
    err_cn = float(np.max(np.abs(y_cn_vec - y_cn_sram)))

    y_rk2_vec = op_rk2.forward(x_input)
    y_rk2_sram = rk2_midpoint_zpe_wave_sram_tiled_numpy(
        x_input, op_rk2.omega_raw, op_rk2.m_gap_raw, op_rk2.alpha_raw, op_rk2.h_rk_raw
    )
    err_rk2 = float(np.max(np.abs(y_rk2_vec - y_rk2_sram)))

    y_dbi_vec = op_dbi.forward(x_input)
    y_dbi_sram = dbi_gauge_membrane_sram_tiled_numpy(
        x_input, op_dbi.tau_raw, op_dbi.beta_raw, op_dbi.chi_raw, op_dbi.mu_mem, op_dbi.a_gauge
    )
    err_dbi = float(np.max(np.abs(y_dbi_vec - y_dbi_sram)))

    print("\n[1] Forward Bit-Level Equivalence (Vectorized Analytical vs SRAM Megakernel < 1e-14):")
    print(f"    - StormerVerletSymplecticMegakernelOp   Max Abs Error = {err_v:.3e}")
    print(f"    - CrankNicolsonIMEX2DMegakernelOp       Max Abs Error = {err_cn:.3e}")
    print(f"    - RungeKuttaMidpointZPEWaveOp           Max Abs Error = {err_rk2:.3e}")
    print(f"    - DBIRelativisticVerletGaugeOp          Max Abs Error = {err_dbi:.3e}")
    assert max(err_v, err_cn, err_rk2, err_dbi) < 1e-14

    # 2. Analytical Adjoint/Backward vs Central Finite Difference (< 1e-8)
    print("\n[2] High-Order Discrete Adjoint / Analytical Backward Gradcheck (eps=1e-6, < 1e-8):")
    ops_list = [
        ("StormerVerletSymplecticMegakernelOp", op_verlet),
        ("CrankNicolsonIMEX2DMegakernelOp", op_cn),
        ("RungeKuttaMidpointZPEWaveOp", op_rk2),
        ("DBIRelativisticVerletGaugeOp", op_dbi),
    ]
    max_grad_err = 0.0
    for name, op in ops_list:
        _ = op.forward(x_input)
        dx_ana, p_grads = op.backward(dy_upstream)
        dx_num = _central_finite_diff(lambda: float(np.sum(op.forward(x_input) * dy_upstream)), x_input)
        rel_dx = _rel_error(dx_ana, dx_num)
        max_grad_err = max(max_grad_err, rel_dx)
        p_strs = []
        for k, arr in op.parameters().items():
            dp_num = _central_finite_diff(lambda: float(np.sum(op.forward(x_input) * dy_upstream)), arr)
            rel_dp = _rel_error(p_grads[k], dp_num)
            max_grad_err = max(max_grad_err, rel_dp)
            p_strs.append(f"{k}:{rel_dp:.2e}")
        print(f"    - {name:38s} | dX RelErr = {rel_dx:.2e} | Params: {', '.join(p_strs)}")
        assert max_grad_err < 1e-8

    # 3. 5-Dimensional Independence Audit
    print("\n[3] 5-Dimensional Formal Operator Independence Audit (五维正交独立性审计):")
    with open(_op.__file__, "r", encoding="utf-8") as f_src:
        tree = ast.parse(f_src.read())
    allowed = {"__future__", "ast", "collections", "math", "dataclasses", "typing", "numpy", "torch", "triton"}
    sib = [
        n.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for n in node.names
        if n.name.split(".")[0] not in allowed
    ]
    print(f"    - Dim 1 (Zero Sibling Dependency):      {len(sib)} sibling imports (PASS)")
    assert len(sib) == 0

    fwd_mat = np.column_stack([op.forward(x_input).reshape(-1) for _, op in ops_list])
    fwd_rank = int(np.linalg.matrix_rank(fwd_mat))
    svals = np.linalg.svd(fwd_mat / np.linalg.norm(fwd_mat, axis=0, keepdims=True), compute_uv=False)
    sigma_min = float(np.min(svals))
    print(f"    - Dim 2 (Forward Subspace Full Rank):   Rank = {fwd_rank}/4, sigma_min = {sigma_min:.4f} > 0 (PASS)")
    assert fwd_rank == 4 and sigma_min > 0.05

    bwd_mat = np.column_stack([op.backward(dy_upstream)[0].reshape(-1) for _, op in ops_list])
    bwd_rank = int(np.linalg.matrix_rank(bwd_mat))
    corr = np.corrcoef(bwd_mat - bwd_mat.mean(axis=0, keepdims=True), rowvar=False)
    max_vif = float(np.max(np.diag(np.linalg.inv(corr))))
    print(f"    - Dim 3 (Backward Jacobian & VIF):      Rank = {bwd_rank}/4, Max VIF = {max_vif:.4f} < 2.0 (PASS)")
    assert bwd_rank == 4 and max_vif < 2.0

    ordered_ops = [op for _, op in ops_list]
    base_outs = [op.forward(x_input).copy() for op in ordered_ops]
    sens = np.zeros((4, 4), dtype=np.float64)
    for j, op_j in enumerate(ordered_ops):
        for p_arr in op_j.parameters().values():
            orig = p_arr.copy()
            p_arr += 0.5
            for i, op_i in enumerate(ordered_ops):
                rel_c = float(np.linalg.norm(op_i.forward(x_input) - base_outs[i]) / np.linalg.norm(base_outs[i]))
                sens[i, j] = max(sens[i, j], rel_c)
            p_arr[:] = orig
        _ = op_j.forward(x_input)
    max_off = float(np.max(sens - np.diag(np.diag(sens))))
    min_diag = float(np.min(np.diag(sens)))
    print(f"    - Dim 4 (4x4 Parameter Sensitivity):    Max Off-Diag = {max_off:.2e}, Min Diag Self-Sens = {min_diag:.4f} > 0.08 (PASS)")
    assert max_off == 0.0 and min_diag > 0.08

    uni = UnifiedHighOrderPhysicsMegakernelLayer(d_model=D)
    y_tot, _ = uni.forward(x_input)
    y_vec = (y_tot - x_input).reshape(-1)
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    w_f, _, _, _ = np.linalg.lstsq(fwd_mat, y_vec, rcond=None)
    r2_full = 1.0 - float(np.sum((y_vec - fwd_mat @ w_f) ** 2)) / ss_tot
    dr2_list = []
    short_names = ["StormerVerlet", "CrankNicolson2D", "RK2MidpointZPE", "DBIVerletGauge"]
    for idx, sname in enumerate(short_names):
        cols = [c for c in range(4) if c != idx]
        w_s, _, _, _ = np.linalg.lstsq(fwd_mat[:, cols], y_vec, rcond=None)
        r2_s = 1.0 - float(np.sum((y_vec - fwd_mat[:, cols] @ w_s) ** 2)) / ss_tot
        dr2_list.append((sname, float(r2_full - r2_s)))
    print(
        f"    - Dim 5 (LOOO Cross-Validation):        Full R2 = {r2_full:.6f} > 0.999 | "
        + ", ".join(f"-{k}: dR2=+{v:.4f}" for k, v in dr2_list)
        + " (PASS)"
    )
    assert r2_full > 0.999 and min(v for _, v in dr2_list) > 0.02

    # 4. Roofline & HBM Bandwidth Savings Benchmark
    rf = analyze_roofline_and_hbm_savings(B=16, L=1024, D=512)
    print("\n[4] Roofline & HBM Traffic Benchmark (B=16, L=1024, D=512, FP32):")
    print("    [MODEL-DERIVED — not wall-clock measured. Launch counts are exact (counted from the")
    print("     unrolled step graph); HBM traffic and all speedup figures come from the analytic")
    print("     roofline model, not from timed kernels on the named hardware.]")
    print(
        f"    - Kernel Launches: Eager = {rf['launch_count_eager']} launches -> "
        f"Fused Megakernel = {rf['launch_count_fused']} launches"
    )
    print(
        f"    - HBM Traffic:     Eager = {rf['hbm_mb_eager']:.1f} MB -> "
        f"Fused Megakernel = {rf['hbm_mb_fused']:.1f} MB (-{rf['hbm_reduction_pct']:.1f}% HBM Bandwidth Saved)"
    )
    print(
        f"    - Arithmetic Int.: Eager = {rf['ai_eager']:.2f} FLOPs/Byte -> "
        f"Fused Megakernel = {rf['ai_fused']:.2f} FLOPs/Byte ({rf['ai_fused']/rf['ai_eager']:.2f}x Boost)"
    )
    for r in rf["rows"]:
        print(
            f"    - {r['hardware']:28s} | Ridge={r['ridge_ai']:5.1f} FLOP/B | "
            f"Eager={r['eager_ms']:7.2f} ms | Fused={r['fused_ms']:5.2f} ms | Speedup={r['speedup']:5.1f}x"
        )

    # 5. Live CUDA Triton 8-Kernel Parity vs Analytical NumPy
    if HAS_TORCH and HAS_TRITON and torch.cuda.is_available():
        print("\n[5] Live CUDA Triton 8-Kernel Parity vs Analytical NumPy (fp64 < 1e-13):")
        for name, op in ops_list:
            y_np = op.forward(x_input)
            dx_np, pg_np = op.backward(dy_upstream)
            mod_gpu = op.to_torch(device="cuda", dtype=torch.float64)
            x_gpu = torch.tensor(x_input, device="cuda", dtype=torch.float64, requires_grad=True)
            dy_gpu = torch.tensor(dy_upstream, device="cuda", dtype=torch.float64)
            y_gpu = mod_gpu(x_gpu)
            y_gpu.backward(dy_gpu)
            fe = float(np.max(np.abs(y_np - y_gpu.detach().cpu().numpy())))
            xe = float(np.max(np.abs(dx_np - x_gpu.grad.detach().cpu().numpy())))
            pe = max(
                float(np.max(np.abs(pg_np[k] - getattr(mod_gpu, k).grad.detach().cpu().numpy())))
                for k in pg_np
            )
            print(f"    - {name:38s} | Fwd={fe:.2e} | dX={xe:.2e} | dParam={pe:.2e}  [PASS]")
            assert max(fe, xe, pe) < 1e-13

        y_u_np, _ = uni.forward(x_input)
        dx_u_np, _ = uni.backward(dy_upstream)
        uni_gpu = uni.to_torch(device="cuda", dtype=torch.float64)
        xu_gpu = torch.tensor(x_input, device="cuda", dtype=torch.float64, requires_grad=True)
        yu_gpu, _ = uni_gpu(xu_gpu)
        yu_gpu.backward(torch.tensor(dy_upstream, device="cuda", dtype=torch.float64))
        ufe = float(np.max(np.abs(y_u_np - yu_gpu.detach().cpu().numpy())))
        uxe = float(np.max(np.abs(dx_u_np - xu_gpu.grad.detach().cpu().numpy())))
        print(f"    - {'UnifiedHighOrderPhysicsModule':38s} | Fwd={ufe:.2e} | dX={uxe:.2e}  [PASS]")
        assert max(ufe, uxe) < 1e-13

    print("=" * 88)
    print("  ALL HIGH-ORDER MEGAKERNEL AUDITS & ROOFLINE BENCHMARKS PASSED.")
    print("=" * 88)
    return rf


if __name__ == "__main__":
    run_verification_suite()
