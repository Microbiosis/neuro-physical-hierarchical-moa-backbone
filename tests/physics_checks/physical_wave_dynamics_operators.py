#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators.physical_wave_dynamics_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.physical_wave_dynamics_operators import physical_wave_dynamics_operators as _op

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
    print("=" * 84)
    print("  Physical Field & Wave Dynamics Hardcore Operators — Verification & Audit Suite")
    print("=" * 84)

    rng = np.random.default_rng(20261108)
    B, L, D = 2, 16, 8  # L=16 -> 4x4 2D spatial lattice, D=8 -> 4 paired channels
    x_input = rng.normal(0.15, 0.85, size=(B, L, D)).astype(np.float64)
    dy_upstream = rng.normal(0.20, 0.75, size=(B, L, D)).astype(np.float64)

    op_zpe = SchwingerZPEWavePacketOp(D, seed=101)
    op_ham = SymplecticDampedHarmonicHamiltonianOp(D, seed=202)
    op_rd = ReactionDiffusionField2DOp(D, seed=303)
    op_dbi = DBIGaugeMembraneDampingOp(D, seed=404)

    # --------------------------------------------------------------------------
    # Test 1: Bit-Level Forward Equivalence (Vectorized Analytical vs SRAM-Tiled Kernel)
    # --------------------------------------------------------------------------
    y_zpe_vec = op_zpe.forward(x_input)
    y_zpe_sram = schwinger_zpe_wave_sram_tiled_numpy(
        x_input, op_zpe.omega_raw, op_zpe.m_gap_raw, op_zpe.alpha_disp_raw, block_d=4
    )
    err_zpe_fwd = float(np.max(np.abs(y_zpe_vec - y_zpe_sram)))

    y_ham_vec = op_ham.forward(x_input)
    y_ham_sram = symplectic_damped_harmonic_sram_tiled_numpy(
        x_input, op_ham.omega_raw, op_ham.gamma_raw, op_ham.dt_raw, op_ham.kappa_raw, block_dh=2
    )
    err_ham_fwd = float(np.max(np.abs(y_ham_vec - y_ham_sram)))

    y_rd_vec = op_rd.forward(x_input)
    y_rd_sram = reaction_diffusion_2d_sram_tiled_numpy(
        x_input, op_rd.du_raw, op_rd.dv_raw, op_rd.dt_raw, op_rd.eps_raw, op_rd.b_raw, op_rd.kappa_raw, block_dr=2
    )
    err_rd_fwd = float(np.max(np.abs(y_rd_vec - y_rd_sram)))

    y_dbi_vec = op_dbi.forward(x_input)
    y_dbi_sram = dbi_gauge_membrane_sram_tiled_numpy(
        x_input, op_dbi.tau_raw, op_dbi.beta_raw, op_dbi.chi_raw, op_dbi.mu_mem, op_dbi.a_gauge, block_dg=2
    )
    err_dbi_fwd = float(np.max(np.abs(y_dbi_vec - y_dbi_sram)))

    print("\n[1] Forward Bit-Level Equivalence (Vectorized Analytical vs SRAM-Tiled Kernel < 1e-14):")
    print(f"    - SchwingerZPEWavePacketOp              Max Abs Error = {err_zpe_fwd:.3e}")
    print(f"    - SymplecticDampedHarmonicHamiltonianOp Max Abs Error = {err_ham_fwd:.3e}")
    print(f"    - ReactionDiffusionField2DOp            Max Abs Error = {err_rd_fwd:.3e}")
    print(f"    - DBIGaugeMembraneDampingOp             Max Abs Error = {err_dbi_fwd:.3e}")
    assert max(err_zpe_fwd, err_ham_fwd, err_rd_fwd, err_dbi_fwd) < 1e-14

    # --------------------------------------------------------------------------
    # Test 2: Analytical Adjoint/Backward vs Central Finite Difference (< 1e-8)
    # --------------------------------------------------------------------------
    print("\n[2] Analytical Adjoint/Custom Backward Gradcheck vs Central Finite Diff (eps=1e-6, < 1e-8):")
    operators_list = [
        ("SchwingerZPEWavePacketOp", op_zpe),
        ("SymplecticDampedHarmonicHamiltonianOp", op_ham),
        ("ReactionDiffusionField2DOp", op_rd),
        ("DBIGaugeMembraneDampingOp", op_dbi),
    ]
    max_grad_rel_err = 0.0
    for op_name, op_inst in operators_list:
        _ = op_inst.forward(x_input)
        dx_ana, param_grads_ana = op_inst.backward(dy_upstream)

        dx_num = _central_finite_diff(
            lambda: float(np.sum(op_inst.forward(x_input) * dy_upstream)), x_input
        )
        rel_dx = _rel_error(dx_ana, dx_num)
        max_grad_rel_err = max(max_grad_rel_err, rel_dx)

        param_err_strs = []
        for p_name, p_arr in op_inst.parameters().items():
            dp_num = _central_finite_diff(
                lambda: float(np.sum(op_inst.forward(x_input) * dy_upstream)), p_arr
            )
            rel_dp = _rel_error(param_grads_ana[p_name], dp_num)
            max_grad_rel_err = max(max_grad_rel_err, rel_dp)
            param_err_strs.append(f"{p_name}:{rel_dp:.2e}")

        print(f"    - {op_name:38s} | dX RelErr = {rel_dx:.2e} | Params: {', '.join(param_err_strs)}")
        assert max_grad_rel_err < 1e-8

    unified_layer = UnifiedPhysicalWaveDynamicsLayer(PhysicalWaveDynamicsConfig(d_model=D))
    _, _ = unified_layer.forward(x_input)
    dx_uni_ana, uni_grads_ana = unified_layer.backward(dy_upstream)
    dx_uni_num = _central_finite_diff(
        lambda: float(np.sum(unified_layer.forward(x_input)[0] * dy_upstream)), x_input
    )
    rel_dx_uni = _rel_error(dx_uni_ana, dx_uni_num)
    print(f"    - {'UnifiedPhysicalWaveDynamicsLayer':38s} | dX RelErr = {rel_dx_uni:.2e}")
    assert rel_dx_uni < 1e-8

    # --------------------------------------------------------------------------
    # Test 3: 5-Dimensional Formal Operator Independence Audit
    # --------------------------------------------------------------------------
    print("\n[3] 5-Dimensional Formal Operator Independence Audit (五维正交独立性审计):")

    # Dimension 1: Zero Sibling Imports
    with open(_op.__file__, "r", encoding="utf-8") as f_src:
        tree = ast.parse(f_src.read())
    std_and_allowed = {"__future__", "ast", "collections", "math", "sys", "dataclasses", "typing", "numpy", "torch", "triton"}
    sibling_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                root_mod = n.name.split(".")[0]
                if root_mod not in std_and_allowed:
                    sibling_imports.append(root_mod)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod not in std_and_allowed:
                sibling_imports.append(root_mod)
    print(f"    - Dim 1 (Zero Sibling Dependency):      {len(sibling_imports)} sibling imports (PASS)")
    assert len(sibling_imports) == 0

    # Dimension 2: Forward Output Subspace Full Rank
    fwd_matrix = np.column_stack([
        op_zpe.forward(x_input).reshape(-1),
        op_ham.forward(x_input).reshape(-1),
        op_rd.forward(x_input).reshape(-1),
        op_dbi.forward(x_input).reshape(-1),
    ])
    fwd_rank = int(np.linalg.matrix_rank(fwd_matrix))
    fwd_svals = np.linalg.svd(fwd_matrix / np.linalg.norm(fwd_matrix, axis=0, keepdims=True), compute_uv=False)
    sigma_min_fwd = float(np.min(fwd_svals))
    print(f"    - Dim 2 (Forward Subspace Full Rank):   Rank = {fwd_rank}/4, sigma_min = {sigma_min_fwd:.4f} > 0 (PASS)")
    assert fwd_rank == 4 and sigma_min_fwd > 0.05

    # Dimension 3: Backward Input Jacobian Full Rank & Max VIF < 2.0
    dx_zpe_vec, _ = op_zpe.backward(dy_upstream)
    dx_ham_vec, _ = op_ham.backward(dy_upstream)
    dx_rd_vec, _ = op_rd.backward(dy_upstream)
    dx_dbi_vec, _ = op_dbi.backward(dy_upstream)

    bwd_matrix = np.column_stack([
        dx_zpe_vec.reshape(-1),
        dx_ham_vec.reshape(-1),
        dx_rd_vec.reshape(-1),
        dx_dbi_vec.reshape(-1),
    ])
    bwd_rank = int(np.linalg.matrix_rank(bwd_matrix))
    bwd_centered = bwd_matrix - np.mean(bwd_matrix, axis=0, keepdims=True)
    corr_bwd = np.corrcoef(bwd_centered, rowvar=False)
    vifs = np.diag(np.linalg.inv(corr_bwd))
    max_vif = float(np.max(vifs))
    print(f"    - Dim 3 (Backward Jacobian & VIF):      Rank = {bwd_rank}/4, Max VIF = {max_vif:.4f} < 2.0 (PASS)")
    assert bwd_rank == 4 and max_vif < 2.0

    # Dimension 4: 4x4 Parameter Cross-Sensitivity Strictly Diagonalized
    ops_ordered = [op_zpe, op_ham, op_rd, op_dbi]
    base_outputs = [op.forward(x_input).copy() for op in ops_ordered]
    sens_matrix = np.zeros((4, 4), dtype=np.float64)
    delta_perturb = 0.5
    for j, op_j in enumerate(ops_ordered):
        for p_arr in op_j.parameters().values():
            orig_p = p_arr.copy()
            p_arr += delta_perturb
            for i, op_i in enumerate(ops_ordered):
                new_out_i = op_i.forward(x_input)
                rel_change = float(np.linalg.norm(new_out_i - base_outputs[i]) / np.linalg.norm(base_outputs[i]))
                sens_matrix[i, j] = max(sens_matrix[i, j], rel_change)
            p_arr[:] = orig_p
        _ = op_j.forward(x_input)

    max_off_diag = float(np.max(sens_matrix - np.diag(np.diag(sens_matrix))))
    min_diag_self = float(np.min(np.diag(sens_matrix)))
    print(
        f"    - Dim 4 (4x4 Parameter Sensitivity):    Max Off-Diag = {max_off_diag:.2e}, "
        f"Min Diag Self-Sens = {min_diag_self:.4f} > 0.08 (PASS)"
    )
    assert max_off_diag == 0.0 and min_diag_self > 0.08

    # Dimension 5: Leave-One-Operator-Out Cross-Validation (LOOO CV)
    y_target, stage_dict = unified_layer.forward(x_input)
    y_target_vec = (y_target - x_input).reshape(-1)
    ss_tot = float(np.sum((y_target_vec - np.mean(y_target_vec)) ** 2))

    X_design = fwd_matrix
    w_full, _, _, _ = np.linalg.lstsq(X_design, y_target_vec, rcond=None)
    ss_res_full = float(np.sum((y_target_vec - X_design @ w_full) ** 2))
    r2_full = 1.0 - ss_res_full / ss_tot

    delta_r2_map = {}
    op_short_names = ["SchwingerZPE", "SymplecticHarmonic", "ReactionDiffusion2D", "DBIGaugeMembrane"]
    for drop_idx, short_name in enumerate(op_short_names):
        keep_cols = [c for c in range(4) if c != drop_idx]
        X_sub = X_design[:, keep_cols]
        w_sub, _, _, _ = np.linalg.lstsq(X_sub, y_target_vec, rcond=None)
        ss_res_sub = float(np.sum((y_target_vec - X_sub @ w_sub) ** 2))
        r2_sub = 1.0 - ss_res_sub / ss_tot
        delta_r2_map[short_name] = float(r2_full - r2_sub)

    min_delta_r2 = min(delta_r2_map.values())
    delta_str = ", ".join(f"-{k}: dR2=+{v:.4f}" for k, v in delta_r2_map.items())
    print(f"    - Dim 5 (LOOO Cross-Validation):        Full R2 = {r2_full:.6f} > 0.999 | {delta_str} (PASS)")
    assert r2_full > 0.999 and min_delta_r2 > 0.02

    # --------------------------------------------------------------------------
    # Test 4: Live CUDA/Triton 8-Kernel Parity (Forward & Analytical Adjoint Bwd)
    # --------------------------------------------------------------------------
    triton_max_err = 0.0
    if HAS_TORCH and HAS_TRITON and torch.cuda.is_available():
        print("\n[4] Live CUDA Triton 8-Kernel Parity vs Analytical NumPy (fp64 < 1e-13):")
        for op_name, op_inst in operators_list:
            y_np = op_inst.forward(x_input)
            dx_np, pgrads_np = op_inst.backward(dy_upstream)

            mod_gpu = op_inst.to_torch(device="cuda", dtype=torch.float64)
            x_gpu = torch.tensor(x_input, device="cuda", dtype=torch.float64, requires_grad=True)
            dy_gpu = torch.tensor(dy_upstream, device="cuda", dtype=torch.float64)
            y_gpu = mod_gpu(x_gpu)
            y_gpu.backward(dy_gpu)

            fwd_e = float(np.max(np.abs(y_np - y_gpu.detach().cpu().numpy())))
            dx_e = float(np.max(np.abs(dx_np - x_gpu.grad.detach().cpu().numpy())))
            p_e = max(
                float(np.max(np.abs(pgrads_np[k] - getattr(mod_gpu, k).grad.detach().cpu().numpy())))
                for k in pgrads_np
            )
            triton_max_err = max(triton_max_err, fwd_e, dx_e, p_e)
            print(f"    - {op_name:38s} | Fwd={fwd_e:.2e} | dX={dx_e:.2e} | dParam={p_e:.2e}  [PASS]")
            assert max(fwd_e, dx_e, p_e) < 1e-13

        y_uni_np, _ = unified_layer.forward(x_input)
        dx_uni_np, _ = unified_layer.backward(dy_upstream)
        uni_gpu = unified_layer.to_torch(device="cuda", dtype=torch.float64)
        xu_gpu = torch.tensor(x_input, device="cuda", dtype=torch.float64, requires_grad=True)
        yu_gpu, _ = uni_gpu(xu_gpu)
        yu_gpu.backward(torch.tensor(dy_upstream, device="cuda", dtype=torch.float64))
        uf_e = float(np.max(np.abs(y_uni_np - yu_gpu.detach().cpu().numpy())))
        ub_e = float(np.max(np.abs(dx_uni_np - xu_gpu.grad.detach().cpu().numpy())))
        triton_max_err = max(triton_max_err, uf_e, ub_e)
        print(f"    - {'UnifiedPhysicalWaveDynamicsModule':38s} | Fwd={uf_e:.2e} | dX={ub_e:.2e}  [PASS]")
        assert max(uf_e, ub_e) < 1e-13

    print("=" * 84)
    print("  ALL VERIFICATION & 5D INDEPENDENCE AUDITS PASSED SUCCESSFULLY.")
    print("=" * 84)
    return {
        "max_fwd_err": max(err_zpe_fwd, err_ham_fwd, err_rd_fwd, err_dbi_fwd),
        "max_grad_rel_err": max_grad_rel_err,
        "triton_max_err": triton_max_err,
        "fwd_rank": fwd_rank,
        "sigma_min_fwd": sigma_min_fwd,
        "bwd_rank": bwd_rank,
        "max_vif": max_vif,
        "max_off_diag": max_off_diag,
        "min_diag_self": min_diag_self,
        "r2_full": r2_full,
        "delta_r2_map": delta_r2_map,
    }


if __name__ == "__main__":
    run_verification_suite()
