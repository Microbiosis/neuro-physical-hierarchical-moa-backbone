#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels.adaptive_checkpointed_adjoint_megakernels."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import adaptive_checkpointed_adjoint_megakernels as _op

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
    print("=" * 92)
    print("  Adaptive Step-Size & O(sqrt(L)*D) Checkpointed Adjoint Megakernels — Verification Suite")
    print("=" * 92)

    rng = np.random.default_rng(20261108)
    B, L, D = 2, 16, 8  # L=16 -> sqrt(L)=4 segments of length 4
    x_input = rng.normal(0.15, 0.85, size=(B, L, D)).astype(np.float64)
    dy_upstream = rng.normal(0.20, 0.75, size=(B, L, D)).astype(np.float64)

    op_verlet = CheckpointedAdaptiveStormerVerletOp(D, seed=101)
    op_cn = AdaptiveCrankNicolsonIMEX2DOp(D, seed=202)
    op_rk21 = AdaptiveEmbeddedRK21ZPEWaveOp(D, seed=303)
    op_dbi = AdaptiveDBIGaugeMembraneOp(D, seed=404)

    # --------------------------------------------------------------------------
    # Test 1: Bit-Level Equivalence between O(sqrt(L)*D) Checkpointed Adjoint
    #         and O(L*D) Full-Trajectory Uncheckpointed Adjoint across L=64
    # --------------------------------------------------------------------------
    x_long = rng.normal(0.1, 0.7, size=(2, 64, D)).astype(np.float64)
    dy_long = rng.normal(-0.1, 0.6, size=(2, 64, D)).astype(np.float64)

    _ = op_verlet.forward(x_long, seg_len=8)
    dx_ckpt, grads_ckpt = op_verlet.backward(dy_long)
    dx_full, d_om_f, d_gam_f, d_dt_f, d_eta_f, d_lam_f, d_kap_f = (
        uncheckpointed_full_traj_adaptive_verlet_backward_numpy(dy_long, op_verlet._last_cache)
    )

    err_dx_ckpt = float(np.max(np.abs(dx_ckpt - dx_full)))
    err_params_ckpt = max(
        float(np.max(np.abs(grads_ckpt["omega_raw"] - d_om_f))),
        float(np.max(np.abs(grads_ckpt["gamma_raw"] - d_gam_f))),
        float(np.max(np.abs(grads_ckpt["dt_raw"] - d_dt_f))),
        float(np.max(np.abs(grads_ckpt["eta_err_raw"] - d_eta_f))),
        float(np.max(np.abs(grads_ckpt["lam_raw"] - d_lam_f))),
        float(np.max(np.abs(grads_ckpt["kappa_raw"] - d_kap_f))),
    )

    print("\n[1] O(sqrt(L)*D) Segment-Checkpointed Adjoint vs O(L*D) Full-Trajectory Adjoint (L=64, seg=8):")
    print(f"    - Input Gradient (dX) Max Abs Discrepancy     = {err_dx_ckpt:.3e}")
    print(f"    - All 6 Parameter Gradients Max Discrepancy   = {err_params_ckpt:.3e}")
    assert err_dx_ckpt < 1e-14 and err_params_ckpt < 1e-14

    # --------------------------------------------------------------------------
    # Test 2: Analytical Adjoint/Backward vs Central Finite Difference (< 1e-8)
    # --------------------------------------------------------------------------
    print("\n[2] Adaptive Step-Size & Checkpointed Adjoint Gradcheck vs Finite Diff (eps=1e-6, < 1e-8):")
    ops_list = [
        ("CheckpointedAdaptiveStormerVerletOp", op_verlet),
        ("AdaptiveCrankNicolsonIMEX2DOp", op_cn),
        ("AdaptiveEmbeddedRK21ZPEWaveOp", op_rk21),
        ("AdaptiveDBIGaugeMembraneOp", op_dbi),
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
        print(f"    - {name:36s} | dX RelErr = {rel_dx:.2e} | Params: {', '.join(p_strs)}")
        assert max_grad_err < 1e-8

    # --------------------------------------------------------------------------
    # Test 3: 5-Dimensional Formal Operator Independence Audit
    # --------------------------------------------------------------------------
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

    gates = np.array([0.62, 0.58, 0.65, 0.60], dtype=np.float64)
    y_vec = fwd_mat @ gates
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    w_f, _, _, _ = np.linalg.lstsq(fwd_mat, y_vec, rcond=None)
    r2_full = 1.0 - float(np.sum((y_vec - fwd_mat @ w_f) ** 2)) / ss_tot
    dr2_list = []
    short_names = ["CkptAdaptiveVerlet", "AdaptiveCN2D", "AdaptiveRK21ZPE", "AdaptiveDBIGauge"]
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

    # --------------------------------------------------------------------------
    # Test 4: O(sqrt(L)*D) Checkpointing Memory Scaling Benchmark up to L=65536
    # --------------------------------------------------------------------------
    mem_rows = analyze_checkpoint_memory_scaling(B=16, D=512)
    print("\n[4] O(sqrt(L)*D) Adjoint Checkpointing HBM Activation Memory Scaling (B=16, D=512, FP32):")
    for r in mem_rows:
        print(
            f"    - L={r['L']:5d} (seg={r['seg_len']:3d}, ckpts={r['num_segs']:3d}) | "
            f"PyTorch BPTT={r['bptt_mb']:8.2f} MB | Unckpt Adjoint={r['unckpt_adj_mb']:7.2f} MB | "
            f"sqrt(L)-Ckpt Adjoint={r['ckpt_adj_mb']:5.2f} MB (-{r['saved_pct_vs_bptt']:.2f}%, {r['compression_vs_bptt']:6.1f}x) | "
            f"SRAM Tile={r['sram_tile_kb']:5.1f} KB"
        )

    # --------------------------------------------------------------------------
    # Test 5: Live CUDA Triton 8-Kernel Parity (incl. O(sqrt(L)*D) L=64 Ckpt!)
    # --------------------------------------------------------------------------
    if HAS_TORCH and HAS_TRITON and torch.cuda.is_available():
        print("\n[5] Live CUDA Triton 8-Kernel Parity vs Analytical NumPy (fp64 < 1e-13):")
        # (a) L=64 seg=8 O(sqrt(L)*D) GPU Checkpointed Adjoint vs Full Uncheckpointed Reference
        v_gpu_long = op_verlet.to_torch(device="cuda", dtype=torch.float64)
        xl_gpu = torch.tensor(x_long, device="cuda", dtype=torch.float64, requires_grad=True)
        yl_gpu = v_gpu_long(xl_gpu, seg_len=8)
        yl_gpu.backward(torch.tensor(dy_long, device="cuda", dtype=torch.float64))
        yl_np = op_verlet.forward(x_long, seg_len=8)
        fe_l = float(np.max(np.abs(yl_np - yl_gpu.detach().cpu().numpy())))
        xe_l = float(np.max(np.abs(dx_full - xl_gpu.grad.detach().cpu().numpy())))
        pe_l = max(
            float(np.max(np.abs(d_om_f - v_gpu_long.omega_raw.grad.detach().cpu().numpy()))),
            float(np.max(np.abs(d_gam_f - v_gpu_long.gamma_raw.grad.detach().cpu().numpy()))),
            float(np.max(np.abs(d_dt_f - v_gpu_long.dt_raw.grad.detach().cpu().numpy()))),
            float(np.max(np.abs(d_eta_f - v_gpu_long.eta_err_raw.grad.detach().cpu().numpy()))),
            float(np.max(np.abs(d_lam_f - v_gpu_long.lam_raw.grad.detach().cpu().numpy()))),
            float(np.max(np.abs(d_kap_f - v_gpu_long.kappa_raw.grad.detach().cpu().numpy()))),
        )
        print(f"    - {'CheckpointedVerlet (L=64, seg=8)':36s} | Fwd={fe_l:.2e} | dX={xe_l:.2e} | dParam={pe_l:.2e}  [PASS]")
        assert max(fe_l, xe_l, pe_l) < 1e-13

        for name, op in ops_list:
            y_np = op.forward(x_input)
            dx_np, pg_np = op.backward(dy_upstream)
            mod_gpu = op.to_torch(device="cuda", dtype=torch.float64)
            x_gpu = torch.tensor(x_input, device="cuda", dtype=torch.float64, requires_grad=True)
            y_gpu = mod_gpu(x_gpu)
            y_gpu.backward(torch.tensor(dy_upstream, device="cuda", dtype=torch.float64))
            fe = float(np.max(np.abs(y_np - y_gpu.detach().cpu().numpy())))
            xe = float(np.max(np.abs(dx_np - x_gpu.grad.detach().cpu().numpy())))
            pe = max(
                float(np.max(np.abs(pg_np[k] - getattr(mod_gpu, k).grad.detach().cpu().numpy())))
                for k in pg_np
            )
            print(f"    - {name:36s} | Fwd={fe:.2e} | dX={xe:.2e} | dParam={pe:.2e}  [PASS]")
            assert max(fe, xe, pe) < 1e-13

    print("=" * 92)
    print("  ALL ADAPTIVE STEP-SIZE & O(sqrt(L)*D) CHECKPOINTED ADJOINT AUDITS PASSED.")
    print("=" * 92)
    return {"mem_rows": mem_rows}


if __name__ == "__main__":
    run_verification_suite()
