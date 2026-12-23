#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint.distributed_sequence_parallel_adjoint."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.distributed_sequence_parallel_adjoint import distributed_sequence_parallel_adjoint as _op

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
    print("=" * 96)
    print("  Multi-GPU Ring Sequence Parallelism & Adjoint Handoff — Distributed Verification Suite")
    print("=" * 96)

    rng = np.random.default_rng(20261108)
    B, L_total, D = 2, 64, 8  # 4 ranks -> 16 tokens/chunk
    N_ranks = 4

    x_global = rng.normal(0.15, 0.75, size=(B, L_total, D)).astype(np.float64)
    dy_global = rng.normal(0.20, 0.70, size=(B, L_total, D)).astype(np.float64)

    # Distributed 4-Rank Engine
    dist_engine = DistributedSequenceParallelEngine(d_model=D, num_ranks=N_ranks, num_groups=2, seed=101)
    # Reference Single-Rank (N_ranks=1) Engine with identical parameters
    single_engine = DistributedSequenceParallelEngine(d_model=D, num_ranks=1, num_groups=2, seed=101)

    # --------------------------------------------------------------------------
    # Test 1: Forward Bit-Level Equivalence (N_ranks=4 Ring vs Single-GPU)
    # --------------------------------------------------------------------------
    y_dist, bounds_dist = dist_engine.forward(x_global)
    y_single, _ = single_engine.forward(x_global)
    err_fwd = float(np.max(np.abs(y_dist - y_single)))
    print("\n[1] Forward Bit-Level Equivalence (N_ranks=4 Ring vs Single-GPU Reference < 1e-14):")
    print(f"    - Global Forward Trajectory Max Abs Error = {err_fwd:.3e} (PASS)")
    assert err_fwd < 1e-14

    # --------------------------------------------------------------------------
    # Test 2: Reverse Adjoint Backward Bit-Level Equivalence (N_ranks=4 Ring vs Single-GPU)
    # --------------------------------------------------------------------------
    dx_dist, grads_dist = dist_engine.backward(dy_global)
    dx_single, grads_single = single_engine.backward(dy_global)
    err_dx = float(np.max(np.abs(dx_dist - dx_single)))

    param_errs = []
    max_p_err = 0.0
    for k in dist_engine.parameters():
        p_err = float(np.max(np.abs(grads_dist[k] - grads_single[k])))
        max_p_err = max(max_p_err, p_err)
        param_errs.append(f"{k}:{p_err:.2e}")

    print("\n[2] Reverse Adjoint Boundary Sweep Bit-Level Equivalence (N_ranks=4 vs Single-GPU < 1e-14):")
    print(f"    - Input Gradient (dX) Max Abs Discrepancy = {err_dx:.3e} (PASS)")
    print(f"    - Parameter Gradients Discrepancy: {', '.join(param_errs)} (PASS)")
    assert err_dx < 1e-14 and max_p_err < 1e-14

    # --------------------------------------------------------------------------
    # Test 3: Central Finite-Difference Gradcheck on Distributed Ring Pipeline
    # --------------------------------------------------------------------------
    print("\n[3] Distributed Ring Adjoint Gradcheck vs Central Finite Diff (eps=1e-6, < 1e-8):")
    dx_num = _central_finite_diff(lambda: float(np.sum(dist_engine.forward(x_global)[0] * dy_global)), x_global)
    rel_dx = _rel_error(dx_dist, dx_num)
    print(f"    - Distributed Input Gradient dX RelErr = {rel_dx:.2e}")
    assert rel_dx < 1e-8

    p_rel_errs = []
    for k, p_arr in dist_engine.parameters().items():
        dp_num = _central_finite_diff(lambda: float(np.sum(dist_engine.forward(x_global)[0] * dy_global)), p_arr)
        rel_dp = _rel_error(grads_dist[k], dp_num)
        p_rel_errs.append(f"{k}:{rel_dp:.2e}")
        assert rel_dp < 1e-8
    print(f"    - Distributed Parameter Gradients RelErr: {', '.join(p_rel_errs)} (PASS)")

    # --------------------------------------------------------------------------
    # Test 4: Zero-Sibling-Dependency & Code Structure Audit
    # --------------------------------------------------------------------------
    with open(_op.__file__, "r", encoding="utf-8") as f_src:
        tree = ast.parse(f_src.read())
    allowed = {"__future__", "ast", "math", "dataclasses", "typing", "numpy", "torch", "triton"}
    sib = [
        n.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for n in node.names
        if n.name.split(".")[0] not in allowed
    ]
    print(f"\n[4] Zero Sibling Dependency Audit: {len(sib)} sibling imports (PASS)")
    assert len(sib) == 0

    # --------------------------------------------------------------------------
    # Test 5: Million-Token Scalability & Overlap Efficiency Benchmark
    # --------------------------------------------------------------------------
    print("\n[5] Million-Token Multi-GPU Sequence Parallelism Scalability & Overlap Benchmark:")
    print("    [ANALYTIC MODEL — not measured. T_comp = L_chk*D*flops/peak and T_comm = bytes/bandwidth")
    print("     from the stated NVLink / 400G assumptions; no collective is launched and no timing is")
    print("     sampled. Treat the Hiding %% as an upper bound under perfect overlap.]")
    perf_rows = model_million_token_sequence_parallelism(
        total_seq_lengths=(100_000, 1_000_000, 10_000_000),
        num_ranks_list=(8, 16, 32, 64),
        B=2,
        D=1024,
    )
    for r in [perf_rows[0], perf_rows[4], perf_rows[8]]:
        print(
            f"    - L={r['L_total']:10d} | N_ranks={r['N_ranks']:2d} (L_chk={r['L_chunk']:7d}) | "
            f"Boundary={r['boundary_kb']:5.1f} KB | T_comp={r['t_comp_ms']:7.2f} ms | "
            f"T_comm(NVLink)={r['t_comm_nvlink_us']:5.1f} us ({r['overlap_nvlink_pct']:.2f}% Hiding) | "
            f"T_comm(400G)={r['t_comm_network_us']:5.1f} us ({r['overlap_network_pct']:.2f}% Hiding)"
        )

    # --------------------------------------------------------------------------
    # Test 6: Live CUDA/Triton Ring Sequence Parallel Parity (4-Rank vs 1-Rank vs NumPy)
    # --------------------------------------------------------------------------
    if HAS_TORCH and HAS_TRITON and torch.cuda.is_available():
        print("\n[6] Live CUDA Triton Ring Sequence Parallelism Parity (N_ranks=4 vs N_ranks=1 vs NumPy < 1e-13):")
        mod_4 = dist_engine.to_torch(device="cuda", dtype=torch.float64)
        mod_1 = single_engine.to_torch(device="cuda", dtype=torch.float64)

        x4 = torch.tensor(x_global, device="cuda", dtype=torch.float64, requires_grad=True)
        x1 = torch.tensor(x_global, device="cuda", dtype=torch.float64, requires_grad=True)
        dy_gpu = torch.tensor(dy_global, device="cuda", dtype=torch.float64)

        y4 = mod_4(x4)
        y1 = mod_1(x1)
        y4.backward(dy_gpu)
        y1.backward(dy_gpu)

        err_4v1_fwd = float((y4.detach() - y1.detach()).abs().max().item())
        err_4v1_dx = float((x4.grad.detach() - x1.grad.detach()).abs().max().item())
        err_4v1_p = max(
            float((getattr(mod_4, k).grad.detach() - getattr(mod_1, k).grad.detach()).abs().max().item())
            for k in dist_engine.parameters()
        )
        err_np_fwd = float(np.max(np.abs(y_single - y4.detach().cpu().numpy())))
        err_np_dx = float(np.max(np.abs(dx_single - x4.grad.detach().cpu().numpy())))
        err_np_p = max(
            float(np.max(np.abs(grads_single[k] - getattr(mod_4, k).grad.detach().cpu().numpy())))
            for k in dist_engine.parameters()
        )
        print(
            f"    - CUDA Triton Ring (N=4 vs N=1)  | Fwd={err_4v1_fwd:.2e} | dX={err_4v1_dx:.2e} | dParam={err_4v1_p:.2e}  [PASS]"
        )
        print(
            f"    - CUDA Triton Ring vs NumPy Ref  | Fwd={err_np_fwd:.2e} | dX={err_np_dx:.2e} | dParam={err_np_p:.2e}  [PASS]"
        )
        assert max(err_4v1_fwd, err_4v1_dx, err_4v1_p, err_np_fwd, err_np_dx, err_np_p) < 1e-13

    print("=" * 96)
    print("  ALL MULTI-GPU DISTRIBUTED SEQUENCE PARALLELISM & OVERLAP AUDITS PASSED.")
    print("=" * 96)
    return {"perf_rows": perf_rows}


if __name__ == "__main__":
    run_verification_suite()
