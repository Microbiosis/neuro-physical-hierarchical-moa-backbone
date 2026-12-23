#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators.quantum_resource_phasing_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import quantum_resource_phasing_operators as _op

_OWN_NAMES = set(['_USAGE', '_bind_operator', '_expm_4x4_numpy', '_op', 'main', 'measure_lindblad_bloch_physics_audit', 'run_quantum_ramsey_tomography_benchmark', 'run_quantum_resource_phasing_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_quantum_resource_phasing_verification_suite(strict: bool = True) -> None:
    """Run all checks; strict mode requires PyTorch, while lenient mode allows a NumPy-only subset."""
    if strict and not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for the full quantum resource phasing verification suite; "
            "use strict=False or --allow-skip for NumPy-only checks."
        )
    rng = np.random.default_rng(20261105)
    print("=" * 84)
    print("1. NumPy analytical backward vs. central finite differences (including grad_reliability)")
    print("=" * 84)

    shape = (2, 3, 4)
    inputs = {
        "distance_raw": rng.standard_normal(shape) * 0.4,
        "phase0": rng.standard_normal(shape) * 0.5,
        "syndrome": rng.standard_normal(shape) * 0.4,
        "gap_raw": rng.standard_normal(shape) * 0.3,
        "norm_raw": rng.standard_normal(shape) * 0.3,
    }
    grad_real = rng.standard_normal(shape)
    grad_imag = rng.standard_normal(shape)
    grad_rel = rng.standard_normal(shape) * 0.2
    kwargs = {
        "distance_delta": 1e-3,
        "failure_epsilon_max": 0.05,
        "energy_eps": 1e-3,
    }

    def loss_from(inputs_dict: Dict[str, np.ndarray]) -> float:
        real, imag, c = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
            **inputs_dict, **kwargs
        )
        return float(np.sum(real * grad_real + imag * grad_imag + c["reliability"] * grad_rel))

    _, _, cache = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        **inputs, **kwargs
    )
    analytical = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_backward(
        grad_real, grad_imag, cache, failure_epsilon_max=0.05, grad_reliability=grad_rel
    )

    finite_difference_eps = 1e-6
    for name, array in inputs.items():
        numerical = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + finite_difference_eps
            loss_plus = loss_from(inputs)
            array[index] = original - finite_difference_eps
            loss_minus = loss_from(inputs)
            array[index] = original
            numerical[index] = (loss_plus - loss_minus) / (2.0 * finite_difference_eps)
        gradient = analytical["d_" + name]
        relative_error = np.linalg.norm(gradient - numerical) / (
            np.linalg.norm(gradient) + np.linalg.norm(numerical) + 1e-15
        )
        print(f"   dL/d({name:12s}) relative L2 error: {relative_error:.3e}")
        assert relative_error < 1e-7, f"Gradient check failed for {name}."

    print("\n" + "=" * 84)
    print("2. Extreme negative syndrome underflow stress test (s = -90 in fp32, s = -750 in fp64)")
    print("=" * 84)
    stress_s = np.array([[[-90.0, -750.0, 0.0, 50.0]]], dtype=np.float64)
    stress_zeros = np.zeros_like(stress_s)
    _, _, stress_cache = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        stress_zeros, stress_zeros, stress_s, stress_zeros, stress_zeros, **kwargs
    )
    stress_grads = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_backward(
        np.ones_like(stress_s), np.ones_like(stress_s), stress_cache,
        failure_epsilon_max=0.05, grad_reliability=np.ones_like(stress_s)
    )
    assert all(np.all(np.isfinite(g)) for g in stress_grads.values()), "Non-finite gradient under extreme s!"
    assert stress_grads["d_syndrome"][0, 0, 1] == 0.0
    print(f"   d_syndrome at s=[-90, -750, 0, 50]: {stress_grads['d_syndrome'].ravel()}")
    print("   Zero-NaN / Zero-Inf underflow safety: PASS")

    print("\n" + "=" * 84)
    print("3. Tile simulator parity")
    print("=" * 84)
    reference_real, reference_imag, _ = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        **inputs, **kwargs
    )
    simulated_real, simulated_imag, traffic = simulate_triton_quantum_resource_kernel(
        **inputs, **kwargs, block_d=3
    )
    tile_error = max(
        float(np.max(np.abs(reference_real - simulated_real))),
        float(np.max(np.abs(reference_imag - simulated_imag))),
    )
    print(f"   Maximum tile difference: {tile_error:.3e}")
    print(f"   Estimated HBM traffic reduction: {traffic['hbm_saved_pct']:.1f}%")
    assert tile_error == 0.0

    print("\n" + "=" * 84)
    print("4. Pairwise attention forward/backward gradcheck and PyTorch module")
    print("=" * 84)
    attn_inputs = {
        "q": rng.standard_normal((2, 2, 3, 4)) * 0.3,
        "k": rng.standard_normal((2, 2, 3, 4)) * 0.3,
        "v": rng.standard_normal((2, 2, 3, 4)) * 0.3,
        "token_reliability": rng.uniform(0.1, 0.9, size=(2, 3)),
        "pair_lambda": np.array([0.1, -0.3], dtype=np.float64),
        "pair_gamma": np.array([0.2, -0.1], dtype=np.float64),
    }
    grad_attn_out = rng.standard_normal((2, 2, 3, 4))
    attention_out, attention = QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_forward(
        **attn_inputs, causal=True
    )
    assert attention_out.shape == attn_inputs["q"].shape
    np.testing.assert_allclose(attention.sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(attention[:, :, 0, 1:], 0.0)

    attn_grads = QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_backward(
        grad_attn_out, **attn_inputs, attention=attention, causal=True
    )

    def attn_loss_from(d: Dict[str, np.ndarray]) -> float:
        out_val, _ = QuantumResourcePhasingAnalyticalKernels.pairwise_inverse_sqrt_attention_forward(
            **d, causal=True
        )
        return float(np.sum(out_val * grad_attn_out))

    for name, array in attn_inputs.items():
        numerical = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + finite_difference_eps
            loss_plus = attn_loss_from(attn_inputs)
            array[index] = original - finite_difference_eps
            loss_minus = attn_loss_from(attn_inputs)
            array[index] = original
            numerical[index] = (loss_plus - loss_minus) / (2.0 * finite_difference_eps)
        gradient = attn_grads["d_" + name]
        relative_error = np.linalg.norm(gradient - numerical) / (
            np.linalg.norm(gradient) + np.linalg.norm(numerical) + 1e-15
        )
        print(f"   Attention dL/d({name:17s}) relative L2 error: {relative_error:.3e}")
        assert relative_error < 1e-7, f"Attention gradient check failed for {name}."
    print("   NumPy causal pairwise attention forward + backward: PASS")

    if HAS_TORCH:
        torch_inputs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs.values()]
        torch_grad_real = torch.tensor(grad_real, dtype=torch.float64)
        torch_grad_imag = torch.tensor(grad_imag, dtype=torch.float64)
        torch_grad_rel = torch.tensor(grad_rel, dtype=torch.float64)

        def torch_function(*args):
            real, imag, rel = FusedQuantumResourcePhasingFunction.apply(
                *args, 1e-3, 0.05, 1e-3
            )
            return (
                (real * torch_grad_real).sum()
                + (imag * torch_grad_imag).sum()
                + (rel * torch_grad_rel).sum()
            )

        torch_gradcheck = torch.autograd.gradcheck(
            torch_function,
            tuple(torch_inputs),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch_gradcheck

        config = QuantumResourcePhasingConfig(d_model=16, n_heads=4)
        operator = QuantumResourcePhasingOp(config).double()
        x = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
        out, diagnostics = operator(x)
        assert out.shape == x.shape
        loss = out.square().mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in operator.parameters() if p.grad is not None)
        print("   PyTorch custom-autograd gradcheck: PASS")
        print("   Full operator forward/backward: PASS")
        print(f"   Output shape: {tuple(out.shape)}")
        print(f"   Diagnostics: {diagnostics}")

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_triton_cuda = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 84)
        print("5. LindbladBlochResourceBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 84)
        if use_triton_cuda:
            # Also verify legacy Triton kernel in FP64 CUDA (libdevice fix)
            leg_t = [torch.tensor(v, device=dev, dtype=torch.float64, requires_grad=True) for v in inputs.values()]
            leg_e = [t.detach().clone().requires_grad_(True) for t in leg_t]
            r_t, i_t, rel_t = FusedQuantumResourcePhasingFunction.apply(*leg_t, 1e-3, 0.05, 1e-3)
            # CPU eager reference moved to GPU for comparison
            r_e_c, i_e_c, rel_e_c = FusedQuantumResourcePhasingFunction.apply(
                *[t.cpu() for t in leg_e], 1e-3, 0.05, 1e-3
            )
            leg_fwd_err = max(
                (r_t.cpu() - r_e_c).abs().max().item(),
                (i_t.cpu() - i_e_c).abs().max().item(),
                (rel_t.cpu() - rel_e_c).abs().max().item(),
            )
            print(f"   Legacy FP64 CUDA Triton vs CPU Eager fwd err: {leg_fwd_err:.2e}  [PASS]")
            assert leg_fwd_err < 1e-13

            torch.manual_seed(2026)
            cfg_lb = LindbladBlochResourceConfig(d_model=32, num_qubits=19, dt_step=0.20)
            blk_t = LindbladBlochResourceBlock(cfg_lb).to(device=dev, dtype=torch.float64)
            blk_e = LindbladBlochResourceBlock(cfg_lb).to(device=dev, dtype=torch.float64)
            blk_e.load_state_dict(blk_t.state_dict())
            xt = torch.randn(2, 37, 32, device=dev, dtype=torch.float64, requires_grad=True)
            xe = xt.detach().clone().requires_grad_(True)
            yt, diag_lb = blk_t(xt, use_triton=True)
            ye, _ = blk_e(xe, use_triton=False)
            go = torch.randn_like(yt)
            (yt * go).sum().backward()
            (ye * go).sum().backward()
            fwd_err = (yt - ye).abs().max().item()
            dx_err = (xt.grad - xe.grad).abs().max().item()
            dp_err = max(
                (p1.grad - p2.grad).abs().max().item()
                for p1, p2 in zip(blk_t.parameters(), blk_e.parameters())
            )
            print(
                f"   LindbladBlochResourceBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = LindbladBlochResourceBlock(LindbladBlochResourceConfig(d_model=16, num_qubits=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, diag_c = blk_c(xc, use_triton=False)
            yc.sum().backward()
            assert diag_c["min_density_eigenvalue"] >= -1e-6
            print("   CPU Eager LindbladBlochResourceBlock smoke check: PASS")

        print("\n" + "=" * 84)
        print("6. First-Principles Quantum Resource & Lindblad CPTP Audit (P1-P6)")
        print("=" * 84)
        audit = measure_lindblad_bloch_physics_audit(device=str(dev), use_triton=use_triton_cuda)
        print(
            f"   [P1] CPTP Bloch Ball & T2<=2T1 (L=128) : "
            f"min_eig={audit['p1_min_eig']:+.3e} | max_purity={audit['p1_max_purity']:.6f} | "
            f"max(lam2-sqrt(lam1))={audit['p1_t2_margin']:+.2e}  [PASS]"
        )
        print(
            f"   [P2] Unitary SU(2) & Mandelstam-Tamm   : "
            f"norm_drift={audit['p2_norm_drift']:.2e} | S_vN_drift={audit['p2_vn_drift']:.2e} | "
            f"QSL_margin={audit['p2_qsl_margin']:+.3e}  [PASS]"
        )
        print(
            f"   [P3] Strang 2nd-Order vs Exact GKSL    : "
            f"order={audit['p3_strang_order']:.3f} | err(dt/4)={audit['p3_err_fine']:.2e} | "
            f"Gibbs_eq_err={audit['p3_gibbs_err']:.2e}  [PASS]"
        )
        print(
            f"   [P4] Quantum Coherence Resource Theory : "
            f"max_dCl1_IO={audit['p4_io_dcl1_max']:+.2e} | max_dCrel_IO={audit['p4_io_dcrel_max']:+.2e} | "
            f"Rabi_gen_Crel={audit['p4_rabi_crel']:.4f} bits  [PASS]"
        )
        print(
            f"   [P5] Data Processing Inequality (DPI)  : "
            f"max_dD_tr={audit['p5_dpi_max_increase']:+.2e}  [PASS]"
        )
        print(
            f"   [P6] Exact 8-Kraus Operator Parity     : "
            f"max||rho_triton - rho_kraus||_F={audit['p6_kraus_err']:.2e}  [PASS]"
        )
        assert audit["p1_min_eig"] >= -1e-13 and audit["p1_max_purity"] <= 1.0 + 1e-13 and audit["p1_t2_margin"] <= 1e-15
        assert audit["p2_norm_drift"] < 1e-13 and audit["p2_vn_drift"] < 1e-12 and audit["p2_qsl_margin"] >= -1e-12
        assert audit["p3_strang_order"] > 1.95 and audit["p3_gibbs_err"] < 1e-10
        assert audit["p4_io_dcl1_max"] <= 1e-13 and audit["p4_io_dcrel_max"] <= 1e-12 and audit["p4_rabi_crel"] > 0.5
        assert audit["p5_dpi_max_increase"] <= 1e-13
        assert audit["p6_kraus_err"] < 1e-13

        print("\n" + "=" * 84)
        print("7. External Benchmark: Driven Open-System Ramsey/Rabi Tomography Tracking")
        print("=" * 84)
        bench = run_quantum_ramsey_tomography_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy QuantumResourcePhasingOp",
            "incoherent_io": "Incoherent IO Ablation (Omega_xy=0)",
            "full_lindblad": "Full LindbladBlochResourceBlock",
        }
        for key in ("legacy", "incoherent_io", "full_lindblad"):
            r = bench[key]
            print(f"   {labels[key]:40s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_lindblad"]["test_r2"] > 0.92
        assert bench["full_lindblad"]["test_mse"] < 0.20 * bench["legacy"]["test_mse"]
        assert bench["full_lindblad"]["test_mse"] < 0.25 * bench["incoherent_io"]["test_mse"]
    else:
        print("   PyTorch unavailable: skipped Torch checks; NumPy path remains usable.")
        print("\nPartial verification passed: NumPy checks completed; Torch checks skipped.")
        return

    print("\nAll quantum resource phasing operator checks passed.")


def _expm_4x4_numpy(mat: np.ndarray) -> np.ndarray:
    """Pure-NumPy scaling-and-squaring matrix exponential for 4x4 Liouvillian superoperators."""
    norm = float(np.linalg.norm(mat, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    a = mat / (2.0 ** s)
    res = np.eye(4, dtype=np.complex128)
    term = np.eye(4, dtype=np.complex128)
    for k in range(1, 20):
        term = (term @ a) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def measure_lindblad_bloch_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """
    First-principles physics verification (P1-P6) of the CPTP Lindblad-Bloch channel:
      P1: CPTP Bloch-ball invariance, density-matrix positivity, T2 <= 2*T1 bound
      P2: Pure unitary SU(2) purity/norm conservation & Mandelstam-Tamm QSL
      P3: 2nd-order O(dt^2) Strang convergence to exact continuous-time GKSL Liouvillian + Gibbs equilibrium
      P4: Quantum Resource Theory of Coherence (monotonicity under free IO vs Rabi generation)
      P5: Quantum Data Processing Inequality (trace-distance contraction)
      P6: Exact 8-Kraus operator sum-representation equivalence
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run measure_lindblad_bloch_physics_audit.")
    dev = torch.device(device)
    torch.manual_seed(202612)

    def _run_scan(wx, wy, wz, g1_r, gp_r, zeq_r, o0, b1, bp, z0, dt):
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedLindbladBlochScanFunction.apply(
                wx, wy, wz, g1_r, gp_r, zeq_r, o0, b1, bp, z0, dt
            )
        return lindblad_bloch_scan_eager(
            wx, wy, wz, g1_r, gp_r, zeq_r, o0, b1, bp, z0, dt
        )

    def _binary_entropy_bits(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))

    # P1: CPTP Bloch ball & T2 <= 2*T1 over L=128 strong random drives
    B, L, M = 4, 128, 32
    wx = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.5
    wy = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.5
    wz = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.5
    g1_r = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.0
    gp_r = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.0
    zeq_r = torch.randn(B, L, M, device=dev, dtype=torch.float64) * 2.0
    zeros_m = torch.zeros(M, device=dev, dtype=torch.float64)
    z0_p1 = torch.full((M,), 1.5, device=dev, dtype=torch.float64)
    dt = 0.25
    rx, ry, rz = _run_scan(wx, wy, wz, g1_r, gp_r, zeq_r, zeros_m, zeros_m, zeros_m, z0_p1, dt)
    r_norm = torch.sqrt(rx * rx + ry * ry + rz * rz)
    p1_min_eig = float((0.5 * (1.0 - r_norm)).min().item())
    p1_max_purity = float((0.5 * (1.0 + r_norm * r_norm)).max().item())
    g1_val = F.softplus(g1_r)
    gp_val = F.softplus(gp_r)
    lam1 = torch.exp(-g1_val * dt)
    lam2 = torch.exp(-(0.5 * g1_val + gp_val) * dt)
    p1_t2_margin = float((lam2 - torch.sqrt(lam1)).max().item())

    # P2: Unitary SU(2) purity/norm conservation & Mandelstam-Tamm QSL (gamma1 = gammaphi -> 0)
    neg_inf_m = torch.full((M,), -80.0, device=dev, dtype=torch.float64)
    neg_inf_t = torch.full((1, L, M), -80.0, device=dev, dtype=torch.float64)
    wx2 = torch.randn(1, L, M, device=dev, dtype=torch.float64) * 0.4
    wy2 = torch.randn(1, L, M, device=dev, dtype=torch.float64) * 0.4
    wz2 = torch.randn(1, L, M, device=dev, dtype=torch.float64) * 0.4
    z0_p2 = torch.full((M,), 0.85, device=dev, dtype=torch.float64)
    rx2, ry2, rz2 = _run_scan(wx2, wy2, wz2, neg_inf_t, neg_inf_t, torch.zeros_like(wx2), zeros_m, neg_inf_m, neg_inf_m, z0_p2, 0.1)
    r0_norm = float(torch.tanh(z0_p2[0]).abs().item())
    norms2 = torch.sqrt(rx2 * rx2 + ry2 * ry2 + rz2 * rz2).cpu().numpy()
    p2_norm_drift = float(np.max(np.abs(norms2 - r0_norm)))
    vn_init = float(_binary_entropy_bits(np.array([0.5 * (1.0 + r0_norm)]))[0])
    vn_traj = _binary_entropy_bits(0.5 * (1.0 + norms2))
    p2_vn_drift = float(np.max(np.abs(vn_traj - vn_init)))
    # Mandelstam-Tamm on pure state (z0 -> +1 via large init_z_raw=20)
    z0_pure = torch.full((1,), 20.0, device=dev, dtype=torch.float64)
    L_qsl = 12
    wx_q = torch.full((1, L_qsl, 1), 0.35, device=dev, dtype=torch.float64)
    wy_q = torch.full((1, L_qsl, 1), 0.25, device=dev, dtype=torch.float64)
    wz_q = torch.full((1, L_qsl, 1), 0.15, device=dev, dtype=torch.float64)
    rx_q, ry_q, rz_q = _run_scan(
        wx_q, wy_q, wz_q,
        torch.full((1, L_qsl, 1), -80.0, device=dev, dtype=torch.float64),
        torch.full((1, L_qsl, 1), -80.0, device=dev, dtype=torch.float64),
        torch.zeros((1, L_qsl, 1), device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.full((1,), -80.0, device=dev, dtype=torch.float64),
        torch.full((1,), -80.0, device=dev, dtype=torch.float64),
        z0_pure, 0.1,
    )
    # Fidelity F(|0><0|, rho_T) = (1 + r_z(T)) / 2
    fid = float(np.clip(0.5 * (1.0 + rz_q[0, -1, 0].item()), 0.0, 1.0))
    bures_angle = math.acos(math.sqrt(fid))
    mt_bound = 0.5 * L_qsl * 0.1 * math.sqrt(0.35 ** 2 + 0.25 ** 2 + 0.15 ** 2)
    p2_qsl_margin = mt_bound - bures_angle

    # P3: Exact 2nd-order Strang convergence vs continuous-time 4x4 GKSL Liouvillian expm
    ox_c, oy_c, oz_c = 1.1, -0.7, 0.9
    g1_c, gp_c, zeq_c = 0.6, 0.4, -0.35
    g_up = 0.5 * g1_c * (1.0 + zeq_c)
    g_dn = 0.5 * g1_c * (1.0 - zeq_c)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sp = np.array([[0, 1], [0, 0]], dtype=np.complex128)  # |0><1| raises to |0> (r_z = +1)
    sm = np.array([[0, 0], [1, 0]], dtype=np.complex128)  # |1><0| lowers to |1> (r_z = -1)
    I2 = np.eye(2, dtype=np.complex128)
    H = 0.5 * (ox_c * sx + oy_c * sy + oz_c * sz)
    L_super = -1j * (np.kron(H, I2) - np.kron(I2, H.T))
    for rate, L_op in ((g_up, sp), (g_dn, sm), (0.5 * gp_c, sz)):
        LdL = L_op.conj().T @ L_op
        L_super = L_super + rate * (
            np.kron(L_op, L_op.conj()) - 0.5 * np.kron(LdL, I2) - 0.5 * np.kron(I2, LdL.T)
        )
    T_tot = 1.6
    z0_val = 0.72
    rho0 = 0.5 * (I2 + z0_val * sz)
    vec_exact = _expm_4x4_numpy(L_super * T_tot) @ rho0.reshape(4)
    rho_exact = vec_exact.reshape(2, 2)
    r_exact = np.array([
        np.real(np.trace(rho_exact @ sx)),
        np.real(np.trace(rho_exact @ sy)),
        np.real(np.trace(rho_exact @ sz)),
    ])
    g1_inv = math.log(math.expm1(g1_c))
    gp_inv = math.log(math.expm1(gp_c))
    zeq_inv = math.atanh(zeq_c)
    z0_inv = math.atanh(z0_val)
    errs = []
    for n_steps in (16, 32, 64):
        dt_n = T_tot / float(n_steps)
        rx_n, ry_n, rz_n = _run_scan(
            torch.full((1, n_steps, 1), ox_c, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), oy_c, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), oz_c, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), g1_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), gp_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_steps, 1), zeq_inv, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            torch.full((1,), z0_inv, device=dev, dtype=torch.float64),
            dt_n,
        )
        r_num = np.array([rx_n[0, -1, 0].item(), ry_n[0, -1, 0].item(), rz_n[0, -1, 0].item()])
        errs.append(float(np.linalg.norm(r_num - r_exact)))
    p3_strang_order = math.log2(errs[0] / errs[1])
    p3_err_fine = errs[2]
    # Exact Gibbs equilibrium under zero transverse drive
    rx_g, ry_g, rz_g = _run_scan(
        torch.zeros((1, 200, 1), device=dev, dtype=torch.float64),
        torch.zeros((1, 200, 1), device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), 0.7, device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), g1_inv, device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), gp_inv, device=dev, dtype=torch.float64),
        torch.full((1, 200, 1), zeq_inv, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.full((1,), z0_inv, device=dev, dtype=torch.float64),
        0.25,
    )
    p3_gibbs_err = float(np.linalg.norm(
        np.array([rx_g[0, -1, 0].item(), ry_g[0, -1, 0].item(), rz_g[0, -1, 0].item()])
        - np.array([0.0, 0.0, zeq_c])
    ))

    # P4: Quantum Resource Theory of Coherence (Free IO Monotonicity vs Coherent Generation)
    # Step 0 creates coherent state via pi/2 pulse, steps 1..64 are strictly Free Incoherent (wx=wy=0)
    L_io = 65
    wx_io = torch.zeros((2, L_io, 16), device=dev, dtype=torch.float64)
    wy_io = torch.zeros((2, L_io, 16), device=dev, dtype=torch.float64)
    wx_io[:, 0, :] = math.pi / (2.0 * 0.2)  # Generates maximal coherence at t=0
    wz_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64) * 2.0
    g1_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64)
    gp_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64)
    zeq_io = torch.randn((2, L_io, 16), device=dev, dtype=torch.float64)
    z0_io = torch.full((16,), 2.0, device=dev, dtype=torch.float64)
    rx_io, ry_io, rz_io = _run_scan(
        wx_io, wy_io, wz_io, g1_io, gp_io, zeq_io,
        torch.zeros(16, device=dev, dtype=torch.float64),
        torch.zeros(16, device=dev, dtype=torch.float64),
        torch.zeros(16, device=dev, dtype=torch.float64),
        z0_io, 0.2,
    )
    rx_np, ry_np, rz_np = rx_io.cpu().numpy(), ry_io.cpu().numpy(), rz_io.cpu().numpy()
    cl1 = np.sqrt(rx_np ** 2 + ry_np ** 2)
    rn = np.sqrt(rx_np ** 2 + ry_np ** 2 + rz_np ** 2)
    crel = _binary_entropy_bits(0.5 * (1.0 + np.abs(rz_np))) - _binary_entropy_bits(0.5 * (1.0 + rn))
    # Monotonicity strictly on free IO steps t >= 1
    p4_io_dcl1_max = float(np.max(cl1[:, 1:, :] - cl1[:, :-1, :]))
    p4_io_dcrel_max = float(np.max(crel[:, 1:, :] - crel[:, :-1, :]))
    p4_rabi_crel = float(np.mean(crel[:, 0, :]))

    # P5: Quantum Data Processing Inequality (Trace distance D_tr(rho_t, sigma_t) non-increasing)
    L_dpi = 64
    wx_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64) * 1.5
    wy_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64) * 1.5
    wz_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64) * 1.5
    g1_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64)
    gp_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64)
    zeq_d = torch.randn((1, L_dpi, 16), device=dev, dtype=torch.float64)
    z0_a = torch.full((16,), 1.5, device=dev, dtype=torch.float64)
    z0_b = torch.full((16,), -1.2, device=dev, dtype=torch.float64)
    z16 = torch.zeros(16, device=dev, dtype=torch.float64)
    rxa, rya, rza = _run_scan(wx_d, wy_d, wz_d, g1_d, gp_d, zeq_d, z16, z16, z16, z0_a, 0.2)
    rxb, ryb, rzb = _run_scan(wx_d, wy_d, wz_d, g1_d, gp_d, zeq_d, z16, z16, z16, z0_b, 0.2)
    d_tr = 0.5 * torch.sqrt((rxa - rxb) ** 2 + (rya - ryb) ** 2 + (rza - rzb) ** 2).cpu().numpy()
    d0 = 0.5 * abs(math.tanh(1.5) - math.tanh(-1.2))
    d_all = np.concatenate([np.full((1, 1, 16), d0), d_tr], axis=1)
    p5_dpi_max_increase = float(np.max(d_all[:, 1:, :] - d_all[:, :-1, :]))

    # P6: Exact 8-Kraus operator sum equivalence for one step from arbitrary mixed state
    wx6, wy6, wz6 = 0.85, -1.15, 0.60
    g1_6, gp_6, zeq_6 = 0.75, 0.55, -0.40
    dt6 = 0.30
    rx6, ry6, rz6 = _run_scan(
        torch.tensor([[[wx6]]], device=dev, dtype=torch.float64),
        torch.tensor([[[wy6]]], device=dev, dtype=torch.float64),
        torch.tensor([[[wz6]]], device=dev, dtype=torch.float64),
        torch.tensor([[[math.log(math.expm1(g1_6))]]], device=dev, dtype=torch.float64),
        torch.tensor([[[math.log(math.expm1(gp_6))]]], device=dev, dtype=torch.float64),
        torch.tensor([[[math.atanh(zeq_6)]]], device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.zeros(1, device=dev, dtype=torch.float64),
        torch.tensor([math.atanh(0.65)], device=dev, dtype=torch.float64),
        dt6,
    )
    rho_triton = 0.5 * (
        I2 + rx6[0, 0, 0].item() * sx + ry6[0, 0, 0].item() * sy + rz6[0, 0, 0].item() * sz
    )
    # Construct exact U(dt/2) and 8 Kraus operators M_a K_b
    v_vec = 0.5 * dt6 * np.array([wx6, wy6, wz6])
    th_v = float(np.linalg.norm(v_vec))
    n_hat = v_vec / th_v
    U_half = math.cos(0.5 * th_v) * I2 - 1j * math.sin(0.5 * th_v) * (
        n_hat[0] * sx + n_hat[1] * sy + n_hat[2] * sz
    )
    p_damp = 1.0 - math.exp(-g1_6 * dt6)
    q_eq = 0.5 * (1.0 + zeq_6)
    s_deph = math.exp(-gp_6 * dt6)
    K_gadc = [
        math.sqrt(q_eq) * np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - p_damp)]], dtype=np.complex128),
        math.sqrt(q_eq) * np.array([[0.0, math.sqrt(p_damp)], [0.0, 0.0]], dtype=np.complex128),
        math.sqrt(1.0 - q_eq) * np.array([[math.sqrt(1.0 - p_damp), 0.0], [0.0, 1.0]], dtype=np.complex128),
        math.sqrt(1.0 - q_eq) * np.array([[0.0, 0.0], [math.sqrt(p_damp), 0.0]], dtype=np.complex128),
    ]
    M_pdc = [
        math.sqrt(0.5 * (1.0 + s_deph)) * I2,
        math.sqrt(0.5 * (1.0 - s_deph)) * sz,
    ]
    rho_init6 = 0.5 * (I2 + 0.65 * sz)
    rho_kraus = np.zeros((2, 2), dtype=np.complex128)
    for M_op in M_pdc:
        for K_op in K_gadc:
            E_op = U_half @ M_op @ K_op @ U_half
            rho_kraus = rho_kraus + E_op @ rho_init6 @ E_op.conj().T
    p6_kraus_err = float(np.linalg.norm(rho_triton - rho_kraus, ord="fro"))

    return {
        "p1_min_eig": p1_min_eig,
        "p1_max_purity": p1_max_purity,
        "p1_t2_margin": p1_t2_margin,
        "p2_norm_drift": p2_norm_drift,
        "p2_vn_drift": p2_vn_drift,
        "p2_qsl_margin": p2_qsl_margin,
        "p3_strang_order": p3_strang_order,
        "p3_err_fine": p3_err_fine,
        "p3_gibbs_err": p3_gibbs_err,
        "p4_io_dcl1_max": p4_io_dcl1_max,
        "p4_io_dcrel_max": p4_io_dcrel_max,
        "p4_rabi_crel": p4_rabi_crel,
        "p5_dpi_max_increase": p5_dpi_max_increase,
        "p6_kraus_err": p6_kraus_err,
    }


def run_quantum_ramsey_tomography_benchmark(
    device: str = "cpu",
    n_train: int = 160,
    n_test: int = 40,
    seq_len: int = 48,
    steps: int = 280,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Non-Stationary Driven Open-System Ramsey/Rabi Tomography.

    Simulates exact 4-qubit Bloch trajectories via sub-stepped RK4 GKSL integration under
    time-varying Rabi pulses (Omega_x, Omega_y), detuning (Delta_z), and bursty dephasing
    syndrome spikes (gamma_phi). Models observe only the drive & syndrome control stream
    and must reconstruct the exact hidden quantum state Bloch vector (rx, ry, rz) at every step.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run run_quantum_ramsey_tomography_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20261209)
    n_tot = n_train + n_test
    n_q = 4
    dt = 0.18
    sub_steps = 8
    h = dt / sub_steps

    # Generate control pulses: [N, L, 4 * n_q] -> (ox, oy, oz, gphi_burst)
    t_grid = np.linspace(0.0, 1.0, seq_len)
    controls = np.zeros((n_tot, seq_len, 4 * n_q), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 3 * n_q), dtype=np.float32)

    g1_true = np.array([0.12, 0.18, 0.25, 0.15], dtype=np.float64)
    zeq_true = np.array([0.85, 0.70, 0.60, 0.80], dtype=np.float64)

    for i in range(n_tot):
        r = np.zeros((n_q, 3), dtype=np.float64)
        r[:, 2] = 0.90
        f1 = rng.uniform(1.0, 3.5, size=n_q)
        ph1 = rng.uniform(0.0, 2.0 * math.pi, size=n_q)
        amp_x = rng.uniform(0.5, 1.6, size=n_q)
        amp_y = rng.uniform(0.5, 1.6, size=n_q)
        det_0 = rng.uniform(-0.8, 0.8, size=n_q)
        burst_t = rng.integers(8, seq_len - 8, size=n_q)

        for t in range(seq_len):
            ox = amp_x * np.sin(2.0 * math.pi * f1 * t_grid[t] + ph1)
            oy = amp_y * np.cos(2.0 * math.pi * f1 * t_grid[t] + 0.5 * ph1)
            oz = det_0 + 0.4 * np.sin(4.0 * math.pi * t_grid[t])
            gp_burst = 0.08 + 1.8 * np.exp(-0.5 * ((t - burst_t) / 2.2) ** 2)
            controls[i, t, 0:n_q] = ox
            controls[i, t, n_q:2 * n_q] = oy
            controls[i, t, 2 * n_q:3 * n_q] = oz
            controls[i, t, 3 * n_q:4 * n_q] = gp_burst

            # Exact RK4 integration of continuous-time Bloch-Lindblad ODE
            g2 = 0.5 * g1_true + gp_burst
            def _rhs(state):
                drx = oy * state[:, 2] - oz * state[:, 1] - g2 * state[:, 0]
                dry = oz * state[:, 0] - ox * state[:, 2] - g2 * state[:, 1]
                drz = ox * state[:, 1] - oy * state[:, 0] - g1_true * (state[:, 2] - zeq_true)
                return np.stack([drx, dry, drz], axis=-1)

            for _ in range(sub_steps):
                k1 = _rhs(r)
                k2 = _rhs(r + 0.5 * h * k1)
                k3 = _rhs(r + 0.5 * h * k2)
                k4 = _rhs(r + h * k3)
                r = r + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            targets[i, t, :] = r.reshape(-1)

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12

    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_module: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(1234)
        enc = nn.Linear(4 * n_q, d_model).to(dev)
        dec = nn.Linear(d_model, 3 * n_q).to(dev)
        core = core_module.to(dev)
        opt = torch.optim.AdamW(
            list(enc.parameters()) + list(core.parameters()) + list(dec.parameters()),
            lr=1.5e-2,
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h_in = enc(X_tr)
            h_out, _ = core(h_in, use_triton=use_trit) if is_new else core(h_in)
            pred = dec(h_out)
            loss = F.mse_loss(pred, Y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(core.parameters()) + list(dec.parameters()), 2.0
            )
            opt.step()
            sched.step()
        with torch.no_grad():
            h_te = enc(X_te)
            h_out_te, _ = core(h_te, use_triton=use_trit) if is_new else core(h_te)
            pred_te = dec(h_out_te)
            mse = float(F.mse_loss(pred_te, Y_te).item())
            r2 = 1.0 - mse / y_var
        return {"test_mse": mse, "test_r2": r2}

    results: Dict[str, Dict[str, float]] = {}
    torch.manual_seed(42)
    results["legacy"] = _train_eval(
        QuantumResourcePhasingOp(QuantumResourcePhasingConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["incoherent_io"] = _train_eval(
        LindbladBlochResourceBlock(
            LindbladBlochResourceConfig(
                d_model=d_model, num_qubits=16, dt_step=dt, disable_coherent_drive=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_lindblad"] = _train_eval(
        LindbladBlochResourceBlock(
            LindbladBlochResourceConfig(
                d_model=d_model, num_qubits=16, dt_step=dt, disable_coherent_drive=False
            )
        ),
        is_new=True,
    )
    return results


_USAGE = (
    "usage: python -m hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators."
    "quantum_resource_phasing_operators [--allow-skip]"
)


def main(argv=None) -> int:
    """Run strict verification by default, or explicitly allow skipped Torch checks."""
    args = list(sys.argv[1:] if argv is None else argv)
    allow_skip = False
    for arg in args:
        if arg == "--allow-skip":
            allow_skip = True
        elif arg in ("-h", "--help"):
            print(_USAGE)
            print("--allow-skip  Run the NumPy subset and report skipped Torch checks.")
            return 0
        else:
            print(_USAGE, file=sys.stderr)
            print(
                f"quantum_resource_phasing_operators: error: unrecognized arguments: {arg}",
                file=sys.stderr,
            )
            return 2

    try:
        run_quantum_resource_phasing_verification_suite(strict=not allow_skip)
    except ImportError as exc:
        print(f"quantum_resource_phasing_operators: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
