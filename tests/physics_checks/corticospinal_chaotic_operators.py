#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators.corticospinal_chaotic_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators import corticospinal_chaotic_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'run_corticospinal_chaotic_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_corticospinal_chaotic_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 7 inputs & chaotic-constraint
    parameters, verifies Triton tile simulator parity, and profiles phase-space
    volume contraction & Casimir manifold bounds.
    """
    rng = np.random.default_rng(2026)
    print("=" * 94)
    print("1. Analytical vs. Finite-Difference Gradcheck (Cortico-Bulbo-Spinal Chaotic Manifold Op)")
    print("=" * 94)

    B, L, D = 2, 4, 6
    dt_step, beta_damp, lambda_con = 0.15, 0.45, 0.35

    u_cort = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    v_bulb = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    w_spin = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    sigma_cbs = rng.uniform(0.8, 1.5, size=(D,)).astype(np.float64)
    rho_gain = rng.uniform(1.2, 2.0, size=(D,)).astype(np.float64)
    gamma_nl = rng.uniform(0.7, 1.4, size=(D,)).astype(np.float64)
    kappa_ctrl = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_forward(
        u_cort, v_bulb, w_spin, sigma_cbs, rho_gain, gamma_nl, kappa_ctrl,
        dt_step, beta_damp, lambda_con
    )
    ana_grads = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "u_cort": (u_cort, ana_grads["d_ucort"]),
        "v_bulb": (v_bulb, ana_grads["d_vbulb"]),
        "w_spin": (w_spin, ana_grads["d_wspin"]),
        "sigma_cbs": (sigma_cbs, ana_grads["d_sigma"]),
        "rho_gain": (rho_gain, ana_grads["d_rho"]),
        "gamma_nl": (gamma_nl, ana_grads["d_gammanl"]),
        "kappa_ctrl": (kappa_ctrl, ana_grads["d_kappactrl"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_forward(
                u_cort, v_bulb, w_spin, sigma_cbs, rho_gain, gamma_nl, kappa_ctrl,
                dt_step, beta_damp, lambda_con
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_forward(
                u_cort, v_bulb, w_spin, sigma_cbs, rho_gain, gamma_nl, kappa_ctrl,
                dt_step, beta_damp, lambda_con
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 94)
    print("2. Multivariable High-Constraint Chaotic Trajectory, Delay Loop & Triton HBM Benchmark")
    print("=" * 94)
    B_b, L_b, D_b, H_b = 2, 64, 256, 8
    uc_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    vb_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    ws_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    sig_b = np.full((D_b,), 1.20)
    rho_b = np.full((D_b,), 1.60)
    gam_b = np.full((D_b,), 1.10)
    kap_b = np.full((D_b,), 0.50)

    out_ref, cache_b = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_forward(
        uc_b, vb_b, ws_b, sig_b, rho_b, gam_b, kap_b
    )
    out_tri, hbm_stats = simulate_triton_corticospinal_chaotic_kernel(
        uc_b, vb_b, ws_b, sig_b, rho_b, gam_b, kap_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    # Test Bidirectional Axonal Conduction-Delay Loop Attention
    D_h = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    v_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    delays_b = np.linspace(1.0, 6.0, H_b)
    lyap_b = np.full((H_b,), 0.30)
    loop_out, delay_kern = (
        CorticospinalChaoticAnalyticalKernels.bidirectional_corticospinal_delay_attention_forward(
            q_b, k_b, v_b, delays_b, lyap_b
        )
    )

    print(f"   Chaotic Manifold Projected Shape     : {out_tri.shape}")
    print(f"   Bidirectional Delay-Loop Attn Shape  : {loop_out.shape} (Delay Kernel: {delay_kern.shape})")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean Phase-Space Divergence tr(J)    : {float(np.mean(cache_b['local_div'])):.4f}  [Dissipative < 0]")
    print(f"   Mean Casimir Ellipsoid Retraction M  : {float(np.mean(cache_b['m_con'])):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14 and float(np.mean(cache_b["local_div"])) < 0.0

    # 3. Persistent Triton DDE Forward + Exact Reverse-Time Delay Adjoint Parity Audit
    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if HAS_TRITON and dev.type == "cuda":
            print("\n" + "=" * 94)
            print("3. Persistent SRAM Triton DDE Fwd + 13-Input Reverse-Time Delay Adjoint Exact Parity")
            print("=" * 94)
            for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-4)):
                torch.manual_seed(2026)
                B_d, L_d, D_d = 2, 24, 36
                iu = torch.randn(B_d, L_d, D_d, dtype=dt) * 0.4
                iv = torch.randn(B_d, L_d, D_d, dtype=dt) * 0.4
                iw = torch.randn(B_d, L_d, D_d, dtype=dt) * 0.4
                u0 = torch.randn(B_d, D_d, dtype=dt) * 0.3
                v0 = torch.randn(B_d, D_d, dtype=dt) * 0.3
                w0 = torch.randn(B_d, D_d, dtype=dt) * 0.3
                a_b = torch.full((D_d,), 0.18, dtype=dt) + 0.05 * torch.randn(D_d, dtype=dt)
                b_s = torch.full((D_d,), 0.08, dtype=dt) + 0.03 * torch.randn(D_d, dtype=dt)
                c_b = torch.full((D_d,), 2.4, dtype=dt) + 0.2 * torch.randn(D_d, dtype=dt)
                k_t = torch.full((D_d,), 0.25, dtype=dt) + 0.05 * torch.randn(D_d, dtype=dt)
                g_a = torch.full((D_d,), 0.22, dtype=dt) + 0.05 * torch.randn(D_d, dtype=dt)
                # Non-integer fractional delays strictly inside (1.1, 9.9) to test exact d_tau!
                tau_p = torch.linspace(1.35, 8.75, D_d, dtype=dt)
                tau_a = torch.linspace(1.65, 7.45, D_d, dtype=dt)

                raw_inputs = [iu, iv, iw, u0, v0, w0, a_b, b_s, c_b, k_t, g_a, tau_p, tau_a]
                cpu_in = [t.clone().requires_grad_(True) for t in raw_inputs]
                gpu_in = [t.cuda().requires_grad_(True) for t in raw_inputs]

                w_out = torch.randn(B_d, L_d, D_d, dtype=dt)
                w_ut = torch.randn(B_d, D_d, dtype=dt)
                w_vt = torch.randn(B_d, D_d, dtype=dt)
                w_wt = torch.randn(B_d, D_d, dtype=dt)

                oc, utc, vtc, wtc = FusedDelayedCorticospinalDDEFunction.apply(
                    *cpu_in, 0.12, 1e-2, 10.0, 0.10
                )
                ((oc * w_out).sum() + (utc * w_ut).sum() + (vtc * w_vt).sum() + (wtc * w_wt).sum()).backward()

                og, utg, vtg, wtg = FusedDelayedCorticospinalDDEFunction.apply(
                    *gpu_in, 0.12, 1e-2, 10.0, 0.10
                )
                ((og * w_out.cuda()).sum() + (utg * w_ut.cuda()).sum() + (vtg * w_vt.cuda()).sum() + (wtg * w_wt.cuda()).sum()).backward()
                torch.cuda.synchronize()

                err_fwd = max(
                    float((og.cpu() - oc).abs().max().item()),
                    float((utg.cpu() - utc).abs().max().item()),
                    float((vtg.cpu() - vtc).abs().max().item()),
                    float((wtg.cpu() - wtc).abs().max().item()),
                )
                names13 = ["iu", "iv", "iw", "u0", "v0", "w0", "a", "b", "c", "k_tdas", "g_axon", "tau_p", "tau_a"]
                max_gerr, worst_n = 0.0, ""
                for nm, ci, gi in zip(names13, cpu_in, gpu_in):
                    e = float((gi.grad.cpu() - ci.grad).abs().max().item())
                    if e > max_gerr:
                        max_gerr, worst_n = e, nm
                assert err_fwd < tol and max_gerr < tol * 5.0, (
                    f"Triton DDE {dt} parity fail: fwd={err_fwd}, max_g={max_gerr} ({worst_n})"
                )
                print(
                    f"   [{str(dt):13s}] 4-Output Fwd Err={err_fwd:.2e} | "
                    f"13-Grad Max Err={max_gerr:.2e} (worst={worst_n}, incl. d_tau_p & d_tau_a)  [PASS]"
                )

            # Verify bf16/fp16 finiteness on DelayedCorticospinalChaoticODEBlock
            for low_dt in (torch.bfloat16, torch.float16):
                blk_l = DelayedCorticospinalChaoticODEBlock(
                    DelayedCorticospinalODEConfig(d_model=64)
                ).to(device=dev, dtype=low_dt)
                xl = torch.randn(2, 64, 64, device=dev, dtype=low_dt, requires_grad=True)
                yl, _ = blk_l(xl)
                yl.float().sum().backward()
                torch.cuda.synchronize()
                assert torch.isfinite(yl).all() and torch.isfinite(xl.grad).all()
            print("   [bf16 / fp16  ] DelayedCorticospinalChaoticODEBlock CUDA Fwd+Bwd Finite  [PASS]")

        # 4. Autonomous Physics Audit: Benettin LLE & 4-Way Pyragas TDAS Non-Invasive UPO Locking
        print("\n" + "=" * 94)
        print("4. Autonomous Chaos (Benettin LLE > 0) & Real Pyragas TDAS Non-Invasive UPO Locking Audit")
        print("=" * 94)
        phys = measure_corticospinal_lyapunov_and_pyragas_tdas(verbose=True)
        assert phys["autonomous_chaos"]["lle"] > 0.05, f"Expected chaos LLE > 0.05, got {phys['autonomous_chaos']['lle']}"
        assert phys["instantaneous_damping"]["osc_std"] < 1.0, "Instantaneous damping should invasively crush oscillation"
        assert phys["wrong_delay"]["osc_std"] < 0.1, "Half-period wrong delay should induce amplitude death"
        assert phys["true_pyragas_tdas"]["osc_std"] > 4.5, "True Pyragas TDAS must preserve natural oscillation"
        assert phys["true_pyragas_tdas"]["upo_err"] < 0.01, f"True Pyragas UPO err too high: {phys['true_pyragas_tdas']['upo_err']}"
        assert phys["true_pyragas_tdas"]["ctrl_rms"] < 2e-3, f"True Pyragas control not non-invasive: {phys['true_pyragas_tdas']['ctrl_rms']}"
        upo_ratio = phys["autonomous_chaos"]["upo_err"] / max(phys["true_pyragas_tdas"]["upo_err"], 1e-12)
        print(f"   Pyragas Non-Invasive UPO Error Suppression: {upo_ratio:.1f}x reduction (while preserving OscStd={phys['true_pyragas_tdas']['osc_std']:.2f})  [PASS]")

        # 5. Dual External Delayed Control Benchmarks (Mackey-Glass Impulse + Long-Delay tau*=20 Reflex)
        print("\n" + "=" * 94)
        print("5. External Delayed Control Benchmarks (Mackey-Glass Impulse + Broadband tau*=20 Reflex)")
        print("=" * 94)
        ctrl = run_delayed_corticospinal_control_benchmark(device=dev, epochs=140, seed=42, verbose=True)
        assert ctrl["delayed_dde"]["impulse_recovery_mse"] < ctrl["stateless_1step"]["impulse_recovery_mse"] * 0.5
        assert ctrl["delayed_dde"]["long_delay_reflex_mse"] < ctrl["ode_no_delay"]["long_delay_reflex_mse"] * 0.70
        assert ctrl["delayed_dde"]["long_delay_reflex_mse"] < ctrl["stateless_1step"]["long_delay_reflex_mse"] * 0.35
        print("   DelayedCorticospinalChaoticODEBlock decisively beats stateless & zero-delay baselines!  [PASS]")

    print("=" * 94)


if __name__ == "__main__":
    run_corticospinal_chaotic_verification_suite()
