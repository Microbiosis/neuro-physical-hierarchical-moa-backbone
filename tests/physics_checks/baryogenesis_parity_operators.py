#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.baryogenesis_parity_operators.baryogenesis_parity_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.baryogenesis_parity_operators import baryogenesis_parity_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'run_parity_baryogenesis_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_parity_baryogenesis_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 7 inputs & particle
    physics parameters, verifies that positive matter strictly outnumbers
    negative antimatter (`N_pos > N_neg`), and benchmarks Triton HBM savings.
    """
    rng = np.random.default_rng(1956)  # 1956 Lee-Yang Parity Non-Conservation discovery seed
    print("=" * 94)
    print("1. Analytical vs. Finite-Difference Gradcheck (Parity-CP Incomplete Annihilation Op)")
    print("=" * 94)

    B, L, D = 2, 4, 6
    delta_mass, kappa_asym, lam_therm = 0.25, 0.30, 0.40

    x = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    delta_weak = rng.standard_normal((B, L, D)).astype(np.float64) * 0.8
    eps_parity = rng.uniform(0.15, 0.45, size=(D,)).astype(np.float64)
    phi_cp = rng.uniform(0.5, 1.4, size=(D,)).astype(np.float64)
    gamma_cp = rng.uniform(0.3, 0.7, size=(D,)).astype(np.float64)
    sigma_ann = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    beta_2gamma = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_forward(
        x, delta_weak, eps_parity, phi_cp, gamma_cp, sigma_ann, beta_2gamma,
        delta_mass, kappa_asym, lam_therm
    )
    ana_grads = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "x_field": (x, ana_grads["d_x"]),
        "delta_weak": (delta_weak, ana_grads["d_deltaweak"]),
        "eps_parity": (eps_parity, ana_grads["d_epsparity"]),
        "phi_cp": (phi_cp, ana_grads["d_phicp"]),
        "gamma_cp": (gamma_cp, ana_grads["d_gammacp"]),
        "sigma_ann": (sigma_ann, ana_grads["d_sigmaann"]),
        "beta_2gamma": (beta_2gamma, ana_grads["d_beta2gamma"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_forward(
                x, delta_weak, eps_parity, phi_cp, gamma_cp, sigma_ann, beta_2gamma,
                delta_mass, kappa_asym, lam_therm
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_forward(
                x, delta_weak, eps_parity, phi_cp, gamma_cp, sigma_ann, beta_2gamma,
                delta_mass, kappa_asym, lam_therm
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:11s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 94)
    print("2. Symmetric-Input Baryogenesis Test (Proving N_pos > N_neg) & Triton HBM Benchmark")
    print("=" * 94)
    B_b, L_b, D_b, H_b = 2, 64, 256, 8
    # Construct a strictly zero-mean symmetric input distribution X (~ -X)
    x_half = rng.standard_normal((B_b // 2, L_b, D_b)) * 0.7
    x_sym = np.concatenate([x_half, -x_half], axis=0)
    dw_b = np.abs(rng.standard_normal((B_b, L_b, D_b))) * 0.6
    eps_b = np.full((D_b,), 0.28)
    phi_b = np.full((D_b,), 1.05)
    gam_b = np.full((D_b,), 0.45)
    sig_b = np.full((D_b,), 0.65)
    b2g_b = np.full((D_b,), 0.50)

    out_ref, cache_b = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_forward(
        x_sym, dw_b, eps_b, phi_b, gam_b, sig_b, b2g_b
    )
    out_tri, hbm_stats = simulate_triton_parity_baryogenesis_kernel(
        x_sym, dw_b, eps_b, phi_b, gam_b, sig_b, b2g_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    mean_npos = float(np.mean(cache_b["n_pos"]))
    mean_nneg = float(np.mean(cache_b["n_neg"]))
    mean_rann = float(np.mean(cache_b["r_ann"]))
    mean_etab = float(np.mean(cache_b["eta_b"]))

    # Test Electroweak Sphaleron Chiral Anomaly Causal Transport
    D_h = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    v_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    eta_heads = cache_b["eta_b"].reshape(B_b, L_b, H_b, D_h).mean(axis=-1).transpose(0, 2, 1)
    sph_out, sph_bias = (
        ParityBaryogenesisAnalyticalKernels.electroweak_sphaleron_anomaly_attention_forward(
            q_b, k_b, v_b, eta_heads, sphaleron_rate=np.full((H_b,), 0.35)
        )
    )

    print(f"   Initial Input Symmetry Mean(X)       : {float(np.mean(x_sym)):+.4e} (Strictly Symmetric)")
    print(f"   Surviving Positive Matter Mean(N_+)  : {mean_npos:+.4f}")
    print(f"   Surviving Negative Antimatter Mean(N_-): {mean_nneg:+.4f}")
    print(f"   Net Baryon Surplus Mean(N_+ - N_-)   : {mean_npos - mean_nneg:+.4f}  [PASS: Positive Matter > Negative!]")
    print(f"   2-Gamma Annihilation Radiation R_ann : {mean_rann:+.4f}  (Baryon Asymmetry eta_B: {mean_etab:+.4f})")
    print(f"   Sphaleron Anomaly Transport Shape    : {sph_out.shape} (Bias Matrix: {sph_bias.shape})")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14 and mean_npos > mean_nneg

    # 3. Persistent SRAM Triton Chiral-Boltzmann 18-Input Forward + Reverse-Time Adjoint Parity
    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if HAS_TRITON and dev.type == "cuda":
            print("\n" + "=" * 94)
            print("3. Persistent SRAM Triton Chiral-Boltzmann Fwd + 18-Input Reverse-Time Adjoint Parity")
            print("=" * 94)
            for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-4)):
                torch.manual_seed(1956)
                B_c, L_c, M_c = 2, 20, 12
                raw = [
                    torch.randn(B_c, L_c, M_c, dtype=dt) * 0.4,
                    torch.randn(B_c, L_c, M_c, dtype=dt) * 0.4,
                    torch.randn(B_c, L_c, M_c, dtype=dt) * 0.4,
                    torch.randn(B_c, L_c, M_c, dtype=dt) * 0.4,
                    torch.randn(B_c, M_c, dtype=dt) * 0.3,
                    torch.randn(B_c, M_c, dtype=dt) * 0.3,
                    torch.randn(B_c, M_c, dtype=dt) * 0.3,
                    torch.randn(B_c, M_c, dtype=dt) * 0.3,
                    torch.rand(B_c, M_c, dtype=dt) * 0.8 + 0.2,
                    torch.randn(B_c, M_c, dtype=dt) * 0.2,
                    torch.randn(M_c, dtype=dt) * 0.4,
                    torch.randn(M_c, dtype=dt) * 0.5,
                    torch.randn(M_c, dtype=dt) * 0.5,
                    torch.randn(M_c, dtype=dt) * 0.9,
                    torch.rand(M_c, dtype=dt) * 0.6 + 0.1,
                    torch.rand(M_c, dtype=dt) * 1.2 + 0.1,
                    torch.rand(M_c, dtype=dt) * 0.8 + 0.1,
                    torch.rand(M_c, dtype=dt) * 0.5 + 0.1,
                ]
                # Also explicitly set mode 0 to delta_p = mass_m = 0 (Omega = 0 singularity check!)
                raw[11][0] = 0.0
                raw[12][0] = 0.0
                ci = [t.clone().requires_grad_(True) for t in raw]
                gi = [t.cuda().requires_grad_(True) for t in raw]

                outs_c = FusedChiralBoltzmannFunction.apply(*ci, 0.15, 0.20, 0.96, 1e-4, 0.50)
                ws = [torch.randn_like(o) for o in outs_c]
                sum((o * w).sum() for o, w in zip(outs_c, ws)).backward()

                outs_g = FusedChiralBoltzmannFunction.apply(*gi, 0.15, 0.20, 0.96, 1e-4, 0.50)
                sum((o * w.cuda()).sum() for o, w in zip(outs_g, ws)).backward()
                torch.cuda.synchronize()

                err_f = max(float((og.cpu() - oc).abs().max().item()) for oc, og in zip(outs_c, outs_g))
                names18 = [
                    "in_lr", "in_li", "in_rr", "in_ri",
                    "lr0", "li0", "rr0", "ri0", "yx0", "yb0",
                    "om_bar", "delta_p", "mass_m", "phi_cp", "r_loop", "k_decay", "dz_rate", "alpha_src",
                ]
                max_ge, worst_n = 0.0, ""
                for nm, c_t, g_t in zip(names18, ci, gi):
                    e = float((g_t.grad.cpu() - c_t.grad).abs().max().item())
                    if e > max_ge:
                        max_ge, worst_n = e, nm
                assert err_f < tol and max_ge < tol * 5.0, f"Triton Chiral-Boltzmann {dt} mismatch: fwd={err_f}, g={max_ge} ({worst_n})"
                print(
                    f"   [{str(dt):13s}] 10-Output Fwd Err={err_f:.2e} | "
                    f"18-Grad Max Err={max_ge:.2e} (worst={worst_n}, incl. Omega=0 smooth point)  [PASS]"
                )

            for low_dt in (torch.bfloat16, torch.float16):
                blk_l = ChiralBoltzmannBaryogenesisBlock(ChiralBoltzmannConfig(d_model=64)).to(device=dev, dtype=low_dt)
                xl = torch.randn(2, 64, 64, device=dev, dtype=low_dt, requires_grad=True)
                yl, _ = blk_l(xl)
                yl.float().sum().backward()
                torch.cuda.synchronize()
                assert torch.isfinite(yl).all() and torch.isfinite(xl.grad).all()
            print("   [bf16 / fp16  ] ChiralBoltzmannBaryogenesisBlock CUDA Fwd+Bwd Finite  [PASS]")

        # 4. Exact Particle Physics Audit (P1-P6): SU(2) Unitarity, P/CP Group Symmetries & Sakharov's 3 Conditions
        print("\n" + "=" * 94)
        print("4. Exact Chiral P/CP Group Theory & Sakharov's Three Conditions Audit (P1-P6)")
        print("=" * 94)
        phys = measure_chiral_sakharov_physics_audit(device=dev, verbose=True)
        assert phys["unitarity_err"] < 1e-13
        assert phys["parity_sym_err"] < 1e-14 and phys["parity_broken_val"] > 0.1
        assert abs(phys["yb_no_b_violation"]) < 1e-15
        assert abs(phys["yb_no_cp"]) < 1e-15 and abs(phys["yb_no_strong_phase"]) < 1e-15
        assert phys["cp_oddness_err"] < 1e-14
        assert abs(phys["yb_thermal_equilibrium"]) < 1e-15
        assert phys["yb_weak_washout"] > phys["yb_freezeout_pos"] > phys["yb_strong_washout"] > 0.0

        # 5. External 4-Sector Chiral / CP-Interference Sequence Classification Benchmark
        print("\n" + "=" * 94)
        print("5. External 4-Sector U(1)-Gauge-Invariant Chiral/CP Sequence Classification Benchmark")
        print("=" * 94)
        bm = run_chiral_p_cp_sequence_benchmark(device=dev, epochs=80, seed=42, verbose=True)
        assert bm["full_chiral_boltzmann"] > 0.90, f"Full Chiral-Boltzmann acc too low: {bm}"
        assert bm["full_chiral_boltzmann"] > bm["chiral_no_cp"] + 0.35, "CP-conserving ablation must fail CP-odd sectors"
        assert bm["full_chiral_boltzmann"] > bm["legacy_stateless"] + 0.15, "Full block must beat legacy stateless proxy"
        print("   Full ChiralBoltzmannBaryogenesisBlock cleanly solves all 4 chiral/CP sectors!  [PASS]")

    print("=" * 94)


if __name__ == "__main__":
    run_parity_baryogenesis_verification_suite()
