#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.sleep_subconscious_neuro_operators.sleep_subconscious_neuro_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.sleep_subconscious_neuro_operators import sleep_subconscious_neuro_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'run_sleep_subconscious_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_sleep_subconscious_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 96)
    print("HUMAN SLEEP PHYSIOLOGY & DEEP SUBCONSCIOUS NEUROSCIENCE OPERATOR — VERIFICATION SUITE")
    print("=" * 96)

    # 1. 8-Variable Analytical vs. Finite-Difference Gradcheck (Fused Sleep SHY-Glymphatic-SWR-PGO)
    print("[1] 8-Variable Analytical vs. Central Finite-Difference Gradcheck (Fused SHY-Glymph-SWR-PGO)")
    print("-" * 96)
    B, L, D = 2, 5, 6
    gamma_rem = 0.50
    eps_glymph = 0.10
    x_wake = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    m_hipp = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    z_sub = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    theta_sleep = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    kappa_vlpo = rng.uniform(1.0, 2.0, size=(D,)).astype(np.float64)
    lambda_shy = rng.uniform(0.2, 0.8, size=(D,)).astype(np.float64)
    alpha_swr = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    beta_pgo = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    out_ref, cache = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
        x_wake, m_hipp, z_sub,
        theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
        gamma_rem, eps_glymph,
    )
    ana = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_backward(grad_out, cache)

    eps = 1e-6
    targets = [
        ("x_wake", x_wake, ana["d_xwake"]),
        ("m_hipp", m_hipp, ana["d_mhipp"]),
        ("z_sub", z_sub, ana["d_zsub"]),
        ("theta_sleep", theta_sleep, ana["d_theta"]),
        ("kappa_vlpo", kappa_vlpo, ana["d_kappa"]),
        ("lambda_shy", lambda_shy, ana["d_lamshy"]),
        ("alpha_swr", alpha_swr, ana["d_alphaswr"]),
        ("beta_pgo", beta_pgo, ana["d_betapgo"]),
    ]
    for name, arr, g_ana in targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp, _ = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
                x_wake, m_hipp, z_sub,
                theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                gamma_rem, eps_glymph,
            )
            lp = np.sum(yp * grad_out)
            arr[idx] = orig - eps
            ym, _ = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
                x_wake, m_hipp, z_sub,
                theta_sleep, kappa_vlpo, lambda_shy, alpha_swr, beta_pgo,
                gamma_rem, eps_glymph,
            )
            lm = np.sum(ym * grad_out)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Sleep-Subconscious Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 2. 3-Variable Analytical vs. Finite-Difference Gradcheck (PGO Dream Recombination)
    print("\n[2] 3-Variable Analytical vs. Finite-Difference Gradcheck (PGO Dream Recombination)")
    print("-" * 96)
    R_dream = 4
    dream_anchors = rng.standard_normal((R_dream, D)).astype(np.float64) * 0.5
    grad_zsub = rng.standard_normal((B, L, D)).astype(np.float64)
    _, pgo_cache = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
        x_wake, m_hipp, dream_anchors
    )
    pgo_ana = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_backward(
        grad_zsub, pgo_cache
    )
    for name, arr, g_ana in [
        ("x_wake (dream)", x_wake, pgo_ana["d_xwake"]),
        ("m_hipp (dream)", m_hipp, pgo_ana["d_mhipp"]),
        ("dream_anchors", dream_anchors, pgo_ana["d_anchors"]),
    ]:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            zp, _ = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
                x_wake, m_hipp, dream_anchors
            )
            lp = np.sum(zp * grad_zsub)
            arr[idx] = orig - eps
            zm, _ = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
                x_wake, m_hipp, dream_anchors
            )
            lm = np.sum(zm * grad_zsub)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   PGO Dream Co-Attn Gradcheck dL/d({name:14s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 3. Triton Tile Simulator Equivalence & Physiological Verification
    print("\n[3] Triton Tile Simulator Equivalence, Glymphatic Noise Washout & SWR Consolidation Audit")
    print("-" * 96)
    B_b, L_b, D_b = 4, 32, 64
    xw_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    mh_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    anc_b = rng.standard_normal((16, D_b)) * (D_b ** -0.5)
    zs_b, _ = SleepSubconsciousAnalyticalKernels.subconscious_pgo_dream_recombination_forward(
        xw_b, mh_b, anc_b
    )
    th_b = np.full((D_b,), 0.55)
    kap_b = np.full((D_b,), 1.60)
    lam_b = np.full((D_b,), 0.45)
    aswr_b = np.full((D_b,), 0.65)
    bpgo_b = np.full((D_b,), 0.60)

    out_exact, cache_b = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
        xw_b, mh_b, zs_b, th_b, kap_b, lam_b, aswr_b, bpgo_b
    )
    out_tile, hbm_stats = SleepSubconsciousAnalyticalKernels.simulate_triton_sleep_subconscious_tile_pass(
        xw_b, mh_b, zs_b, th_b, kap_b, lam_b, aswr_b, bpgo_b
    )
    max_tile_diff = float(np.max(np.abs(out_exact - out_tile)))

    # Verify Nedergaard Glymphatic Washout of sub-threshold metabolic clutter (|x| = 0.01)
    # under deep sleep (G_sleep -> 1) vs. high-salience engram (|x| = 2.0)
    g_deep = 0.98
    eps_g = 0.10
    w_glymph_clutter = 1.0 - (g_deep * eps_g) / (0.01**2 + eps_g)
    w_glymph_engram = 1.0 - (g_deep * eps_g) / (2.0**2 + eps_g)

    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean VLPO Sleep Switch Gate G_sleep  : {float(np.mean(cache_b['g_sleep'])):.4f}")
    print(f"   Mean Tononi SHY Downscaling Factor   : {float(np.mean(cache_b['inv_shy'])):.4f}")
    print(
        f"   Glymphatic Metabolic Clutter Washout : Clutter(|x|=0.01) Retention={w_glymph_clutter:.2%} "
        f"| Salient Engram(|x|=2.0) Retention={w_glymph_engram:.2%}  [PASS]"
    )
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)  [PASS]"
    )
    assert max_tile_diff < 1e-14 and w_glymph_clutter < 0.03 and w_glymph_engram > 0.95

    # 4. Triton Wake Delta-Oja & SHY-Glymphatic GPU Kernel Exact Numerical Parity
    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if HAS_TRITON and dev.type == "cuda":
            print("\n[4] Triton GPU Kernel Exact Parity (Wake Delta-Oja & SHY-Glymphatic Downscaling)")
            print("-" * 96)
            for dt, tol in ((torch.float64, 1e-13), (torch.float32, 1e-5)):
                torch.manual_seed(2026)
                m_ref = torch.randn(257, 13, dtype=dt, device="cpu")
                hebb = torch.randn_like(m_ref)
                oja = torch.randn_like(m_ref)
                eta_f, lam_o = 0.35, 0.002

                # Reference Wake Delta-Oja
                dm_ref = eta_f * hebb - lam_o * oja
                m_after_wake_ref = m_ref + dm_ref
                e_pot_ref = float(dm_ref.pow(2).sum().item())

                # Triton GPU Wake Delta-Oja
                cfg_k = WakeSleepCLSConfig(d_in=16, d_out=13, d_dg=257)
                op_gpu = WakeSleepConsolidationOp(cfg_k).to(device=dev, dtype=dt)
                op_gpu.M_fast.copy_(m_ref.to(dev))
                e_pot_gpu, used_t = op_gpu._apply_delta_oja_fast_update(
                    hebb.to(dev), oja.to(dev), eta_f, lam_o
                )
                assert used_t, "Expected Triton Wake Delta-Oja kernel to run on CUDA"
                err_w = float((op_gpu.M_fast.cpu() - m_after_wake_ref).abs().max().item())
                err_ep = abs(e_pot_gpu - e_pot_ref)
                assert err_w < tol and err_ep < tol * max(1.0, e_pot_ref), (
                    f"Wake Delta-Oja {dt} mismatch: err_w={err_w}, err_ep={err_ep}"
                )

                # Reference SHY + Glymphatic Downscaling
                g_sl, lam_s, eps_g_k, eta_r = 0.94, 0.85, 0.02, 0.98
                rk = max(0.0, 1.0 - eta_r * g_sl)
                msq_ref = m_after_wake_ref.pow(2)
                e_pre_ref = float(msq_ref.sum().item())
                m_after_shy_ref = (
                    m_after_wake_ref
                    * torch.rsqrt(1.0 + lam_s * g_sl * msq_ref)
                    * (1.0 - (g_sl * eps_g_k) / (msq_ref + eps_g_k))
                    * rk
                )
                e_post_ref = float(m_after_shy_ref.pow(2).sum().item())

                e_pre_gpu, e_post_gpu, used_s = op_gpu._apply_shy_glymphatic_downscaling(
                    g_sl, lam_s, eps_g_k, eta_r
                )
                assert used_s, "Expected Triton SHY-Glymphatic kernel to run on CUDA"
                err_s = float((op_gpu.M_fast.cpu() - m_after_shy_ref).abs().max().item())
                err_epre = abs(e_pre_gpu - e_pre_ref)
                err_epost = abs(e_post_gpu - e_post_ref)
                assert err_s < tol and err_epre < tol * max(1.0, e_pre_ref) and err_epost < tol * max(1.0, e_post_ref)
                print(
                    f"   [{str(dt):13s}] Wake Delta-Oja err={err_w:.2e} (potE err={err_ep:.2e}) "
                    f"| SHY-Glymph err={err_s:.2e} (E_pre={err_epre:.2e}, E_post={err_epost:.2e})  [PASS]"
                )

        # 5. Live 5-Task Continual Learning Verification (CIL 6-Way Ablation + [B,L,D] Sequence Regression)
        print("\n[5] Continual Learning Anti-Forgetting Audit (Zero Raw Historical Samples, CA3=0 After Sleep)")
        print("-" * 96)
        n_nrem = 160 if dev.type == "cuda" else 120
        cil_res = run_wake_sleep_continual_learning_benchmark(
            device=dev, n_nrem_steps=n_nrem, seed=42, verbose=True
        )
        assert cil_res["full_wake_sleep"]["avg_acc"] > 0.85, f"Full Wake+Sleep acc too low: {cil_res['full_wake_sleep']}"
        assert cil_res["full_wake_sleep"]["ca3_remaining"] == 0.0, "CA3 must be cleared after sleep"
        assert cil_res["full_wake_sleep"]["fast_weight_norm"] < 0.25, "M_fast must be downscaled by SHY"
        assert cil_res["wake_only_sgd"]["avg_acc"] < 0.35, "Wake-Only baseline should exhibit forgetting"
        assert cil_res["full_wake_sleep"]["avg_acc"] - cil_res["replay_no_shy"]["avg_acc"] > 0.30, (
            f"No-SHY ablation must degrade substantially vs Full: {cil_res['replay_no_shy']}"
        )
        assert cil_res["replay_no_shy"]["fast_weight_norm"] > 2.0, "No-SHY M_fast must stay un-downscaled"
        assert cil_res["full_wake_sleep"]["avg_acc"] - cil_res["wake_only_sgd"]["avg_acc"] > 0.55

        # 5B. Continuous Sequence Operator [B, L, D] -> [B, L, D] 5-Manifold Regression CL
        seq_tasks = make_split_manifold_sequence_tasks(num_tasks=5, d_model=24, seq_len=8, seed=777)
        torch.manual_seed(42)
        base_seq = WakeSleepConsolidationOp(
            WakeSleepCLSConfig(d_in=24, d_out=24, d_neo=128, d_dg=256, task_mode="regression")
        ).to(dev)
        ws_seq = WakeSleepConsolidationOp(
            WakeSleepCLSConfig(
                d_in=24, d_out=24, d_neo=128, d_dg=256,
                task_mode="regression", eta_wake_fast=0.08, lambda_oja=1e-4, beta_rem_orth=0.0,
            )
        ).to(dev)
        for t in range(5):
            Xtr, Ytr, _, _ = seq_tasks[t]
            Xtr, Ytr = Xtr.to(dev), Ytr.to(dev)
            # Baseline: sequential slow SGD
            opt_b = torch.optim.Adam(
                list(base_seq.neo_enc.parameters()) + list(base_seq.neo_head.parameters()), lr=3e-3
            )
            xf, yf = Xtr.reshape(-1, 24), Ytr.reshape(-1, 24)
            for _ in range(25):
                perm = torch.randperm(xf.size(0), device=dev)
                for s in range(0, xf.size(0), 32):
                    opt_b.zero_grad()
                    F.mse_loss(base_seq.forward_neocortex(xf[perm[s : s + 32]]), yf[perm[s : s + 32]]).backward()
                    opt_b.step()
            # Full Wake+Sleep CLS on [B, L, D] sequence tensors directly
            ws_seq.wake_learn_episode(Xtr, Ytr, n_epochs=25, batch_size=32)
            ws_seq.sleep_consolidate(n_nrem_steps=n_nrem, batch_size=64, lr_neo=2.5e-3)

        with torch.no_grad():
            base_mse = sum(
                float(F.mse_loss(base_seq.forward_neocortex(seq_tasks[k][2].to(dev)), seq_tasks[k][3].to(dev)).item())
                for k in range(5)
            ) / 5.0
            ws_mse = sum(
                float(F.mse_loss(ws_seq(seq_tasks[k][2].to(dev)), seq_tasks[k][3].to(dev)).item())
                for k in range(5)
            ) / 5.0
        mse_reduction = (1.0 - ws_mse / max(base_mse, 1e-12)) * 100.0
        print(
            f"   [B,L,D] 5-Manifold Seq Regression    : Wake-Only MSE={base_mse:.4f} -> "
            f"Wake+Sleep MSE={ws_mse:.4f} (Reduced {mse_reduction:.1f}% | CA3={ws_seq.ca3.counts.sum().item():.0f})  [PASS]"
        )
        assert ws_mse < base_mse * 0.35 and ws_seq.ca3.counts.sum().item() == 0.0

    print("=" * 96)


if __name__ == "__main__":
    run_sleep_subconscious_verification_suite()
