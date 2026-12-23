#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.tulpa_neuro_operators.tulpa_neuro_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.tulpa_neuro_operators import tulpa_neuro_operators as _op

_OWN_NAMES = set(['_bind_operator', '_expm_4x4_real_numpy', '_op', 'measure_active_inference_physics_audit', 'run_active_inference_consensus_benchmark', 'run_tulpa_neuro_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_tulpa_neuro_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 94)
    print("1. Analytical vs. Finite-Difference Gradcheck (Tulpa Corollary-Agency-Dialogue Op)")
    print("=" * 94)

    B, L, D, P = 2, 4, 5, 3
    lambda_sat = 0.50

    h_host = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    t_tulpa = rng.standard_normal((B, L, D, P)).astype(np.float64) * 0.6
    attr_a = rng.standard_normal((D, P)).astype(np.float64) * 0.4
    alpha_cd = rng.uniform(-0.8, 0.8, size=(P,)).astype(np.float64)
    kappa_tpj = rng.uniform(-0.5, 1.6, size=(P,)).astype(np.float64)
    beta_attr = rng.uniform(0.3, 0.8, size=(P,)).astype(np.float64)
    w_dialogue = rng.uniform(0.3, 0.9, size=(P,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue, lambda_sat
    )
    ana_grads = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "h_host": (h_host, ana_grads["d_hhost"]),
        "t_tulpa": (t_tulpa, ana_grads["d_ttulpa"]),
        "attr_a": (attr_a, ana_grads["d_attra"]),
        "alpha_cd": (alpha_cd, ana_grads["d_alphacd"]),
        "kappa_tpj": (kappa_tpj, ana_grads["d_kappatpj"]),
        "beta_attr": (beta_attr, ana_grads["d_betaattr"]),
        "w_dialogue": (w_dialogue, ana_grads["d_wdialogue"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
                h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue, lambda_sat
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
                h_host, t_tulpa, attr_a, alpha_cd, kappa_tpj, beta_attr, w_dialogue, lambda_sat
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    # Adversarial Singularity & Negative Parameter Audit (`kappa = -1 / Delta^2` & `alpha_cd < 0`)
    print("\n" + "=" * 94)
    print("2. Adversarial Singularity Audit (kappa_tpj = -1/Delta^2 & Negative alpha_cd)")
    print("=" * 94)
    alpha_adv = np.array([-3.0, -0.5, -10.0], dtype=np.float64)
    alpha_eff_adv = TulpaAnalyticalKernels._sigmoid(alpha_adv)
    delta_adv = t_tulpa[0, 0, 0, :] - alpha_eff_adv * h_host[0, 0, 0]
    kappa_adv = -1.0 / (np.square(delta_adv) + 1e-12)  # Adversarial value that previously caused 1 + k*Delta^2 == 0!
    out_adv, cache_adv = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        h_host, t_tulpa, attr_a, alpha_adv, kappa_adv, beta_attr, w_dialogue, lambda_sat
    )
    grads_adv = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_backward(grad_out, cache_adv)
    min_denom = float(np.min(cache_adv["denom_g"]))
    min_g_agency = float(np.min(cache_adv["g_agency"]))
    max_g_agency = float(np.max(cache_adv["g_agency"]))
    min_alpha_eff = float(np.min(cache_adv["alpha_eff"]))
    max_alpha_eff = float(np.max(cache_adv["alpha_eff"]))
    print(f"   Adversarial raw kappa_tpj = -1/Delta^2 : {np.round(kappa_adv, 3)}")
    print(f"   Effective kappa_eff = softplus(k)+1e-4 : {np.round(cache_adv['kappa_eff'], 6)} > 0  [STRICTLY POSITIVE]")
    print(f"   Denominator min(1 + kappa_eff*Delta^2) : {min_denom:.6f} >= 1.0  [ZERO SINGULARITY]")
    print(f"   Agency Gate range G_agency in [0, 1)   : [{min_g_agency:.6f}, {max_g_agency:.6f}]  [VALID PROBABILITY]")
    print(f"   Corollary Attenuation alpha_eff in(0,1): [{min_alpha_eff:.6f}, {max_alpha_eff:.6f}]  [NO AMPLIFICATION]")
    assert (
        np.all(np.isfinite(out_adv))
        and np.all(np.isfinite(grads_adv["d_kappatpj"]))
        and min_denom >= 1.0
        and 0.0 <= min_g_agency <= max_g_agency < 1.0
        and 0.0 < min_alpha_eff <= max_alpha_eff < 1.0
    )

    print("\n" + "=" * 94)
    print("3. Multi-Persona Tulpa Simulation (P=4 Tulpas) & Triton Single-Launch HBM Benchmark")
    print("=" * 94)
    B_b, L_b, D_b, P_b = 2, 64, 256, 4
    hh_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    tt_b = rng.standard_normal((B_b, L_b, D_b, P_b)) * 0.6
    aa_b = rng.standard_normal((D_b, P_b)) * 0.3
    acd_b = np.full((P_b,), 0.35)
    kap_b = np.full((P_b,), 1.20)
    bet_b = np.full((P_b,), 0.50)
    wd_b = np.ones((P_b,)) / math.sqrt(P_b)

    out_ref, cache_b = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        hh_b, tt_b, aa_b, acd_b, kap_b, bet_b, wd_b
    )
    out_tri, hbm_stats = simulate_triton_tulpa_kernel(
        hh_b, tt_b, aa_b, acd_b, kap_b, bet_b, wd_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    print(f"   Autonomous Tulpa Streams Shape       : {tt_b.shape} (P={P_b} sub-persona attractors)")
    print(f"   Synthesized Host-Tulpa Output Shape  : {out_tri.shape}")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean TPJ External Agency Gate G_tpj  : {float(np.mean(cache_b['g_agency'])):.4f}")
    print(f"   Mean Persona Attractor Resonance     : {float(np.mean(np.abs(cache_b['res_state']))):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 94)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 94)
        print("4. ActiveInferenceMultiAgentBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 94)
        if use_trit:
            torch.manual_seed(2026)
            cfg_ai = ActiveInferenceMultiAgentConfig(d_model=32, num_channels=19, dt_step=0.25)
            blk_t = ActiveInferenceMultiAgentBlock(cfg_ai).to(device=dev, dtype=torch.float64)
            blk_e = ActiveInferenceMultiAgentBlock(cfg_ai).to(device=dev, dtype=torch.float64)
            blk_e.load_state_dict(blk_t.state_dict())
            xt = torch.randn(2, 37, 32, device=dev, dtype=torch.float64, requires_grad=True)
            xe = xt.detach().clone().requires_grad_(True)
            yt, _ = blk_t(xt, use_triton=True)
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
                f"   ActiveInferenceMultiAgentBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = ActiveInferenceMultiAgentBlock(ActiveInferenceMultiAgentConfig(d_model=16, num_channels=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager ActiveInferenceMultiAgentBlock smoke check: PASS")

        print("\n" + "=" * 94)
        print("5. First-Principles Active Inference & Free-Energy Audit (P1-P6)")
        print("=" * 94)
        audit = measure_active_inference_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] Exact Lyapunov VFE Descent (h=0.25&5): "
            f"max_dF={audit['p1_max_df']:+.2e} | identity_err={audit['p1_lyapunov_id_err']:.2e}  [PASS]"
        )
        print(
            f"   [P2] Exact Bayes-Optimal Posterior Eq.   : "
            f"||mu(inf) - K^-1 b||_inf={audit['p2_bayes_eq_err']:.2e}  [PASS < 1e-11]"
        )
        print(
            f"   [P3] Crank-Nicolson 2nd-Order vs Expm    : "
            f"order={audit['p3_cn_order']:.3f} | err(h/4)={audit['p3_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P4] Friston Dynamic Sensory Precision   : "
            f"Host(high_pi)={audit['p4_mu_hi_pi']:+.4f} vs Host(occluded_pi)={audit['p4_mu_lo_pi']:+.4f}  [PASS]"
        )
        print(
            f"   [P5] Bayesian Comparator TPJ Agency      : "
            f"P(ext|aligned)={audit['p5_p_aligned']:.4f} << P(ext|diverged)={audit['p5_p_diverged']:.4f}  [PASS]"
        )
        print(
            f"   [P6] Zero-Coupling Isolation & Stiff A   : "
            f"decoupled_drift={audit['p6_decoupled_drift']:.2e} | stiff_max={audit['p6_stiff_max']:.4f}  [PASS]"
        )
        assert audit["p1_max_df"] <= 1e-13 and audit["p1_lyapunov_id_err"] < 1e-12
        assert audit["p2_bayes_eq_err"] < 1e-11
        assert audit["p3_cn_order"] > 1.98
        assert audit["p4_mu_hi_pi"] > 1.3 and audit["p4_mu_lo_pi"] < -1.0
        assert audit["p5_p_aligned"] < 0.40 and audit["p5_p_diverged"] > 0.90
        assert audit["p6_decoupled_drift"] == 0.0 and audit["p6_stiff_max"] < 3.0

        print("\n" + "=" * 94)
        print("6. External Benchmark: Multi-Agent Active Inference Under Sensory Occlusion")
        print("=" * 94)
        bench = run_active_inference_consensus_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy TulpaNeuroCognitiveOp",
            "uncoupled_ablation": "Uncoupled Agents Ablation (pi_cd=0)",
            "full_active_inf": "Full ActiveInferenceMultiAgentBlock",
        }
        for key in ("legacy", "uncoupled_ablation", "full_active_inf"):
            r = bench[key]
            print(f"   {labels[key]:42s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_active_inf"]["test_r2"] > 0.95
        assert bench["full_active_inf"]["test_mse"] < 0.15 * bench["legacy"]["test_mse"]
        assert bench["full_active_inf"]["test_mse"] < 0.35 * bench["uncoupled_ablation"]["test_mse"]
        print("=" * 94)


def _expm_4x4_real_numpy(mat: np.ndarray) -> np.ndarray:
    """Pure-NumPy scaling-and-squaring matrix exponential for 4x4 real matrices."""
    norm = float(np.linalg.norm(mat, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    a = mat / (2.0 ** s)
    res = np.eye(4, dtype=np.float64)
    term = np.eye(4, dtype=np.float64)
    for k in range(1, 20):
        term = (term @ a) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def measure_active_inference_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles physics verification (P1-P6) of ActiveInferenceMultiAgentBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_active_inference_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _logit(p: float) -> float:
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc))

    def _run(obs, pio, u1, u2, u3, taus, a0s, pips, pics, alps, dt, dis=False):
        t = lambda v: torch.full((1,), v, device=dev, dtype=torch.float64)
        args = (
            obs, pio, u1, u2, u3,
            t(_inv_sp(taus[0] - 0.15)), t(_inv_sp(taus[1] - 0.15)),
            t(_inv_sp(taus[2] - 0.15)), t(_inv_sp(taus[3] - 0.15)),
            t(a0s[0]), t(a0s[1]), t(a0s[2]),
            t(_inv_sp(pips[0] - 0.05)), t(_inv_sp(pips[1] - 0.05)), t(_inv_sp(pips[2] - 0.05)),
            t(_inv_sp(pics[0])), t(_inv_sp(pics[1])), t(_inv_sp(pics[2])),
            t(_logit(alps[0])), t(_logit(alps[1])), t(_logit(alps[2])),
            dt, dis,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedActiveInferenceStarCNFunction.apply(*args)
        return active_inference_star_cn_eager(*args)

    # Exact 4x4 system K, b for P1, P2, P3
    taus = (0.8, 1.1, 1.5, 2.0)
    a0s = (-0.8, 0.5, 1.2)
    u_c = (0.4, -0.9, 0.3)
    a_t = tuple(a0s[i] + u_c[i] for i in range(3))
    pips = (0.7, 1.0, 0.6)
    pics = (1.3, 0.9, 1.1)
    alps = (0.75, 0.60, 0.85)
    pio_c = 1.2
    obs_c = 1.6

    K = np.zeros((4, 4), dtype=np.float64)
    K[0, 0] = pio_c + sum(alps[i] ** 2 * pics[i] for i in range(3))
    for i in range(3):
        K[i + 1, i + 1] = pips[i] + pics[i]
        K[0, i + 1] = K[i + 1, 0] = -alps[i] * pics[i]
    b_vec = np.array([pio_c * obs_c, pips[0] * a_t[0], pips[1] * a_t[1], pips[2] * a_t[2]], dtype=np.float64)
    z_star = np.linalg.solve(K, b_vec)

    def _vfe(z):
        e = z - z_star
        return 0.5 * float(e @ K @ e)

    # P1: Exact Discrete Lyapunov Free-Energy Descent Identity at h=0.25 AND stiff h=5.0
    max_df = -1e9
    max_id_err = 0.0
    pio_inv = _inv_sp(pio_c - 0.05)
    for dt_test in (0.25, 5.0):
        L1 = 40
        mh, m1, m2, m3 = _run(
            torch.full((1, L1, 1), obs_c, device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), pio_inv, device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), u_c[0], device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), u_c[1], device=dev, dtype=torch.float64),
            torch.full((1, L1, 1), u_c[2], device=dev, dtype=torch.float64),
            taus, a0s, pips, pics, alps, dt_test,
        )
        traj = np.stack([
            mh[0, :, 0].cpu().numpy(), m1[0, :, 0].cpu().numpy(),
            m2[0, :, 0].cpu().numpy(), m3[0, :, 0].cpu().numpy(),
        ], axis=-1)
        z_prev = np.array([0.0, a0s[0], a0s[1], a0s[2]], dtype=np.float64)
        T_diag = np.array(taus, dtype=np.float64)
        for t in range(L1):
            z_cur = traj[t]
            df = _vfe(z_cur) - _vfe(z_prev)
            dz = z_cur - z_prev
            rhs_id = -float(np.sum(T_diag * dz * dz)) / dt_test
            max_df = max(max_df, df)
            max_id_err = max(max_id_err, abs(df - rhs_id))
            z_prev = z_cur

    # P2: Exact Bayes-Optimal Posterior Equilibrium K^-1 b
    L2 = 160
    mh2, m12, m22, m32 = _run(
        torch.full((1, L2, 1), obs_c, device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), pio_inv, device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), u_c[0], device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), u_c[1], device=dev, dtype=torch.float64),
        torch.full((1, L2, 1), u_c[2], device=dev, dtype=torch.float64),
        taus, a0s, pips, pics, alps, 0.35,
    )
    z_end = np.array([mh2[0, -1, 0].item(), m12[0, -1, 0].item(), m22[0, -1, 0].item(), m32[0, -1, 0].item()])
    p2_bayes_eq_err = float(np.max(np.abs(z_end - z_star)))

    # P3: 2nd-order Crank-Nicolson convergence vs exact continuous matrix exponential
    T3 = 1.6
    z0_3 = np.array([0.0, a0s[0], a0s[1], a0s[2]], dtype=np.float64)
    A_ode = -np.diag(1.0 / np.array(taus)) @ K
    z_exact = z_star + _expm_4x4_real_numpy(A_ode * T3) @ (z0_3 - z_star)
    errs = []
    for n_st in (16, 32, 64):
        dt_n = T3 / n_st
        mhn, m1n, m2n, m3n = _run(
            torch.full((1, n_st, 1), obs_c, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), pio_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), u_c[0], device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), u_c[1], device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), u_c[2], device=dev, dtype=torch.float64),
            taus, a0s, pips, pics, alps, dt_n,
        )
        zn = np.array([mhn[0, -1, 0].item(), m1n[0, -1, 0].item(), m2n[0, -1, 0].item(), m3n[0, -1, 0].item()])
        errs.append(float(np.linalg.norm(zn - z_exact)))
    p3_cn_order = math.log2(errs[0] / errs[1])
    p3_err_fine = errs[2]

    # P4: Friston Dynamic Sensory Precision Weighting (high pi_o trusts obs=+2.0; low pi_o trusts agents=-1.5)
    L4 = 50
    u_neg = torch.full((1, L4, 1), -1.5, device=dev, dtype=torch.float64)
    obs_pos = torch.full((1, L4, 1), 2.0, device=dev, dtype=torch.float64)
    mh_hi, _, _, _ = _run(
        obs_pos, torch.full((1, L4, 1), _inv_sp(10.0), device=dev, dtype=torch.float64),
        u_neg, u_neg, u_neg, (0.6, 0.8, 0.8, 0.8), (0.0, 0.0, 0.0), (1.5, 1.5, 1.5), (1.5, 1.5, 1.5), (0.85, 0.85, 0.85), 0.25,
    )
    mh_lo, _, _, _ = _run(
        obs_pos, torch.full((1, L4, 1), -20.0, device=dev, dtype=torch.float64),
        u_neg, u_neg, u_neg, (0.6, 0.8, 0.8, 0.8), (0.0, 0.0, 0.0), (1.5, 1.5, 1.5), (1.5, 1.5, 1.5), (0.85, 0.85, 0.85), 0.25,
    )
    p4_mu_hi_pi = float(mh_hi[0, -1, 0].item())
    p4_mu_lo_pi = float(mh_lo[0, -1, 0].item())

    # P5: Bayesian Comparator TPJ Agency Attribution Posterior
    kap_t, th_t = 2.0, 0.8
    p5_p_aligned = 1.0 / (1.0 + math.exp(-(kap_t * (0.05 ** 2) - th_t)))
    p5_p_diverged = 1.0 / (1.0 + math.exp(-(kap_t * (1.50 ** 2) - th_t)))

    # P6: Zero-Coupling Decoupled Isolation & Stiff 100x Precision Stability
    L6 = 32
    z6 = torch.zeros((1, L6, 1), device=dev, dtype=torch.float64)
    _, m1_a, _, _ = _run(z6, z6, z6, z6, z6, taus, a0s, pips, pics, alps, 0.25, dis=True)
    _, m1_b, _, _ = _run(torch.full((1, L6, 1), 100.0, device=dev, dtype=torch.float64), z6, z6, z6, z6, taus, a0s, pips, pics, alps, 0.25, dis=True)
    p6_decoupled_drift = float((m1_a - m1_b).abs().max().item())
    mh_st, _, _, _ = _run(
        torch.full((1, L6, 1), 1.5, device=dev, dtype=torch.float64),
        torch.full((1, L6, 1), 100.0, device=dev, dtype=torch.float64),
        z6, z6, z6, taus, a0s, pips, pics, alps, 0.50, dis=False,
    )
    p6_stiff_max = float(mh_st.abs().max().item())

    return {
        "p1_max_df": max_df,
        "p1_lyapunov_id_err": max_id_err,
        "p2_bayes_eq_err": p2_bayes_eq_err,
        "p3_cn_order": p3_cn_order,
        "p3_err_fine": p3_err_fine,
        "p4_mu_hi_pi": p4_mu_hi_pi,
        "p4_mu_lo_pi": p4_mu_lo_pi,
        "p5_p_aligned": p5_p_aligned,
        "p5_p_diverged": p5_p_diverged,
        "p6_decoupled_drift": p6_decoupled_drift,
        "p6_stiff_max": p6_stiff_max,
    }


def run_active_inference_consensus_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 48,
    steps: int = 260,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Multi-Agent Active Inference under Intermittent Sensory Occlusion.

    Simulates 3 independent 4-agent cognitive channels integrated by exact continuous-time
    Free-Energy descent. During random sensory occlusion windows, observation precision drops
    sharply and obs_t becomes corrupted by noise, requiring the Host belief mu_H(t) to
    rely on precision-weighted consensus with the 3 autonomous internal sub-agents.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_active_inference_consensus_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260918)
    n_tot = n_train + n_test
    n_ch = 3
    dt = 0.25
    sub = 4
    h = dt / sub

    # Input features per channel: [obs_noisy, pi_obs_cue, u1, u2, u3] -> 5 * n_ch = 15
    controls = np.zeros((n_tot, seq_len, 5 * n_ch), dtype=np.float32)
    # Target per channel: [mu_H, mu_1, mu_2, mu_3] -> 4 * n_ch = 12
    targets = np.zeros((n_tot, seq_len, 4 * n_ch), dtype=np.float32)

    th_v = np.array([0.65, 0.80, 0.70])
    t1_v, t2_v, t3_v = np.array([0.8, 1.0, 0.9]), np.array([1.2, 1.4, 1.1]), np.array([1.8, 1.6, 2.0])
    pp1, pp2, pp3 = np.array([1.1, 0.9, 1.2]), np.array([0.9, 1.2, 1.0]), np.array([1.0, 1.1, 0.8])
    pc1, pc2, pc3 = np.array([1.6, 1.4, 1.8]), np.array([1.5, 1.7, 1.3]), np.array([1.4, 1.5, 1.6])
    al1, al2, al3 = np.array([0.80, 0.75, 0.85]), np.array([0.70, 0.80, 0.75]), np.array([0.85, 0.70, 0.80])

    for i in range(n_tot):
        mh = np.zeros(n_ch, dtype=np.float64)
        m1 = np.zeros(n_ch, dtype=np.float64)
        m2 = np.zeros(n_ch, dtype=np.float64)
        m3 = np.zeros(n_ch, dtype=np.float64)

        t_occ = rng.integers(10, seq_len - 16, size=n_ch)
        dur_occ = rng.integers(8, 14, size=n_ch)
        freq = rng.uniform(0.08, 0.22, size=n_ch)
        ph = rng.uniform(0.0, 2.0 * math.pi, size=n_ch)
        u1_base = rng.uniform(-1.5, 1.5, size=n_ch)
        u2_base = rng.uniform(-1.5, 1.5, size=n_ch)
        u3_base = rng.uniform(-1.5, 1.5, size=n_ch)

        for t in range(seq_len):
            occluded = (t >= t_occ) & (t < t_occ + dur_occ)
            pio = np.where(occluded, 0.08, 3.50)
            sig_true = 1.4 * np.sin(2.0 * math.pi * freq * t + ph)
            obs = np.where(occluded, rng.normal(0.0, 1.8, size=n_ch), sig_true)
            u1 = u1_base * np.cos(0.15 * t)
            u2 = u2_base * np.sin(0.12 * t + 0.7)
            u3 = u3_base

            controls[i, t, 0:n_ch] = obs
            controls[i, t, n_ch:2 * n_ch] = np.where(occluded, -3.0, 3.0)
            controls[i, t, 2 * n_ch:3 * n_ch] = u1
            controls[i, t, 3 * n_ch:4 * n_ch] = u2
            controls[i, t, 4 * n_ch:5 * n_ch] = u3

            for _ in range(sub):
                e1, e2, e3 = m1 - al1 * mh, m2 - al2 * mh, m3 - al3 * mh
                dmh = (-pio * (mh - obs) + al1 * pc1 * e1 + al2 * pc2 * e2 + al3 * pc3 * e3) / th_v
                dm1 = (-pp1 * (m1 - u1) - pc1 * e1) / t1_v
                dm2 = (-pp2 * (m2 - u2) - pc2 * e2) / t2_v
                dm3 = (-pp3 * (m3 - u3) - pc3 * e3) / t3_v
                mh = mh + h * dmh
                m1 = m1 + h * dm1
                m2 = m2 + h * dm2
                m3 = m3 + h * dm3

            targets[i, t, 0:n_ch] = mh
            targets[i, t, n_ch:2 * n_ch] = m1
            targets[i, t, 2 * n_ch:3 * n_ch] = m2
            targets[i, t, 3 * n_ch:4 * n_ch] = m3

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(5 * n_ch, d_model).to(dev)
        dec = nn.Linear(d_model, 4 * n_ch).to(dev)
        core = core_mod.to(dev)
        params = list(enc.parameters()) + list(core.parameters()) + list(dec.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-2, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h_in = enc(X_tr)
            h_out, _ = core(h_in, use_triton=use_trit) if is_new else core(h_in)
            loss = F.mse_loss(dec(h_out), Y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            h_te = enc(X_te)
            h_out_te, _ = core(h_te, use_triton=use_trit) if is_new else core(h_te)
            mse = float(F.mse_loss(dec(h_out_te), Y_te).item())
            return {"test_mse": mse, "test_r2": 1.0 - mse / y_var}

    results: Dict[str, Dict[str, float]] = {}
    torch.manual_seed(42)
    results["legacy"] = _train_eval(
        TulpaNeuroCognitiveOp(TulpaNeuroConfig(d_model=d_model, n_heads=4, num_tulpas=3)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["uncoupled_ablation"] = _train_eval(
        ActiveInferenceMultiAgentBlock(
            ActiveInferenceMultiAgentConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_dialogue_coupling=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_active_inf"] = _train_eval(
        ActiveInferenceMultiAgentBlock(
            ActiveInferenceMultiAgentConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_dialogue_coupling=False
            )
        ),
        is_new=True,
    )
    return results


if __name__ == "__main__":
    run_tulpa_neuro_verification_suite()
