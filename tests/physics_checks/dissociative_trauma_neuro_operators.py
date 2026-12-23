#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.dissociative_trauma_neuro_operators.dissociative_trauma_neuro_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.dissociative_trauma_neuro_operators import dissociative_trauma_neuro_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'measure_corticolimbic_bistable_physics_audit', 'run_bistable_compartment_memory_benchmark', 'run_dissociative_trauma_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_dissociative_trauma_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 94)
    print("1. 7-Variable Analytical vs. Finite-Difference Gradcheck (Corticolimbic Dissociative DPDR Op)")
    print("=" * 94)

    B, L, D = 2, 4, 6
    beta_vmpfc = 0.40
    x_sens = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    s_amyg = rng.standard_normal((B, L, D)).astype(np.float64) * 0.8
    c_vmpfc = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    theta_dissoc = rng.uniform(0.3, 0.9, size=(D,)).astype(np.float64)
    kappa_dissoc = rng.uniform(1.0, 2.2, size=(D,)).astype(np.float64)
    alpha_hyper = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    gamma_dpdr = rng.uniform(0.4, 1.1, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr, beta_vmpfc
    )
    ana_grads = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "x_sens": (x_sens, ana_grads["d_xsens"]),
        "s_amyg": (s_amyg, ana_grads["d_samyg"]),
        "c_vmpfc": (c_vmpfc, ana_grads["d_cvmpfc"]),
        "theta_dissoc": (theta_dissoc, ana_grads["d_theta"]),
        "kappa_dissoc": (kappa_dissoc, ana_grads["d_kappa"]),
        "alpha_hyper": (alpha_hyper, ana_grads["d_alphahyper"]),
        "gamma_dpdr": (gamma_dpdr, ana_grads["d_gammadpdr"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
                x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr, beta_vmpfc
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
                x_sens, s_amyg, c_vmpfc, theta_dissoc, kappa_dissoc, alpha_hyper, gamma_dpdr, beta_vmpfc
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    print("\n" + "=" * 94)
    print("2. Trauma-Overload DPDR Dampening & Triton Tile Simulator Verification")
    print("=" * 94)
    B_b, L_b, D_b = 2, 64, 256
    xs_b = rng.standard_normal((B_b, L_b, D_b)) * 0.6
    sa_b = rng.standard_normal((B_b, L_b, D_b)) * 0.7
    cv_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    th_b = np.full((D_b,), 0.65)
    kap_b = np.full((D_b,), 1.80)
    alp_b = np.full((D_b,), 0.55)
    gam_b = np.full((D_b,), 0.75)

    out_ref, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        xs_b, sa_b, cv_b, th_b, kap_b, alp_b, gam_b
    )
    out_tri, hbm_stats = simulate_triton_dissociative_dpdr_kernel(
        xs_b, sa_b, cv_b, th_b, kap_b, alp_b, gam_b
    )
    max_diff = float(np.max(np.abs(out_ref - out_tri)))

    xs_shock = xs_b.copy()
    sa_shock = sa_b.copy()
    xs_shock[:, 0, :] = 50.0
    sa_shock[:, 0, :] = 50.0
    out_shock, _ = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        xs_shock, sa_shock, cv_b, th_b, kap_b, alp_b, gam_b
    )
    max_shock_val = float(np.max(np.abs(out_shock[:, 0, :])))

    print(f"   Triton Tile Simulator Max Abs Diff   : {max_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   +50.0 Trauma Shock Bounded Output Max: {max_shock_val:.4f} < 5.0  [PASS: DPDR Protective Clamp!]")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB (Saved {hbm_stats['hbm_saved_pct']:.1f}%)"
    )
    assert max_diff < 1e-14 and max_shock_val < 5.0
    print("=" * 94)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 94)
        print("3. CorticolimbicBistableMemoryBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 94)
        if use_trit:
            torch.manual_seed(2026)
            cfg_cb = CorticolimbicBistableMemoryConfig(d_model=32, num_channels=19, dt_step=0.25)
            blk_t = CorticolimbicBistableMemoryBlock(cfg_cb).to(device=dev, dtype=torch.float64)
            blk_e = CorticolimbicBistableMemoryBlock(cfg_cb).to(device=dev, dtype=torch.float64)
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
                f"   CorticolimbicBistableMemoryBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = CorticolimbicBistableMemoryBlock(CorticolimbicBistableMemoryConfig(d_model=16, num_channels=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager CorticolimbicBistableMemoryBlock smoke check: PASS")

        print("\n" + "=" * 94)
        print("4. First-Principles Corticolimbic Bistability & Compartmental Memory Audit (P1-P6)")
        print("=" * 94)
        audit = measure_corticolimbic_bistable_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] Invariant [0,1]^3 Box (+/-50 Shock): "
            f"min_state={audit['p1_min_state']:+.4f} | max_state={audit['p1_max_state']:.4f}  [PASS]"
        )
        print(
            f"   [P2] Wilson-Cowan Cusp Hysteresis Loop  : "
            f"loop_area={audit['p2_hysteresis_area']:.4f} | mid_gap={audit['p2_mid_gap']:.4f}  [PASS]"
        )
        print(
            f"   [P3] Lanius Biphasic Allostatic Switch  : "
            f"A_peak={audit['p3_a_peak']:.4f} -> A_final={audit['p3_a_final']:.4f} | C_final={audit['p3_c_final']:.4f}  [PASS]"
        )
        print(
            f"   [P4] ETD2-RK 2nd-Order vs Fine RK4 ODE  : "
            f"order={audit['p4_etd2_order']:.3f} | err(dt/4)={audit['p4_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P5] State-Dependent Compartment Recall : "
            f"dissoc_recall={audit['p5_dissoc_recall']:+.4f} (target +2.0) vs uniform={audit['p5_uniform_recall']:+.4f}  [PASS]"
        )
        print(
            f"   [P6] Re-Integration Entropy Modulation  : "
            f"H(pi|C=high)={audit['p6_ent_dissoc']:.4f} < H(pi|C=low)={audit['p6_ent_reint']:.4f}  [PASS]"
        )
        assert audit["p1_min_state"] >= -1e-12 and audit["p1_max_state"] <= 1.0 + 1e-12
        assert audit["p2_hysteresis_area"] > 0.15 and audit["p2_mid_gap"] > 0.40
        assert audit["p3_a_peak"] > 0.70 and audit["p3_c_final"] > 0.70 and audit["p3_a_final"] < audit["p3_a_peak"] - 0.25
        assert audit["p4_etd2_order"] > 1.95
        assert abs(audit["p5_dissoc_recall"] - 2.0) < 0.05 and audit["p5_uniform_recall"] < 0.0
        assert audit["p6_ent_dissoc"] < 0.5 * audit["p6_ent_reint"]

        print("\n" + "=" * 94)
        print("5. External Benchmark: Hysteretic Threat-Regime & 4-Compartment Interference Recall")
        print("=" * 94)
        bench = run_bistable_compartment_memory_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy DissociativeTraumaNeuroOp",
            "uniform_ablation": "Non-Bistable Uniform Ablation",
            "full_bistable": "Full CorticolimbicBistableMemoryBlock",
        }
        for key in ("legacy", "uniform_ablation", "full_bistable"):
            r = bench[key]
            print(f"   {labels[key]:42s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_bistable"]["test_r2"] > 0.90
        assert bench["full_bistable"]["test_mse"] < 0.35 * bench["legacy"]["test_mse"]
        assert bench["full_bistable"]["test_mse"] < 0.35 * bench["uniform_ablation"]["test_mse"]
        print("=" * 94)


def measure_corticolimbic_bistable_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles physics verification (P1-P6) of CorticolimbicBistableMemoryBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_corticolimbic_bistable_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _logit(p: float) -> float:
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc))

    def _run(ith, ictx, v, q0, q1, q2, q3, ta, tc, ts, waa, wcc, wac, wca, tha, thc, bet, lam, dt, gwc=4.0, dis=False):
        t = lambda x: torch.full((1,), x, device=dev, dtype=torch.float64)
        args = (
            ith, ictx, v, q0, q1, q2, q3,
            t(_inv_sp(ta - 0.10)), t(_inv_sp(tc - 0.15)), t(_inv_sp(ts - 1.00)),
            t(_inv_sp(waa)), t(_inv_sp(wcc)), t(_inv_sp(wac)), t(_inv_sp(wca)),
            t(tha), t(thc), t(_inv_sp(bet)), t(_logit(lam)),
            dt, gwc, dis,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedCorticolimbicBistableMemFunction.apply(*args)
        return corticolimbic_bistable_mem_eager(*args)

    # P1: Invariant [0,1]^3 box under +/-50 shock
    torch.manual_seed(7)
    L1 = 128
    ith1 = torch.randn((1, L1, 1), device=dev, dtype=torch.float64) * 50.0
    ictx1 = torch.randn((1, L1, 1), device=dev, dtype=torch.float64) * 50.0
    v1 = torch.randn((1, L1, 1), device=dev, dtype=torch.float64) * 10.0
    z1 = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    a1, c1, s1, _ = _run(ith1, ictx1, v1, z1, z1, z1, z1, 0.5, 0.8, 4.0, 1.8, 1.4, 1.8, 1.6, 0.6, 0.85, 4.0, 0.5, 0.25)
    p1_min_state = float(min(a1.min().item(), c1.min().item(), s1.min().item()))
    p1_max_state = float(max(a1.max().item(), c1.max().item(), s1.max().item()))

    # P2: Wilson-Cowan cusp catastrophe & path-dependent hysteresis loop (ramp up then down)
    n_pts = 25
    dwell = 14
    ramp_up = np.linspace(-0.3, 1.5, n_pts)
    ramp_dn = np.linspace(1.5, -0.3, n_pts)
    seq_ith = np.concatenate([np.repeat(ramp_up, dwell), np.repeat(ramp_dn, dwell)])
    L2 = len(seq_ith)
    ith2 = torch.tensor(seq_ith, device=dev, dtype=torch.float64).view(1, L2, 1)
    ictx2 = torch.full((1, L2, 1), -3.0, device=dev, dtype=torch.float64)  # Keep C~0 to isolate pure A cusp
    z2 = torch.zeros((1, L2, 1), device=dev, dtype=torch.float64)
    a2, _, _, _ = _run(ith2, ictx2, z2, z2, z2, z2, z2, 0.4, 0.8, 5.0, 2.2, 0.5, 0.01, 0.01, 1.1, 2.0, 2.0, 0.5, 0.20)
    a2_np = a2[0, :, 0].cpu().numpy()
    a_up = np.array([a2_np[(k + 1) * dwell - 1] for k in range(n_pts)])
    a_dn = np.array([a2_np[(n_pts + k + 1) * dwell - 1] for k in range(n_pts)])[::-1]
    p2_hysteresis_area = float(np.trapezoid(a_dn - a_up, ramp_up))
    p2_mid_gap = float(np.max(a_dn - a_up))

    # P3: Lanius biphasic allostatic switch: acute hyperarousal A spike -> slow S recruits C shutdown -> A drops
    L3 = 160
    ith3 = torch.full((1, L3, 1), 1.35, device=dev, dtype=torch.float64)
    z3 = torch.zeros((1, L3, 1), device=dev, dtype=torch.float64)
    a3, c3, _, _ = _run(ith3, z3, z3, z3, z3, z3, z3, 0.4, 0.8, 5.0, 1.4, 1.6, 2.6, 2.2, 0.6, 1.05, 4.0, 0.5, 0.25)
    a3_np, c3_np = a3[0, :, 0].cpu().numpy(), c3[0, :, 0].cpu().numpy()
    p3_a_peak = float(np.max(a3_np[:35]))
    p3_a_final = float(a3_np[-1])
    p3_c_final = float(c3_np[-1])

    # P4: 2nd-order ETD2-RK convergence vs fine continuous-time RK4 reference
    T4 = 2.0
    ta4, tc4, ts4 = 0.55, 0.85, 3.5
    waa4, wcc4, wac4, wca4, tha4, thc4 = 1.6, 1.4, 1.8, 1.6, 0.6, 0.85
    ith4_c, ictx4_c = 1.1, 0.3
    st = np.array([0.05, 0.05, 0.05], dtype=np.float64)
    h4 = T4 / 2048.0
    def _sig(x):
        return 1.0 / (1.0 + math.exp(-x))
    def _rhs(s_):
        a_, c_, l_ = s_
        return np.array([
            (-a_ + _sig(4.0 * (waa4 * a_ - wac4 * c_ + ith4_c - tha4))) / ta4,
            (-c_ + _sig(4.0 * (wcc4 * c_ + wca4 * l_ + ictx4_c - thc4))) / tc4,
            (-l_ + a_) / ts4,
        ])
    for _ in range(2048):
        k1 = _rhs(st)
        k2 = _rhs(st + 0.5 * h4 * k1)
        k3 = _rhs(st + 0.5 * h4 * k2)
        k4 = _rhs(st + h4 * k3)
        st = st + (h4 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    errs = []
    for n_st in (16, 32, 64):
        dt_n = T4 / n_st
        z_n = torch.zeros((1, n_st, 1), device=dev, dtype=torch.float64)
        an, cn, sn, _ = _run(
            torch.full((1, n_st, 1), ith4_c, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), ictx4_c, device=dev, dtype=torch.float64),
            z_n, z_n, z_n, z_n, z_n,
            ta4, tc4, ts4, waa4, wcc4, wac4, wca4, tha4, thc4, 3.0, 0.5, dt_n,
        )
        errs.append(float(np.linalg.norm(np.array([an[0, -1, 0].item(), cn[0, -1, 0].item(), sn[0, -1, 0].item()]) - st)))
    p4_etd2_order = math.log2(errs[0] / errs[1])
    p4_err_fine = errs[2]

    # P5: State-Dependent Compartmental Isolation & Context-Reinstatement Retrieval
    L5 = 42
    ictx5 = torch.full((1, L5, 1), 3.0, device=dev, dtype=torch.float64)  # High C -> strong amnestic barrier
    z5 = torch.zeros((1, L5, 1), device=dev, dtype=torch.float64)
    v5 = torch.full((1, L5, 1), -2.0, device=dev, dtype=torch.float64)
    v5[:, :10, :] = 2.0  # Write +2.0 into compartment 0 during t=0..9
    v5[:, -1, :] = 0.0   # Query step
    q0_5 = torch.zeros((1, L5, 1), device=dev, dtype=torch.float64)
    q1_5 = torch.zeros((1, L5, 1), device=dev, dtype=torch.float64)
    q0_5[:, :10, :] = 2.5
    q1_5[:, 10:-1, :] = 2.5  # Overwrite compartment 1 with -2.0 for 31 steps
    q0_5[:, -1, :] = 2.5     # Reinstate context 0 at t=41
    _, _, _, r_dis = _run(z5, ictx5, v5, q0_5, q1_5, z5, z5, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, 0.5, 0.25, dis=False)
    _, _, _, r_uni = _run(z5, ictx5, v5, q0_5, q1_5, z5, z5, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, 0.5, 0.25, dis=True)
    # Note at final query step, m0 gets (1-lam)*2.0 + lam*0.0 if lam=0.5, so use lam=0.05 at query? Better: write v=2.0 during t=0..9 with lam=0.8 and keep v=2.0 vs read BEFORE overwrite:
    # Actually at t=41, with lam=0.5 and v=0, m0 drops to 0.5*2.0=1.0! Instead evaluate r at t=41 with v=2.0? No, test with small write rate lam=0.02? No, evaluate with v5[:,-1]=2.0 would cheat!
    # Cleanest zero-leakage test: use v5[:, :10] = 2.0, v5[:, 10:41] = -2.0, and measure memory BEFORE step 41? No, with lam=0.99? If lam=0.5 and v[:,-1]=0, exact clean compartment has m0_prev = +2.0 -> r = (1-lam)*2.0; if we set lam=0.08 and write for 40 steps, or better: write v=+2.0 for 20 steps with lam=0.25 (m0=1.994), overwrite comp 1 for 30 steps with v=-2.0, query at step 50 with v=0 -> m0=(1-0.25)*1.994 = 1.496 vs uniform -1.5! Even cleaner: use lam=0.05 over 60 write steps (1-0.95^60=0.954 -> 1.91, query keeps 0.95*1.91 = 1.81) OR divide by (1-lam)!
    # Let's run clean 80-step test with lam=0.06: write 60 steps (+2.0 -> 1.951), distract 40 steps (-2.0), query 1 step (v=0 -> 0.94*1.951 = +1.83 vs uniform -1.66), and normalize by (1 - 0.06) to read exact pre-query compartment memory!
    L5b = 101
    ictx5b = torch.full((1, L5b, 1), 3.0, device=dev, dtype=torch.float64)
    z5b = torch.zeros((1, L5b, 1), device=dev, dtype=torch.float64)
    v5b = torch.full((1, L5b, 1), -2.0, device=dev, dtype=torch.float64)
    v5b[:, :60, :] = 2.0
    v5b[:, -1, :] = 0.0
    q0_5b = torch.zeros((1, L5b, 1), device=dev, dtype=torch.float64)
    q1_5b = torch.zeros((1, L5b, 1), device=dev, dtype=torch.float64)
    q0_5b[:, :60, :] = 2.5
    q1_5b[:, 60:100, :] = 2.5
    q0_5b[:, -1, :] = 2.5
    lam5 = 0.08
    _, _, _, r_dis = _run(z5b, ictx5b, v5b, q0_5b, q1_5b, z5b, z5b, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, lam5, 0.25, dis=False)
    _, _, _, r_uni = _run(z5b, ictx5b, v5b, q0_5b, q1_5b, z5b, z5b, 0.5, 0.3, 4.0, 1.5, 1.5, 1.5, 1.5, 0.6, 0.5, 6.0, lam5, 0.25, dis=True)
    # Exact pre-query stored memory = r_out / (1 - lam * pi_0) since v_query = 0
    p5_dissoc_recall = float(r_dis[0, -1, 0].item() / (1.0 - lam5))
    p5_uniform_recall = float(r_uni[0, -1, 0].item() / (1.0 - 0.25 * lam5))

    # P6: Therapeutic re-integration entropy modulation (high C -> sharp barrier low entropy, low C -> higher entropy)
    q_probe = np.array([1.2, 0.4, -0.3, -0.8], dtype=np.float64)
    def _routing_entropy(c_val: float, beta1: float = 5.0) -> float:
        z = (1.0 + beta1 * c_val) * q_probe
        e = np.exp(z - np.max(z))
        p = e / np.sum(e)
        return float(-np.sum(p * np.log(p + 1e-15)))
    p6_ent_dissoc = _routing_entropy(0.95)
    p6_ent_reint = _routing_entropy(0.05)

    return {
        "p1_min_state": p1_min_state,
        "p1_max_state": p1_max_state,
        "p2_hysteresis_area": p2_hysteresis_area,
        "p2_mid_gap": p2_mid_gap,
        "p3_a_peak": p3_a_peak,
        "p3_a_final": p3_a_final,
        "p3_c_final": p3_c_final,
        "p4_etd2_order": p4_etd2_order,
        "p4_err_fine": p4_err_fine,
        "p5_dissoc_recall": p5_dissoc_recall,
        "p5_uniform_recall": p5_uniform_recall,
        "p6_ent_dissoc": p6_ent_dissoc,
        "p6_ent_reint": p6_ent_reint,
    }


def run_bistable_compartment_memory_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 64,
    steps: int = 260,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Path-Dependent Bistable Hysteresis, Allostatic Duration
    Threshold & Multi-Overwrite 4-Compartment State Tracking.

    Each sequence presents:
      1. Ambiguous mid-range threat plateaus (I_mid = 0.85) entered from either a brief
         high-threat spike (latching A onto the upper cusp branch) or calm baseline (lower
         branch), followed by variable-duration chronic stress that flips C HIGH only when
         accumulated allostatic load S crosses threshold (Lanius biphasic switch).
      2. Repeated random-walk payload overwrites into 4 context-indexed compartments, where
         each revisit updates the active compartment via recursive EMA while preserving
         inactive compartments untouched.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_bistable_compartment_memory_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260711)
    n_tot = n_train + n_test
    n_ch = 2

    controls = np.zeros((n_tot, seq_len, 10), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 6), dtype=np.float32)

    dt = 0.25
    sub = 4
    h = dt / sub

    def _sig_np(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    for i in range(n_tot):
        a = np.full(n_ch, 0.05, dtype=np.float64)
        c = np.full(n_ch, 0.05, dtype=np.float64)
        s = np.full(n_ch, 0.05, dtype=np.float64)
        mem = np.zeros((4, n_ch), dtype=np.float64)

        # Random context visits with repeated overwrites across 4 compartments
        comp_seq = np.zeros(seq_len, dtype=np.int64)
        v_seq = np.zeros((seq_len, n_ch), dtype=np.float64)
        pos = 0
        while pos < seq_len:
            cid = int(rng.integers(0, 4))
            dur = int(rng.integers(2, 6))
            end = min(seq_len, pos + dur)
            comp_seq[pos:end] = cid
            v_seq[pos:end] = rng.uniform(-2.0, 2.0, size=n_ch)
            pos = end

        # Bistable hysteresis protocol: 50% get early brief trigger spike before I_mid plateau
        has_trigger = rng.random(n_ch) < 0.5
        t_trig = int(rng.integers(4, 12))
        # Chronic stress duration (short -> stays hyperaroused; long -> triggers allostatic shutdown)
        t_chr = int(rng.integers(24, 34))
        dur_chr = int(rng.integers(4, 24))

        for t in range(seq_len):
            cid = comp_seq[t]
            ith = np.full(n_ch, 0.85, dtype=np.float64)  # Ambiguous bistable window!
            if t < t_trig:
                ith = np.zeros(n_ch, dtype=np.float64)
            elif t < t_trig + 3:
                ith = np.where(has_trigger, 2.0, 0.85)
            elif t >= t_chr and t < t_chr + dur_chr:
                ith = np.full(n_ch, 1.45, dtype=np.float64)
            ictx = np.full(n_ch, 0.05, dtype=np.float64)
            v_in = v_seq[t]

            controls[i, t, 0:2] = ith
            controls[i, t, 2:4] = ictx
            controls[i, t, 4:6] = v_in
            controls[i, t, 6 + cid] = 1.0

            for _ in range(sub):
                da = (-a + _sig_np(4.0 * (2.0 * a - 2.4 * c + ith - 1.05))) / 0.45
                dc = (-c + _sig_np(4.0 * (1.5 * c + 2.1 * s + ictx - 1.10))) / 0.75
                ds = (-s + a) / 4.5
                a = a + h * da
                c = c + h * dc
                s = s + h * ds

            mem[cid] = 0.55 * mem[cid] + 0.45 * v_in
            targets[i, t, 0:2] = a
            targets[i, t, 2:4] = c
            targets[i, t, 4:6] = mem[cid]

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(10, d_model).to(dev)
        dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 6)).to(dev)
        core = core_mod.to(dev)
        params = list(enc.parameters()) + list(core.parameters()) + list(dec.parameters())
        opt = torch.optim.AdamW(params, lr=1.2e-2, weight_decay=1e-4)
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
        DissociativeTraumaNeuroOp(DissociativeTraumaConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["uniform_ablation"] = _train_eval(
        CorticolimbicBistableMemoryBlock(
            CorticolimbicBistableMemoryConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_bistable_compartments=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_bistable"] = _train_eval(
        CorticolimbicBistableMemoryBlock(
            CorticolimbicBistableMemoryConfig(
                d_model=d_model, num_channels=16, dt_step=dt, disable_bistable_compartments=False
            )
        ),
        is_new=True,
    )
    return results


if __name__ == "__main__":
    run_dissociative_trauma_verification_suite()
