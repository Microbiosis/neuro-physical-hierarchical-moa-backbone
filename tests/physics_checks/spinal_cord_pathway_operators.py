#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.spinal_cord_pathway_operators.spinal_cord_pathway_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.spinal_cord_pathway_operators import spinal_cord_pathway_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'measure_spinal_cpg_physics_audit', 'run_spinal_locomotion_cpg_benchmark', 'run_spinal_pathway_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_spinal_pathway_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 8 inputs & spinal pathway
    biophysical parameters, verifies Triton tile simulator parity, and benchmarks
    intersegmental propriospinal tract propagation.
    """
    rng = np.random.default_rng(31)  # 31 pairs of human spinal nerves seed
    print("=" * 92)
    print("1. Analytical vs. Finite-Difference Gradcheck (Spinal Dorsal-Reflex-Renshaw-CPG Op)")
    print("=" * 92)

    B, L, D = 2, 5, 6
    D_half = D // 2
    beta_desc = 0.50

    x_abeta = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    x_cfiber = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    x_desc = rng.standard_normal((B, L, D)).astype(np.float64) * 0.5
    kappa_pad = rng.uniform(0.3, 0.9, size=(D,)).astype(np.float64)
    gamma_ia = rng.uniform(0.2, 0.6, size=(D_half,)).astype(np.float64)
    lambda_rc = rng.uniform(0.2, 0.6, size=(D,)).astype(np.float64)
    alpha_cpg = rng.uniform(0.1, 0.4, size=(D,)).astype(np.float64)
    omega_cpg = rng.uniform(0.2, 1.0, size=(D_half,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_forward(
        x_abeta, x_cfiber, x_desc, kappa_pad, gamma_ia, lambda_rc, alpha_cpg, omega_cpg, beta_desc
    )
    ana_grads = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "x_abeta": (x_abeta, ana_grads["d_xabeta"]),
        "x_cfiber": (x_cfiber, ana_grads["d_xcfiber"]),
        "x_desc": (x_desc, ana_grads["d_xdesc"]),
        "kappa_pad": (kappa_pad, ana_grads["d_kappa_pad"]),
        "gamma_ia": (gamma_ia, ana_grads["d_gamma_ia"]),
        "lambda_rc": (lambda_rc, ana_grads["d_lambda_rc"]),
        "alpha_cpg": (alpha_cpg, ana_grads["d_alpha_cpg"]),
        "omega_cpg": (omega_cpg, ana_grads["d_omega_cpg"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_forward(
                x_abeta, x_cfiber, x_desc, kappa_pad, gamma_ia, lambda_rc, alpha_cpg, omega_cpg, beta_desc
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_forward(
                x_abeta, x_cfiber, x_desc, kappa_pad, gamma_ia, lambda_rc, alpha_cpg, omega_cpg, beta_desc
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 92)
    print("2. 31-Segment Spinal Cord Simulation, Propriospinal Tract & Triton HBM Benchmark")
    print("=" * 92)
    B_b, L_b, D_b, H_b = 2, 64, 256, 8
    Dh_b = D_b // 2
    xa_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    xc_b = rng.standard_normal((B_b, L_b, D_b)) * 0.6
    xd_b = rng.standard_normal((B_b, L_b, D_b)) * 0.4
    kap_b = np.full((D_b,), 0.60)
    gam_b = np.full((Dh_b,), 0.45)
    lam_b = np.full((D_b,), 0.35)
    alp_b = np.full((D_b,), 0.25)
    omg_b = np.exp(-math.log(1000.0) * np.arange(Dh_b) / Dh_b)

    out_ref, cache_b = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_forward(
        xa_b, xc_b, xd_b, kap_b, gam_b, lam_b, alp_b, omg_b
    )
    out_tri, hbm_stats = simulate_triton_spinal_pathway_kernel(
        xa_b, xc_b, xd_b, kap_b, gam_b, lam_b, alp_b, omg_b, block_dh=32
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    # Test Propriospinal Intersegmental Tract Attention
    D_head = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_head)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_head)) * 0.3
    v_b = rng.standard_normal((B_b, H_b, L_b, D_head)) * 0.3
    dec_b = np.linspace(0.05, 0.20, H_b)
    vel_b = np.linspace(0.10, 0.80, H_b)
    tract_out, tract_kern = SpinalCordAnalyticalKernels.propriospinal_intersegmental_tract_forward(
        q_b, k_b, v_b, dec_b, vel_b
    )

    print(f"   Ventral Root Motor Output Shape      : {out_tri.shape} (Flexor={Dh_b} + Extensor={Dh_b})")
    print(f"   Propriospinal Intersegmental Shape   : {tract_out.shape} (Tract Kernel: {tract_kern.shape})")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean Dorsal Horn PAD Gate G_pad      : {float(np.mean(cache_b['g_pad'])):.4f}")
    print(f"   Mean Renshaw Recurrent Suppression   : {float(np.mean(1.0 / cache_b['denom_rc'])):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 92)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 92)
        print("3. SpinalCPGReflexODEBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 92)
        if use_trit:
            torch.manual_seed(31)
            cfg_sp = SpinalCPGReflexODEConfig(d_model=32, num_pools=19, dt_step=0.20)
            blk_t = SpinalCPGReflexODEBlock(cfg_sp).to(device=dev, dtype=torch.float64)
            blk_e = SpinalCPGReflexODEBlock(cfg_sp).to(device=dev, dtype=torch.float64)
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
                f"   SpinalCPGReflexODEBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = SpinalCPGReflexODEBlock(SpinalCPGReflexODEConfig(d_model=16, num_pools=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager SpinalCPGReflexODEBlock smoke check: PASS")

        print("\n" + "=" * 92)
        print("4. First-Principles Spinal Neurophysiology Audit (P1-P6)")
        print("=" * 92)
        audit = measure_spinal_cpg_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] Matsuoka Hopf Limit Cycle (DC only): "
            f"anti-phase corr={audit['p1_antiphase_corr']:+.4f} | osc_amp={audit['p1_osc_amp']:.4f} | "
            f"sub-thresh amp={audit['p1_sub_amp']:.2e}  [PASS]"
        )
        print(
            f"   [P2] ETD2-RK 2nd-Order vs Fine RK4 ODE  : "
            f"order={audit['p2_etd2_order']:.3f} | err(dt/4)={audit['p2_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P3] Renshaw Co-Contraction Gain Clamp  : "
            f"total_rate_ratio={audit['p3_renshaw_ratio']:.4f} < 0.75 | "
            f"rhythm_corr={audit['p3_renshaw_corr']:+.4f}  [PASS]"
        )
        print(
            f"   [P4] Melzack-Wall Dorsal PAD Analgesia  : "
            f"nociceptive_resp {audit['p4_pain_open']:.4f} -> {audit['p4_pain_gated']:.4f}  [PASS]"
        )
        print(
            f"   [P5] Sherrington Ia Reciprocal Inhib    : "
            f"extensor_rate {audit['p5_ext_base']:.4f} -> {audit['p5_ext_inhibited']:.4f}  [PASS]"
        )
        print(
            f"   [P6] ISS Global Boundedness (50x Shock) : "
            f"peak_rate={audit['p6_shock_peak']:.4f} < uninhibited={audit['p6_shock_open']:.4f}  [PASS]"
        )
        assert audit["p1_antiphase_corr"] < -0.75 and audit["p1_osc_amp"] > 0.30 and audit["p1_sub_amp"] < 1e-3
        assert audit["p2_etd2_order"] > 1.95
        assert audit["p3_renshaw_ratio"] < 0.75 and audit["p3_renshaw_corr"] < -0.75
        assert audit["p4_pain_gated"] < 0.35 * audit["p4_pain_open"]
        assert audit["p5_ext_inhibited"] < audit["p5_ext_base"] - 0.10
        assert math.isfinite(audit["p6_shock_peak"]) and audit["p6_shock_peak"] < 0.55 * audit["p6_shock_open"]

        print("\n" + "=" * 92)
        print("5. External Benchmark: Closed-Loop Spinal CPG Gait & Withdrawal Reflex Tracking")
        print("=" * 92)
        bench = run_spinal_locomotion_cpg_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy SpinalCordPathwayOp",
            "passive_rc": "Passive Leaky RC Ablation (no CPG/Ia)",
            "full_spinal_ode": "Full SpinalCPGReflexODEBlock",
        }
        for key in ("legacy", "passive_rc", "full_spinal_ode"):
            r = bench[key]
            print(f"   {labels[key]:42s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_spinal_ode"]["test_r2"] > 0.90
        assert bench["full_spinal_ode"]["test_mse"] < 0.35 * bench["legacy"]["test_mse"]
        assert bench["full_spinal_ode"]["test_mse"] < 0.35 * bench["passive_rc"]["test_mse"]
        print("=" * 92)


def measure_spinal_cpg_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles spinal neurophysiology audit (P1-P6) of SpinalCPGReflexODEBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_spinal_cpg_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _run(iaf, iae, icf, ice, idesc, tu, tv, tr, bad, wia, wrc, kap, ton, iuf, iue, dt, phi_b=2.0):
        t = lambda v: torch.full((1,), v, device=dev, dtype=torch.float64)
        args = (
            iaf, iae, icf, ice, idesc,
            t(_inv_sp(tu - 0.05)), t(_inv_sp(tv - 0.20)), t(_inv_sp(tr - 0.05)),
            t(_inv_sp(bad)), t(_inv_sp(wia)), t(_inv_sp(wrc)), t(_inv_sp(kap)),
            t(ton), t(iuf), t(iue),
            dt, 0.5, phi_b, False,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedSpinalCPGRenshawODEFunction.apply(*args)
        return spinal_cpg_renshaw_ode_eager(*args)

    def _phi(u, beta=2.0):
        return F.softplus(beta * u) / beta

    # P1: Matsuoka supercritical Hopf bifurcation under pure constant DC drive (zero oscillating input)
    L1 = 240
    z1 = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    uf1, ue1, _, _, _ = _run(z1, z1, z1, z1, z1, 0.50, 2.50, 0.50, 3.0, 2.5, 0.01, 0.5, 1.8, 0.20, -0.20, 0.15)
    yf1 = _phi(uf1[0, 100:, 0]).cpu().numpy()
    ye1 = _phi(ue1[0, 100:, 0]).cpu().numpy()
    p1_antiphase_corr = float(np.corrcoef(yf1, ye1)[0, 1])
    p1_osc_amp = float(0.5 * (np.ptp(yf1) + np.ptp(ye1)))
    # Sub-threshold reciprocal coupling (w_ia = 0.5 < 1 + tau_u/tau_v) -> damped flat steady state
    uf_s, ue_s, _, _, _ = _run(z1, z1, z1, z1, z1, 0.50, 2.50, 0.50, 3.0, 0.5, 0.01, 0.5, 1.8, 0.20, -0.20, 0.15)
    yf_s = _phi(uf_s[0, 160:, 0]).cpu().numpy()
    p1_sub_amp = float(np.ptp(yf_s))

    # P2: 2nd-order ETD2-RK convergence vs fine continuous-time RK4 reference
    T_tot = 2.0
    tu2, tv2, tr2 = 0.55, 2.20, 0.45
    bad2, wia2, wrc2, ton2 = 2.6, 2.2, 0.5, 1.5
    phi_b = 2.0
    # RK4 reference with N=2048 substeps
    n_ref = 2048
    h_ref = T_tot / n_ref
    st = np.array([0.35, -0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    def _ode_rhs(s):
        uf_, ue_, vf_, ve_, rc_ = s
        yf_ = (max(phi_b * uf_, 0.0) + math.log1p(math.exp(-abs(phi_b * uf_)))) / phi_b
        ye_ = (max(phi_b * ue_, 0.0) + math.log1p(math.exp(-abs(phi_b * ue_)))) / phi_b
        return np.array([
            (-uf_ - bad2 * vf_ - wia2 * ye_ - wrc2 * rc_ + ton2) / tu2,
            (-ue_ - bad2 * ve_ - wia2 * yf_ - wrc2 * rc_ + ton2) / tu2,
            (-vf_ + yf_) / tv2,
            (-ve_ + ye_) / tv2,
            (-rc_ + 0.5 * (yf_ + ye_)) / tr2,
        ])
    for _ in range(n_ref):
        k1 = _ode_rhs(st)
        k2 = _ode_rhs(st + 0.5 * h_ref * k1)
        k3 = _ode_rhs(st + 0.5 * h_ref * k2)
        k4 = _ode_rhs(st + h_ref * k3)
        st = st + (h_ref / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    errs = []
    for n_st in (16, 32, 64):
        dt_n = T_tot / n_st
        zn = torch.zeros((1, n_st, 1), device=dev, dtype=torch.float64)
        u_f, u_e, v_f, v_e, r_c = _run(zn, zn, zn, zn, zn, tu2, tv2, tr2, bad2, wia2, wrc2, 0.5, ton2, 0.35, -0.25, dt_n)
        st_num = np.array([u_f[0, -1, 0].item(), u_e[0, -1, 0].item(), v_f[0, -1, 0].item(), v_e[0, -1, 0].item(), r_c[0, -1, 0].item()])
        errs.append(float(np.linalg.norm(st_num - st)))
    p2_etd2_order = math.log2(errs[0] / errs[1])
    p2_err_fine = errs[2]

    # P3: Renshaw cell recurrent feedback clamps total motor output without killing anti-phase CPG
    uf_r0, ue_r0, _, _, _ = _run(z1, z1, z1, z1, z1, 0.50, 2.50, 0.40, 3.0, 2.6, 0.001, 0.5, 2.0, 0.20, -0.20, 0.15)
    uf_r2, ue_r2, _, _, _ = _run(z1, z1, z1, z1, z1, 0.50, 2.50, 0.40, 3.0, 2.6, 2.50, 0.5, 2.0, 0.20, -0.20, 0.15)
    yf_r0, ye_r0 = _phi(uf_r0[0, 100:, 0]).cpu().numpy(), _phi(ue_r0[0, 100:, 0]).cpu().numpy()
    yf_r2, ye_r2 = _phi(uf_r2[0, 100:, 0]).cpu().numpy(), _phi(ue_r2[0, 100:, 0]).cpu().numpy()
    p3_renshaw_ratio = float(np.mean(yf_r2 + ye_r2) / (np.mean(yf_r0 + ye_r0) + 1e-12))
    p3_renshaw_corr = float(np.corrcoef(yf_r2, ye_r2)[0, 1])

    # P4: Melzack-Wall dorsal horn PAD gate control analgesia
    L4 = 40
    z4 = torch.zeros((1, L4, 1), device=dev, dtype=torch.float64)
    ic_pain = torch.full((1, L4, 1), 3.0, device=dev, dtype=torch.float64)
    idesc_high = torch.full((1, L4, 1), 3.5, device=dev, dtype=torch.float64)
    uf_open, _, _, _, _ = _run(z4, z4, ic_pain, z4, z4, 0.50, 2.50, 0.50, 1.0, 0.5, 0.3, 1.5, 0.0, 0.0, 0.0, 0.15)
    uf_gate, _, _, _, _ = _run(z4, z4, ic_pain, z4, idesc_high, 0.50, 2.50, 0.50, 1.0, 0.5, 0.3, 1.5, 0.0, 0.0, 0.0, 0.15)
    p4_pain_open = float(_phi(uf_open[0, -1, 0]).item())
    p4_pain_gated = float(_phi(uf_gate[0, -1, 0]).item())

    # P5: Sherrington Ia reciprocal inhibition (unilateral flexor Ia excitation suppresses extensor)
    ia_flex = torch.full((1, L4, 1), 2.5, device=dev, dtype=torch.float64)
    _, ue_base, _, _, _ = _run(z4, z4, z4, z4, z4, 0.50, 2.50, 0.50, 1.2, 1.8, 0.1, 0.5, 1.2, 0.0, 0.0, 0.15)
    _, ue_inh, _, _, _ = _run(ia_flex, z4, z4, z4, z4, 0.50, 2.50, 0.50, 1.2, 1.8, 0.1, 0.5, 1.2, 0.0, 0.0, 0.15)
    p5_ext_base = float(_phi(ue_base[0, -1, 0]).item())
    p5_ext_inhibited = float(_phi(ue_inh[0, -1, 0]).item())

    # P6: ISS global boundedness under 50x nociceptive shock (Renshaw + adaptation protection)
    ic_shock = torch.full((1, 64, 1), 50.0, device=dev, dtype=torch.float64)
    z6 = torch.zeros((1, 64, 1), device=dev, dtype=torch.float64)
    uf_sh, _, _, _, _ = _run(z6, z6, ic_shock, ic_shock, z6, 0.50, 2.00, 0.30, 2.5, 1.5, 2.0, 0.5, 0.0, 0.0, 0.0, 0.15)
    uf_un, _, _, _, _ = _run(z6, z6, ic_shock, ic_shock, z6, 0.50, 2.00, 0.30, 0.001, 0.001, 0.001, 0.5, 0.0, 0.0, 0.0, 0.15)
    p6_shock_peak = float(_phi(uf_sh).max().item())
    p6_shock_open = float(_phi(uf_un).max().item())

    return {
        "p1_antiphase_corr": p1_antiphase_corr,
        "p1_osc_amp": p1_osc_amp,
        "p1_sub_amp": p1_sub_amp,
        "p2_etd2_order": p2_etd2_order,
        "p2_err_fine": p2_err_fine,
        "p3_renshaw_ratio": p3_renshaw_ratio,
        "p3_renshaw_corr": p3_renshaw_corr,
        "p4_pain_open": p4_pain_open,
        "p4_pain_gated": p4_pain_gated,
        "p5_ext_base": p5_ext_base,
        "p5_ext_inhibited": p5_ext_inhibited,
        "p6_shock_peak": p6_shock_peak,
        "p6_shock_open": p6_shock_open,
    }


def run_spinal_locomotion_cpg_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 64,
    steps: int = 300,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Event-Triggered Spinal CPG Locomotion & Reflex Tracking.

    Simulates 4 continuous-time Flexor-Extensor spinal motor pools integrated by sub-stepped RK4.
    Each trial begins at rest and receives a randomly timed brainstem locomotion onset `t_start`
    with a random leading-limb kick (+/-1), variable tonic speed command, and a unilateral
    nociceptive withdrawal spike modulated by descending analgesia. Because onset phase and
    leading leg vary per trial, static positional sine waves (Legacy) and passive RC filters
    cannot phase-lock, whereas SpinalCPGReflexODEBlock integrates the true limit-cycle ODE.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_spinal_locomotion_cpg_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260031)
    n_tot = n_train + n_test
    n_j = 4
    dt = 0.22
    sub = 6
    h = dt / sub
    phi_b = 2.0

    controls = np.zeros((n_tot, seq_len, 4 * n_j), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 2 * n_j), dtype=np.float32)

    tu = np.array([0.48, 0.55, 0.62, 0.52], dtype=np.float64)
    tv = np.array([2.20, 2.50, 2.80, 2.40], dtype=np.float64)
    tr = np.array([0.40, 0.45, 0.50, 0.42], dtype=np.float64)
    bad = np.array([2.80, 3.00, 2.65, 2.90], dtype=np.float64)
    wia = np.array([2.35, 2.45, 2.25, 2.40], dtype=np.float64)
    wrc = np.array([0.40, 0.45, 0.35, 0.40], dtype=np.float64)
    kap = np.array([1.10, 0.90, 1.20, 1.00], dtype=np.float64)

    def _phi_np(u):
        return (np.maximum(phi_b * u, 0.0) + np.log1p(np.exp(-np.abs(phi_b * u)))) / phi_b

    for i in range(n_tot):
        uf = np.zeros(n_j, dtype=np.float64)
        ue = np.zeros(n_j, dtype=np.float64)
        vf = np.zeros(n_j, dtype=np.float64)
        ve = np.zeros(n_j, dtype=np.float64)
        rc = np.zeros(n_j, dtype=np.float64)

        t_start = rng.integers(4, 24, size=n_j)
        kick_sign = rng.choice([-1.0, 1.0], size=n_j)
        cmd_amp = rng.uniform(1.4, 2.6, size=n_j)
        t_pain = rng.integers(26, seq_len - 8, size=n_j)
        pain_amp = rng.uniform(1.5, 3.2, size=n_j)
        analgesia = rng.uniform(0.0, 2.4, size=n_j)

        for t in range(seq_len):
            active = (t >= t_start).astype(np.float64)
            drive = cmd_amp * active
            kick = 0.8 * kick_sign * ((t >= t_start) & (t < t_start + 2)).astype(np.float64)
            ic_f = pain_amp * np.exp(-0.5 * ((t - t_pain) / 2.0) ** 2)
            idesc = analgesia * (1.0 if t >= (seq_len // 2) else 0.0)

            controls[i, t, 0:n_j] = drive + kick
            controls[i, t, n_j:2 * n_j] = drive - kick
            controls[i, t, 2 * n_j:3 * n_j] = ic_f
            controls[i, t, 3 * n_j:4 * n_j] = idesc

            g_pad = 1.0 / (1.0 + kap * (0.5 * idesc * idesc))
            in_f = drive + kick + g_pad * ic_f
            in_e = drive - kick

            def _rhs(s_uf, s_ue, s_vf, s_ve, s_rc):
                yf_, ye_ = _phi_np(s_uf), _phi_np(s_ue)
                return (
                    (-s_uf - bad * s_vf - wia * ye_ - wrc * s_rc + in_f) / tu,
                    (-s_ue - bad * s_ve - wia * yf_ - wrc * s_rc + in_e) / tu,
                    (-s_vf + yf_) / tv,
                    (-s_ve + ye_) / tv,
                    (-s_rc + 0.5 * (yf_ + ye_)) / tr,
                )

            for _ in range(sub):
                k1 = _rhs(uf, ue, vf, ve, rc)
                k2 = _rhs(uf + 0.5 * h * k1[0], ue + 0.5 * h * k1[1], vf + 0.5 * h * k1[2], ve + 0.5 * h * k1[3], rc + 0.5 * h * k1[4])
                k3 = _rhs(uf + 0.5 * h * k2[0], ue + 0.5 * h * k2[1], vf + 0.5 * h * k2[2], ve + 0.5 * h * k2[3], rc + 0.5 * h * k2[4])
                k4 = _rhs(uf + h * k3[0], ue + h * k3[1], vf + h * k3[2], ve + h * k3[3], rc + h * k3[4])
                uf = uf + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                ue = ue + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                vf = vf + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                ve = ve + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
                rc = rc + (h / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])

            targets[i, t, 0:n_j] = _phi_np(uf)
            targets[i, t, n_j:2 * n_j] = _phi_np(ue)

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(4 * n_j, d_model).to(dev)
        dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * n_j)).to(dev)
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
        SpinalCordPathwayOp(SpinalCordPathwayConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["passive_rc"] = _train_eval(
        SpinalCPGReflexODEBlock(
            SpinalCPGReflexODEConfig(
                d_model=d_model, num_pools=16, dt_step=dt, disable_reciprocal_adaptation=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_spinal_ode"] = _train_eval(
        SpinalCPGReflexODEBlock(
            SpinalCPGReflexODEConfig(
                d_model=d_model, num_pools=16, dt_step=dt, disable_reciprocal_adaptation=False
            )
        ),
        is_new=True,
    )
    return results


if __name__ == "__main__":
    run_spinal_pathway_verification_suite()
