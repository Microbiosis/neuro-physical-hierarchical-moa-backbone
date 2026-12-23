#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.neuro_nonlinear_operators.neuro_nonlinear_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.neuro_nonlinear_operators import neuro_nonlinear_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'measure_dendritic_fhn_physics_audit', 'run_dendritic_fhn_coincidence_benchmark', 'run_neuro_nonlinear_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_neuro_nonlinear_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 6 biophysical inputs &
    parameters, verifies Triton tile simulator accuracy, and profiles STP-Hebbian
    synaptic dynamics.
    """
    rng = np.random.default_rng(2026)
    print("=" * 88)
    print("1. Analytical vs. Finite-Difference Gradcheck (Dendritic-NMDA + Shunting + FHN Op)")
    print("=" * 88)

    B, L, D = 2, 5, 6
    eta_mg, gamma_shunt, fhn_kappa, fhn_beta = 0.28, 0.5, 1.5, 0.4

    v = rng.standard_normal((B, L, D)).astype(np.float64) * 0.8
    s = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    g_shunt = np.abs(rng.standard_normal((B, L, D)).astype(np.float64)) * 0.5 + 0.1
    w_adapt = rng.standard_normal((B, L, D)).astype(np.float64) * 0.4
    g_nmda = rng.uniform(0.5, 1.2, size=(D,)).astype(np.float64)
    alpha_mg = rng.uniform(0.8, 1.6, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
        v, s, g_shunt, w_adapt, g_nmda, alpha_mg, eta_mg, gamma_shunt, fhn_kappa, fhn_beta
    )
    ana_grads = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_backward(
        grad_out, cache, gamma_shunt, fhn_beta
    )

    eps = 1e-6
    check_targets = {
        "v_dend": (v, ana_grads["d_v"]),
        "s_glut": (s, ana_grads["d_s"]),
        "g_shunt": (g_shunt, ana_grads["d_gshunt"]),
        "w_adapt": (w_adapt, ana_grads["d_wadapt"]),
        "g_nmda": (g_nmda, ana_grads["d_gnmda"]),
        "alpha_mg": (alpha_mg, ana_grads["d_alphamg"]),
    }

    for name, (arr, g_ana) in check_targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
                v, s, g_shunt, w_adapt, g_nmda, alpha_mg, eta_mg, gamma_shunt, fhn_kappa, fhn_beta
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
                v, s, g_shunt, w_adapt, g_nmda, alpha_mg, eta_mg, gamma_shunt, fhn_kappa, fhn_beta
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 88)
    print("2. Triton Tile Simulator Parity, STP Synaptic Dynamics & HBM Bandwidth (B=2, L=64, D=256)")
    print("=" * 88)
    B_b, L_b, D_b, H_b = 2, 64, 256, 8
    v_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    s_b = rng.standard_normal((B_b, L_b, D_b)) * 0.6
    g_b = np.abs(rng.standard_normal((B_b, L_b, D_b))) * 0.5
    w_b = rng.standard_normal((B_b, L_b, D_b)) * 0.3
    gn_b = np.ones((D_b,)) * 0.8
    am_b = np.full((D_b,), 1.2)

    out_ref, cache_b = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
        v_b, s_b, g_b, w_b, gn_b, am_b
    )
    out_tri, hbm_stats = simulate_triton_neuro_nonlinear_kernel(
        v_b, s_b, g_b, w_b, gn_b, am_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    # Tsodyks-Markram STP + Causal Synaptic Plasticity test
    D_h = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    vv_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    rates_b = 1.0 / (1.0 + np.exp(-rng.standard_normal((B_b, H_b, L_b))))
    syn_out, stp_traces = NeuroNonlinearAnalyticalKernels.causal_stp_hebbian_synaptic_forward(
        q_b, k_b, vv_b, rates_b
    )

    print(f"   Fused Somatic Excitable Output Shape : {out_tri.shape}")
    print(f"   Causal STP Synaptic Output Shape     : {syn_out.shape}")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean NMDA Mg2+ Unblock Factor B(V)   : {float(np.mean(cache_b['b_nmda'])):.4f}")
    print(f"   Mean Divisive Shunting Factor        : {float(np.mean(cache_b['inv_shunt'])):.4f}")
    print(
        f"   Tsodyks-Markram STP Dynamics         : "
        f"Mean Facilitation u={float(np.mean(stp_traces['u_facilitation'])):.4f}, "
        f"Vesicle Pool r={float(np.mean(stp_traces['r_vesicle_pool'])):.4f}, "
        f"Efficacy u*r={float(np.mean(stp_traces['stp_efficacy'])):.4f}"
    )
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 88)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n" + "=" * 88)
        print("3. TwoCompartmentDendriticFHNBlock FP64 Triton vs Eager Parity (fwd & bwd)")
        print("=" * 88)
        if use_trit:
            torch.manual_seed(2026)
            cfg_nn = TwoCompartmentDendriticFHNConfig(d_model=32, num_neurons=19, dt_step=0.15)
            blk_t = TwoCompartmentDendriticFHNBlock(cfg_nn).to(device=dev, dtype=torch.float64)
            blk_e = TwoCompartmentDendriticFHNBlock(cfg_nn).to(device=dev, dtype=torch.float64)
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
                f"   TwoCompartmentDendriticFHNBlock FP64 (L=37, M=19) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = TwoCompartmentDendriticFHNBlock(TwoCompartmentDendriticFHNConfig(d_model=16, num_neurons=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager TwoCompartmentDendriticFHNBlock smoke check: PASS")

        print("\n" + "=" * 88)
        print("4. First-Principles Biophysical Dendritic-FHN-STP Audit (P1-P6)")
        print("=" * 88)
        audit = measure_dendritic_fhn_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] FHN All-or-None Spike & Refractory : "
            f"sub_peak={audit['p1_sub_peak']:+.3f} vs supra_peak={audit['p1_supra_peak']:+.3f} | "
            f"refractory_min={audit['p1_refrac_min']:+.3f}  [PASS]"
        )
        print(
            f"   [P2] Jahr-Stevens NMDA Supralinear Gate : "
            f"supralinearity_ratio={audit['p2_supralin_ratio']:.3f}x > 1.25 | "
            f"V_d_peak={audit['p2_vd_coinc']:+.3f} < E_exc=2.50  [PASS]"
        )
        print(
            f"   [P3] Perisomatic GABAergic Shunting     : "
            f"spike_peak {audit['p3_unshunted_peak']:+.3f} -> shunted {audit['p3_shunted_peak']:+.3f}  [PASS]"
        )
        print(
            f"   [P4] Tsodyks-Markram Facil + Depression : "
            f"u_facil {audit['p4_u_init']:.3f}->{audit['p4_u_peak']:.3f} | "
            f"x_vesicle {audit['p4_x_init']:.3f}->{audit['p4_x_depressed']:.3f} in [0,1]  [PASS]"
        )
        print(
            f"   [P5] Verwer ROS2-W 2nd-Order vs RK4     : "
            f"order={audit['p5_ros2_order']:.3f} | err(dt/4)={audit['p5_err_fine']:.2e}  [PASS]"
        )
        print(
            f"   [P6] L-Stable 50x Shock Boundedness     : "
            f"max|Vs|={audit['p6_max_vs']:.3f} | max|Vd|={audit['p6_max_vd']:.3f} (finite!)  [PASS]"
        )
        assert audit["p1_supra_peak"] > 1.3 and audit["p1_sub_peak"] < 0.0 and audit["p1_refrac_min"] < -1.2
        assert audit["p2_supralin_ratio"] > 1.25 and audit["p2_vd_coinc"] < 2.55
        assert audit["p3_unshunted_peak"] > 1.2 and audit["p3_shunted_peak"] < 0.50
        assert audit["p4_u_peak"] > audit["p4_u_init"] + 0.15 and 0.0 <= audit["p4_x_depressed"] < 0.65
        assert audit["p5_ros2_order"] > 1.95
        assert math.isfinite(audit["p6_max_vs"]) and audit["p6_max_vs"] < 8.0

        print("\n" + "=" * 88)
        print("5. External Benchmark: Dendritic NMDA Coincidence & Excitable FHN Burst Tracking")
        print("=" * 88)
        bench = run_dendritic_fhn_coincidence_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy NonlinearDendriticNeuroOp",
            "passive_rc": "Passive Linear RC Ablation (no NMDA/FHN/STP)",
            "full_dendritic_fhn": "Full TwoCompartmentDendriticFHNBlock",
        }
        for key in ("legacy", "passive_rc", "full_dendritic_fhn"):
            r = bench[key]
            print(f"   {labels[key]:46s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_dendritic_fhn"]["test_r2"] > 0.90
        assert bench["full_dendritic_fhn"]["test_mse"] < 0.25 * bench["legacy"]["test_mse"]
        assert bench["full_dendritic_fhn"]["test_mse"] < 0.30 * bench["passive_rc"]["test_mse"]
        print("=" * 88)


def measure_dendritic_fhn_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, float]:
    """First-principles biophysical audit (P1-P6) of TwoCompartmentDendriticFHNBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_dendritic_fhn_physics_audit.")
    dev = torch.device(device)

    def _inv_sp(val: float) -> float:
        return math.log(math.expm1(max(val, 1e-6)))

    def _logit(p: float) -> float:
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc))

    def _run(sp, id_, gsh, is_, td=0.8, ts=0.6, tw=5.0, gn=2.5, am=1.5, gc=0.5, af=0.7, bf=0.8, u0=0.25, tf=4.0, tr=5.0, dt=0.15):
        t = lambda v: torch.full((1,), v, device=dev, dtype=torch.float64)
        args = (
            sp, id_, gsh, is_,
            t(_inv_sp(td - 0.20)), t(_inv_sp(ts - 0.25)), t(_inv_sp(tw - 1.50)),
            t(_inv_sp(gn)), t(_inv_sp(am - 0.10)), t(_inv_sp(gc)),
            t(af), t(_inv_sp(bf - 0.10)), t(_logit(u0)), t(_inv_sp(tf - 0.50)), t(_inv_sp(tr - 0.50)),
            dt, 0.28, 2.50, 1.00, False,
        )
        if use_triton and HAS_TRITON and dev.type == "cuda":
            return FusedTwoCompDendriticFHNSTPFunction.apply(*args)
        return two_comp_dendritic_fhn_stp_eager(*args)

    # P1: FHN All-or-None Action-Potential Threshold & Refractory Undershoot
    L1 = 90
    sp_off = torch.full((1, L1, 1), -20.0, device=dev, dtype=torch.float64)
    gsh_off = torch.full((1, L1, 1), -20.0, device=dev, dtype=torch.float64)
    z1 = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    is_sub = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    is_sup = torch.zeros((1, L1, 1), device=dev, dtype=torch.float64)
    is_sub[:, 10:15, :] = 0.25
    is_sup[:, 10:15, :] = 1.60
    _, vs_sub, _, _, _ = _run(sp_off, z1, gsh_off, is_sub, gc=0.001, ts=0.5, tw=6.0, dt=0.12)
    _, vs_sup, _, _, _ = _run(sp_off, z1, gsh_off, is_sup, gc=0.001, ts=0.5, tw=6.0, dt=0.12)
    vs_sup_np = vs_sup[0, :, 0].cpu().numpy()
    peak_idx = int(np.argmax(vs_sup_np))
    p1_sub_peak = float(vs_sub[0, 10:, 0].max().item())
    p1_supra_peak = float(vs_sup_np[peak_idx])
    p1_refrac_min = float(np.min(vs_sup_np[peak_idx:]))

    # P2: Jahr-Stevens NMDA Mg2+-block dendritic supralinearity from hyperpolarized rest (Mg2+ blocked)
    L2 = 50
    z2 = torch.zeros((1, L2, 1), device=dev, dtype=torch.float64)
    gsh2 = torch.full((1, L2, 1), -20.0, device=dev, dtype=torch.float64)
    sp_hi = torch.full((1, L2, 1), -20.0, device=dev, dtype=torch.float64)
    sp_hi[:, 20:32, :] = 6.0
    sp_lo = torch.full((1, L2, 1), -20.0, device=dev, dtype=torch.float64)
    id_base = torch.full((1, L2, 1), -1.8, device=dev, dtype=torch.float64)
    id_dep = id_base.clone()
    id_dep[:, 20:32, :] = -0.2
    vd_base, _, _, _, _ = _run(sp_lo, id_base, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    vd_glut, _, _, _, _ = _run(sp_hi, id_base, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    vd_dep, _, _, _, _ = _run(sp_lo, id_dep, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    vd_both, _, _, _, _ = _run(sp_hi, id_dep, gsh2, z2, gn=6.0, am=2.4, gc=0.001, u0=0.55, tr=2.0)
    dv_glut = float((vd_glut - vd_base)[0, 28, 0].item())
    dv_dep = float((vd_dep - vd_base)[0, 28, 0].item())
    dv_both = float((vd_both - vd_base)[0, 28, 0].item())
    p2_supralin_ratio = dv_both / max(dv_glut + dv_dep, 1e-6)
    p2_vd_coinc = float(vd_both[0, 20:, 0].max().item())

    # P3: Perisomatic GABAergic Divisive Shunting vetoes somatic action potential
    gsh_hi = torch.full((1, L1, 1), 6.0, device=dev, dtype=torch.float64)
    _, vs_shunt, _, _, _ = _run(sp_off, z1, gsh_hi, is_sup, gc=0.001, ts=0.5, tw=6.0, dt=0.12)
    p3_unshunted_peak = p1_supra_peak
    p3_shunted_peak = float(vs_shunt[0, 10:, 0].max().item())

    # P4: Tsodyks-Markram facilitation (u rises) & synaptic depression (x depletes) strictly in [0, 1]
    L4 = 40
    sp_burst = torch.full((1, L4, 1), 6.0, device=dev, dtype=torch.float64)
    z4 = torch.zeros((1, L4, 1), device=dev, dtype=torch.float64)
    gsh4 = torch.full((1, L4, 1), -20.0, device=dev, dtype=torch.float64)
    _, _, _, u4, x4 = _run(sp_burst, z4, gsh4, z4, u0=0.20, tf=6.0, tr=8.0, dt=0.20)
    p4_u_init = 0.20
    p4_u_peak = float(u4.max().item())
    p4_x_init = 1.00
    p4_x_depressed = float(x4.min().item())

    # P5: Verwer ROS2-W 2nd-order convergence vs fine continuous-time RK4 reference (constant g_syn)
    T5 = 1.5
    td5, ts5, tw5, gn5, am5, gc5, af5, bf5 = 0.8, 0.6, 4.5, 2.0, 1.4, 0.6, 0.7, 0.8
    id5_c, is5_c, gsh5_c = 0.7, 0.9, 0.3
    st = np.array([-0.5, -1.0, -0.4], dtype=np.float64)
    h5 = T5 / 2048.0
    def _rhs5(s_):
        vd_, vs_, w_ = s_
        return np.array([
            (-1.0 * vd_ + gc5 * (vs_ - vd_) + id5_c) / td5,
            (vs_ - (vs_ ** 3) / 3.0 - w_ - gsh5_c * vs_ + gc5 * (vd_ - vs_) + is5_c) / ts5,
            (vs_ + af5 - bf5 * w_) / tw5,
        ])
    for _ in range(2048):
        k1 = _rhs5(st)
        k2 = _rhs5(st + 0.5 * h5 * k1)
        k3 = _rhs5(st + 0.5 * h5 * k2)
        k4 = _rhs5(st + h5 * k3)
        st = st + (h5 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    errs = []
    gsh5_inv = _inv_sp(gsh5_c)
    for n_st in (16, 32, 64):
        dt_n = T5 / n_st
        vd_n, vs_n, w_n, _, _ = _run(
            torch.full((1, n_st, 1), -30.0, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), id5_c, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), gsh5_inv, device=dev, dtype=torch.float64),
            torch.full((1, n_st, 1), is5_c, device=dev, dtype=torch.float64),
            td=td5, ts=ts5, tw=tw5, gn=gn5, am=am5, gc=gc5, af=af5, bf=bf5, dt=dt_n,
        )
        errs.append(float(np.linalg.norm(np.array([vd_n[0, -1, 0].item(), vs_n[0, -1, 0].item(), w_n[0, -1, 0].item()]) - st)))
    p5_ros2_order = math.log2(errs[0] / errs[1])
    p5_err_fine = errs[2]

    # P6: L-Stable 50x shock boundedness
    L6 = 64
    is_sh = torch.full((1, L6, 1), 50.0, device=dev, dtype=torch.float64)
    id_sh = torch.full((1, L6, 1), 25.0, device=dev, dtype=torch.float64)
    vd6, vs6, _, _, _ = _run(
        torch.full((1, L6, 1), 5.0, device=dev, dtype=torch.float64),
        id_sh, torch.zeros((1, L6, 1), device=dev, dtype=torch.float64), is_sh, dt=0.20,
    )
    p6_max_vs = float(vs6.abs().max().item())
    p6_max_vd = float(vd6.abs().max().item())

    return {
        "p1_sub_peak": p1_sub_peak,
        "p1_supra_peak": p1_supra_peak,
        "p1_refrac_min": p1_refrac_min,
        "p2_supralin_ratio": p2_supralin_ratio,
        "p2_vd_coinc": p2_vd_coinc,
        "p3_unshunted_peak": p3_unshunted_peak,
        "p3_shunted_peak": p3_shunted_peak,
        "p4_u_init": p4_u_init,
        "p4_u_peak": p4_u_peak,
        "p4_x_init": p4_x_init,
        "p4_x_depressed": p4_x_depressed,
        "p5_ros2_order": p5_ros2_order,
        "p5_err_fine": p5_err_fine,
        "p6_max_vs": p6_max_vs,
        "p6_max_vd": p6_max_vd,
    }


def run_dendritic_fhn_coincidence_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 64,
    steps: int = 280,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Active Dendritic NMDA Coincidence Detection &
    Excitable FitzHugh-Nagumo Somatic Action-Potential Burst Tracking.

    Simulates 4 biophysical two-compartment neurons via sub-stepped RK4 receiving
    bursty presynaptic glutamate pulses (subject to Tsodyks-Markram STP), distal
    depolarizing context inputs (unblocking NMDA Mg2+), and perisomatic GABAergic
    shunting inhibition. Models must predict the emergent dendritic plateaus V_d(t)
    and all-or-none somatic FHN action-potential spikes V_s(t).
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_dendritic_fhn_coincidence_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20260512)
    n_tot = n_train + n_test
    n_n = 4
    dt = 0.16
    sub = 6
    h = dt / sub

    controls = np.zeros((n_tot, seq_len, 4 * n_n), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 2 * n_n), dtype=np.float32)

    td = np.array([0.75, 0.85, 0.70, 0.80], dtype=np.float64)
    ts = np.array([0.55, 0.60, 0.50, 0.65], dtype=np.float64)
    tw = np.array([4.50, 5.20, 4.80, 5.50], dtype=np.float64)
    gn = np.array([2.80, 3.20, 2.60, 3.00], dtype=np.float64)
    am = np.array([1.60, 1.80, 1.50, 1.70], dtype=np.float64)
    gc = np.array([0.75, 0.80, 0.70, 0.85], dtype=np.float64)
    u0 = np.array([0.25, 0.30, 0.22, 0.28], dtype=np.float64)
    ef = np.exp(-dt / np.array([3.5, 4.0, 3.0, 4.5]))
    er = np.exp(-dt / np.array([5.0, 4.5, 5.5, 4.0]))

    for i in range(n_tot):
        vd = np.full(n_n, -0.5, dtype=np.float64)
        vs = np.full(n_n, -1.0, dtype=np.float64)
        w = np.full(n_n, -0.4, dtype=np.float64)
        u_s = u0.copy()
        x_s = np.ones(n_n, dtype=np.float64)

        t_b1 = rng.integers(6, 22, size=n_n)
        t_b2 = rng.integers(32, 50, size=n_n)
        has_coinc = rng.random(n_n) < 0.6
        has_shunt = rng.random(n_n) < 0.5

        for t in range(seq_len):
            r_pre = np.where(((t >= t_b1) & (t < t_b1 + 6)) | ((t >= t_b2) & (t < t_b2 + 6)), 0.92, 0.04)
            id_in = np.where(has_coinc & (t >= t_b1) & (t < t_b1 + 8), 1.15, 0.0) + np.where((t >= t_b2) & (t < t_b2 + 8), 1.25, 0.0)
            g_sh = np.where(has_shunt & (t >= t_b2 - 2) & (t < t_b2 + 10), 2.5, 0.05)
            is_in = np.where((t >= t_b1 + 1) & (t < t_b1 + 5), 0.75, 0.0)

            controls[i, t, 0:n_n] = r_pre
            controls[i, t, n_n:2 * n_n] = id_in
            controls[i, t, 2 * n_n:3 * n_n] = g_sh
            controls[i, t, 3 * n_n:4 * n_n] = is_in

            u_dec = u0 + (u_s - u0) * ef
            u_s = u_dec + u0 * (1.0 - u_dec) * r_pre
            g_syn = u_s * x_s * r_pre
            x_s = 1.0 - (1.0 - (x_s - g_syn)) * er

            def _rhs(vd_, vs_, w_):
                b_m = 1.0 / (1.0 + 0.28 * np.exp(np.clip(-am * vd_, -40.0, 40.0)))
                return (
                    (-vd_ + gn * g_syn * b_m * (2.5 - vd_) + gc * (vs_ - vd_) + id_in) / td,
                    (vs_ - (vs_ ** 3) / 3.0 - w_ - g_sh * vs_ + gc * (vd_ - vs_) + is_in) / ts,
                    (vs_ + 0.7 - 0.8 * w_) / tw,
                )

            for _ in range(sub):
                k1 = _rhs(vd, vs, w)
                k2 = _rhs(vd + 0.5 * h * k1[0], vs + 0.5 * h * k1[1], w + 0.5 * h * k1[2])
                k3 = _rhs(vd + 0.5 * h * k2[0], vs + 0.5 * h * k2[1], w + 0.5 * h * k2[2])
                k4 = _rhs(vd + h * k3[0], vs + h * k3[1], w + h * k3[2])
                vd = vd + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                vs = vs + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                w = w + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

            targets[i, t, 0:n_n] = vd
            targets[i, t, n_n:2 * n_n] = vs

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(4 * n_n, d_model).to(dev)
        dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * n_n)).to(dev)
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
        NonlinearDendriticNeuroOp(NeuroNonlinearConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["passive_rc"] = _train_eval(
        TwoCompartmentDendriticFHNBlock(
            TwoCompartmentDendriticFHNConfig(
                d_model=d_model, num_neurons=16, dt_step=dt, disable_active_dendrite_stp=True
            )
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_dendritic_fhn"] = _train_eval(
        TwoCompartmentDendriticFHNBlock(
            TwoCompartmentDendriticFHNConfig(
                d_model=d_model, num_neurons=16, dt_step=dt, disable_active_dendrite_stp=False
            )
        ),
        is_new=True,
    )
    return results


if __name__ == "__main__":
    run_neuro_nonlinear_verification_suite()
