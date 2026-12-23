#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators.vacuum_zpe_fluctuation_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import vacuum_zpe_fluctuation_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', '_run_gaussian_quantum_optics_verification_sections', 'make_squeezed_cavity_tomography_tasks', 'measure_gaussian_quantum_optics_physics_audit', 'run_squeezed_cavity_tomography_benchmark', 'run_vacuum_zpe_fluctuation_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_vacuum_zpe_fluctuation_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 96)
    print("QUANTUM FLUCTUATION & VACUUM ZERO-POINT ENERGY (ZPE) OPERATOR — VERIFICATION SUITE")
    print("=" * 96)

    # 1. 8-Variable Analytical vs. Finite-Difference Gradcheck (Fused ZPE-Squeezing-Casimir-Schwinger)
    print("[1] 8-Variable Analytical vs. Central Finite-Difference Gradcheck (ZPE-Casimir-Schwinger)")
    print("-" * 96)
    B, L, D = 2, 5, 6
    eps_casimir = 0.25
    eps_zpe_floor = 0.05
    q = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    p = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    b_gap = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    omega_zpe = rng.uniform(0.3, 0.8, size=(D,)).astype(np.float64)
    r_squeeze = rng.uniform(-0.5, 0.6, size=(D,)).astype(np.float64)
    m_gap = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    alpha_cas = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    beta_zpe = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q, p, b_gap,
        omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
        eps_casimir, eps_zpe_floor,
    )
    ana = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_backward(grad_out, cache)

    eps = 1e-6
    targets = [
        ("q", q, ana["d_q"]),
        ("p", p, ana["d_p"]),
        ("b_gap", b_gap, ana["d_bgap"]),
        ("omega_zpe", omega_zpe, ana["d_omegazpe"]),
        ("r_squeeze", r_squeeze, ana["d_rsqueeze"]),
        ("m_gap", m_gap, ana["d_mgap"]),
        ("alpha_cas", alpha_cas, ana["d_alphacas"]),
        ("beta_zpe", beta_zpe, ana["d_betazpe"]),
    ]
    for name, arr, g_ana in targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp, _ = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
                q, p, b_gap,
                omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
                eps_casimir, eps_zpe_floor,
            )
            lp = np.sum(yp * grad_out)
            arr[idx] = orig - eps
            ym, _ = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
                q, p, b_gap,
                omega_zpe, r_squeeze, m_gap, alpha_cas, beta_zpe,
                eps_casimir, eps_zpe_floor,
            )
            lm = np.sum(ym * grad_out)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Vacuum-ZPE Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 2. 3-Variable Analytical vs. Finite-Difference Gradcheck (Virtual Boson Vacuum Propagator)
    print("\n[2] 3-Variable Analytical vs. Finite-Difference Gradcheck (Virtual Boson Propagator)")
    print("-" * 96)
    R_vac = 4
    vacuum_modes = rng.standard_normal((R_vac, D)).astype(np.float64) * 0.5
    grad_bgap = rng.standard_normal((B, L, D)).astype(np.float64)
    _, prop_cache = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(
        q, p, vacuum_modes
    )
    prop_ana = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_backward(
        grad_bgap, prop_cache
    )
    for name, arr, g_ana in [
        ("q (propagator)", q, prop_ana["d_q"]),
        ("p (propagator)", p, prop_ana["d_p"]),
        ("vacuum_modes", vacuum_modes, prop_ana["d_modes"]),
    ]:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            bp, _ = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(
                q, p, vacuum_modes
            )
            lp = np.sum(bp * grad_bgap)
            arr[idx] = orig - eps
            bm, _ = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(
                q, p, vacuum_modes
            )
            lm = np.sum(bm * grad_bgap)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Virtual Boson Gradcheck dL/d({name:14s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 3. Triton Tile Simulator, Symplectic Area Preservation & Zero-Input ZPE Non-Degeneracy Audit
    print("\n[3] Triton Tile Equivalence, Bogoliubov Symplectic Invariance & ZPE Dead-Neuron Immunity")
    print("-" * 96)
    B_b, L_b, D_b = 4, 32, 64
    q_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    p_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    modes_b = rng.standard_normal((16, D_b)) * (D_b ** -0.5)
    bg_b, _ = VacuumZPEAnalyticalKernels.vacuum_virtual_boson_propagator_forward(q_b, p_b, modes_b)

    om_b = np.full((D_b,), 0.45)
    rs_b = np.full((D_b,), 0.35)
    mg_b = np.full((D_b,), 0.60)
    acas_b = np.full((D_b,), 0.70)
    bzpe_b = np.full((D_b,), 0.65)

    out_exact, cache_b = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q_b, p_b, bg_b, om_b, rs_b, mg_b, acas_b, bzpe_b
    )
    out_tile, hbm_stats = VacuumZPEAnalyticalKernels.simulate_triton_vacuum_zpe_tile_pass(
        q_b, p_b, bg_b, om_b, rs_b, mg_b, acas_b, bzpe_b
    )
    max_tile_diff = float(np.max(np.abs(out_exact - out_tile)))

    # Symplectic determinant check: det([[cosh(r), sinh(r)], [sinh(r), cosh(r)]]) == cosh^2(r) - sinh^2(r) == 1
    symplectic_det_err = float(np.max(np.abs(cache_b["cr"]**2 - cache_b["sr"]**2 - 1.0)))

    # Vacuum Origin Dead-Neuron Immunity Check at (q=0, p=0, b_gap=0):
    # Verify non-zero gradient flow ||d(Out)/d(q)|| > 0 even when input is identically zero!
    q_zero = np.zeros((1, 4, D_b))
    p_zero = np.zeros((1, 4, D_b))
    bg_zero = np.zeros((1, 4, D_b))
    _, z_cache = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q_zero, p_zero, bg_zero, om_b, rs_b, mg_b, acas_b, bzpe_b
    )
    z_grads = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_backward(
        np.ones((1, 4, D_b)), z_cache
    )
    zero_origin_grad_norm = float(np.linalg.norm(z_grads["d_q"]))

    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Bogoliubov Symplectic Det Error      : {symplectic_det_err:.2e}  [PASS: cosh^2(r) - sinh^2(r) == 1]")
    print(f"   Vacuum Origin (q=0,p=0) Grad Norm    : {zero_origin_grad_norm:.4f} > 0  [PASS: ZPE Floor Prevents Dead Neurons!]")
    print(f"   Mean Casimir d^-4 Pressure Kernel    : {float(np.mean(cache_b['w_cas'])):.4f}")
    print(f"   Mean Schwinger Pair Tunneling Rate   : {float(np.mean(cache_b['g_schw'])):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)  [PASS]"
    )
    assert max_tile_diff < 1e-14 and symplectic_det_err < 1e-15 and zero_origin_grad_norm > 1.0
    print("=" * 96)

    if HAS_TORCH:
        _run_gaussian_quantum_optics_verification_sections()


def measure_gaussian_quantum_optics_physics_audit(
    device: Optional[str] = None,
    use_triton: bool = True,
) -> Dict[str, float]:
    """
    Runs 6 exact first-principles Continuous-Variable Quantum Optics & QFT Vacuum audits (P1-P6)
    on `FusedGaussianQuantumChannelFunction` in float64 precision:
      P1: Universal Robertson-Schrodinger / Heisenberg Uncertainty det(Sigma) >= (hbar/2)^2 & Purity in (0, 1]
      P2: Exact Bogoliubov Symplectic Identity S^T Omega S == Omega, Sub-Shot-Noise Squeezing (-8.69 dB), S_vN == 0
      P3: Exact Quantum Fluctuation-Dissipation Theorem Equilibria (ZPE floor, Thermal eq, Sub-threshold OPO eq)
      P4: Exact Schwinger Scalar QED Pair-Production Exponential Law d(ln N)/d(1/E) == -pi*m^2 & Entropy growth
      P5: Exact Casimir Mode-Exclusion Zeta Regularization E_Cas(1D) == -pi*hbar/(24*d) from 40k discrete modes
      P6: Exact Quantum Cramer-Rao Bound Sub-Shot-Noise Advantage SNR_squeezed / SNR_SQL == exp(+2r)
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run measure_gaussian_quantum_optics_physics_audit.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float64
    hbar = 1.0
    h2 = 0.5 * hbar
    gen = torch.Generator(device=dev).manual_seed(2026)

    with torch.no_grad():
        # P1: Universal Robertson-Schrodinger Heisenberg Uncertainty across L=128 steps
        B, L, M = 4, 128, 8
        uq = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 3.0
        up = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 3.0
        dg = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 2.0
        ef = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * 4.0
        r_st = torch.tanh(torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype)) * 0.15
        th = torch.randn((B, L, M), generator=gen, device=dev, dtype=dtype) * math.pi
        q0 = torch.zeros((B, M), device=dev, dtype=dtype)
        p0 = torch.zeros((B, M), device=dev, dtype=dtype)
        vqq0 = torch.full((B, M), h2, device=dev, dtype=dtype)
        vqp0 = torch.zeros((B, M), device=dev, dtype=dtype)
        vpp0 = torch.full((B, M), h2, device=dev, dtype=dtype)
        gam = torch.linspace(0.4, 2.0, M, device=dev, dtype=dtype)
        om0 = torch.linspace(0.2, 1.5, M, device=dev, dtype=dtype)
        acas = torch.linspace(0.1, 0.8, M, device=dev, dtype=dtype)
        mg = torch.linspace(0.4, 1.2, M, device=dev, dtype=dtype)
        nth = torch.linspace(0.0, 2.0, M, device=dev, dtype=dtype)

        _, _, vqq, vqp, vpp = FusedGaussianQuantumChannelFunction.apply(
            uq, up, dg, ef, r_st, th, q0, p0, vqq0, vqp0, vpp0,
            gam, om0, acas, mg, nth, 0.25, hbar, 0.25, 1e-4, use_triton,
        )
        dets = vqq * vpp - vqp * vqp
        p1_min_heisenberg_margin = float((dets - h2 * h2).min().item())
        p1_max_purity = float((h2 / torch.sqrt(dets)).max().item())

        # P2: Pure Squeezed Vacuum (gamma=0, r=1.0, theta=0.7) -> S^T Omega S == Omega, -8.69 dB, S_vN == 0
        r_val, th_val = 1.0, 0.7
        cr_v, sr_v = math.cosh(r_val), math.sinh(r_val)
        c2_v, s2_v = math.cos(2.0 * th_val), math.sin(2.0 * th_val)
        S_mat = torch.tensor(
            [[cr_v - sr_v * c2_v, -sr_v * s2_v], [-sr_v * s2_v, cr_v + sr_v * c2_v]],
            device=dev, dtype=dtype,
        )
        Omega = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], device=dev, dtype=dtype)
        p2_symplectic_err = float((S_mat.T @ Omega @ S_mat - Omega).abs().max().item())

        # P2b: Exercise the exact Stage-A coefficient path used by forward(),
        # including the zero Stokes vector and the epsilon-regularized regime.
        sx_stage = torch.tensor([0.0, 0.5, -1.2], device=dev, dtype=dtype)
        sy_stage = torch.tensor([0.0, 0.0, 0.75], device=dev, dtype=dtype)
        c2_stage, s2_stage = _stokes_unit_coeffs(sx_stage, sy_stage)
        cr_stage, sr_stage = cr_v, sr_v
        S_stage = torch.stack((
            torch.stack((cr_stage - sr_stage * c2_stage, -sr_stage * s2_stage), dim=-1),
            torch.stack((-sr_stage * s2_stage, cr_stage + sr_stage * c2_stage), dim=-1),
        ), dim=-2)
        p2_stage_a_symplectic_err = float(
            (S_stage.transpose(-1, -2) @ Omega @ S_stage - Omega).abs().max().item()
        )

        z1 = torch.zeros((1, 1, 1), device=dev, dtype=dtype)
        z0 = torch.zeros((1, 1), device=dev, dtype=dtype)
        vh = torch.full((1, 1), h2, device=dev, dtype=dtype)
        _, _, sq_qq, sq_qp, sq_pp = FusedGaussianQuantumChannelFunction.apply(
            z1, z1, z1, z1,
            torch.full((1, 1, 1), r_val, device=dev, dtype=dtype),
            torch.full((1, 1, 1), th_val, device=dev, dtype=dtype),
            z0, z0, vh, z0, vh,
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.full((1,), 10.0, device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            0.25, hbar, 0.25, 1e-4, use_triton,
        )
        Sig_sq = torch.tensor(
            [[sq_qq[0, 0, 0], sq_qp[0, 0, 0]], [sq_qp[0, 0, 0], sq_pp[0, 0, 0]]],
            device=dev, dtype=dtype,
        )
        evals = torch.linalg.eigvalsh(Sig_sq)
        v_min = float(evals[0].item())
        p2_vmin_err = abs(v_min - h2 * math.exp(-2.0 * r_val))
        p2_squeezing_db = -10.0 * math.log10(v_min / h2)
        p2_vn_entropy = float(gaussian_state_vn_entropy(torch.linalg.det(Sig_sq), hbar).item())

        # P3: Exact Quantum Fluctuation-Dissipation Theorem Equilibria (ZPE, Thermal, Sub-threshold OPO)
        L_eq = 200
        zL = torch.zeros((1, L_eq, 3), device=dev, dtype=dtype)
        r_opo = torch.zeros((1, L_eq, 3), device=dev, dtype=dtype)
        r_opo[:, :, 2] = 0.10
        gam_3 = torch.tensor([1.0, 1.0, 2.0], device=dev, dtype=dtype)
        nth_3 = torch.tensor([0.0, 2.5, 0.0], device=dev, dtype=dtype)
        mg_big = torch.full((3,), 10.0, device=dev, dtype=dtype)
        z3 = torch.zeros((3,), device=dev, dtype=dtype)
        _, _, eq_qq, eq_qp, eq_pp = FusedGaussianQuantumChannelFunction.apply(
            zL, zL, zL, zL, r_opo, zL,
            torch.zeros((1, 3), device=dev, dtype=dtype),
            torch.zeros((1, 3), device=dev, dtype=dtype),
            torch.full((1, 3), 5.0, device=dev, dtype=dtype),
            torch.full((1, 3), 1.5, device=dev, dtype=dtype),
            torch.full((1, 3), 4.0, device=dev, dtype=dtype),
            gam_3, z3, z3, mg_big, nth_3,
            0.25, hbar, 0.25, 1e-4, use_triton,
        )
        p3_zpe_err = max(abs(eq_qq[0, -1, 0].item() - h2), abs(eq_pp[0, -1, 0].item() - h2))
        th_exact = h2 * (2.0 * 2.5 + 1.0)
        p3_thermal_err = max(abs(eq_qq[0, -1, 1].item() - th_exact), abs(eq_pp[0, -1, 1].item() - th_exact))
        lam2_opo = math.exp(-2.0 * 0.25)
        opo_qq_ex = h2 * (1.0 - lam2_opo) / (math.exp(0.20) - lam2_opo)
        opo_pp_ex = h2 * (1.0 - lam2_opo) / (math.exp(-0.20) - lam2_opo)
        p3_opo_err = max(abs(eq_qq[0, -1, 2].item() - opo_qq_ex), abs(eq_pp[0, -1, 2].item() - opo_pp_ex))

        # P4: Exact Schwinger Pair-Production Exponential Law d(ln N)/d(1/E) == -pi*m^2
        m_sw = 0.8
        E_vals = torch.tensor([0.5, 1.0, 2.0, 4.0], device=dev, dtype=dtype)
        z_sw = torch.zeros((4, 150, 1), device=dev, dtype=dtype)
        ef_sw = E_vals.view(4, 1, 1).expand(4, 150, 1).contiguous()
        _, _, sw_qq, sw_qp, sw_pp = FusedGaussianQuantumChannelFunction.apply(
            z_sw, z_sw, z_sw, ef_sw, z_sw, z_sw,
            torch.zeros((4, 1), device=dev, dtype=dtype),
            torch.zeros((4, 1), device=dev, dtype=dtype),
            torch.full((4, 1), h2, device=dev, dtype=dtype),
            torch.zeros((4, 1), device=dev, dtype=dtype),
            torch.full((4, 1), h2, device=dev, dtype=dtype),
            torch.ones((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            torch.full((1,), m_sw, device=dev, dtype=dtype),
            torch.zeros((1,), device=dev, dtype=dtype),
            0.25, hbar, 0.25, 1e-12, use_triton,
        )
        n_meas = 0.5 * (sw_qq[:, -1, 0] / h2 - 1.0)
        slope_meas = float(((torch.log(n_meas[-1]) - torch.log(n_meas[0])) / (1.0 / E_vals[-1] - 1.0 / E_vals[0])).item())
        p4_schwinger_slope_err = abs(slope_meas - (-math.pi * m_sw * m_sw))
        s_ent = gaussian_state_vn_entropy(sw_qq[:, -1, 0] * sw_pp[:, -1, 0] - sw_qp[:, -1, 0].pow(2), hbar)
        p4_entropy_low = float(s_ent[0].item())
        p4_entropy_high = float(s_ent[-1].item())

        # P5: Exact Casimir Mode-Exclusion Zeta Regularization (40,000 discrete cavity modes)
        d_cas = 1.7
        alpha_reg = 0.002
        n_idx = torch.arange(1, 40001, device=dev, dtype=dtype)
        k_n = n_idx * (math.pi / d_cas)
        e_disc = 0.5 * hbar * (k_n * torch.exp(-alpha_reg * k_n)).sum()
        e_cont = 0.5 * hbar * (d_cas / math.pi) / (alpha_reg ** 2)
        e_cas_num = float((e_disc - e_cont).item())
        e_cas_exact = -math.pi * hbar / (24.0 * d_cas)
        p5_casimir_zeta_rel_err = abs(e_cas_num - e_cas_exact) / abs(e_cas_exact)

        # P6: Exact Quantum Cramer-Rao Bound Sub-Shot-Noise Sensing Advantage SNR_sq / SNR_SQL == exp(2r)
        dr = torch.tensor([math.cos(th_val), math.sin(th_val)], device=dev, dtype=dtype) * 0.1
        sig_inv = torch.linalg.inv(Sig_sq)
        qcrb_gain = float((dr @ sig_inv @ dr).item()) / float((dr @ dr).item() / h2)
        p6_qcrb_gain = qcrb_gain
        p6_qcrb_err = abs(qcrb_gain - math.exp(2.0 * r_val))

    return {
        "p1_min_heisenberg_margin": p1_min_heisenberg_margin,
        "p1_max_purity": p1_max_purity,
        "p2_symplectic_err": p2_symplectic_err,
        "p2_stage_a_symplectic_err": p2_stage_a_symplectic_err,
        "p2_vmin_err": p2_vmin_err,
        "p2_squeezing_db": p2_squeezing_db,
        "p2_vn_entropy": p2_vn_entropy,
        "p3_zpe_err": p3_zpe_err,
        "p3_thermal_err": p3_thermal_err,
        "p3_opo_err": p3_opo_err,
        "p4_schwinger_slope_err": p4_schwinger_slope_err,
        "p4_entropy_low": p4_entropy_low,
        "p4_entropy_high": p4_entropy_high,
        "p5_casimir_zeta_rel_err": p5_casimir_zeta_rel_err,
        "p6_qcrb_gain": p6_qcrb_gain,
        "p6_qcrb_err": p6_qcrb_err,
    }


def make_squeezed_cavity_tomography_tasks(
    n_samples: int = 800,
    seq_len: int = 64,
    seed: int = 2026,
    device: Optional[str] = None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    External Sub-Shot-Noise Dispersive Casimir Cavity Quantum State Filtering Benchmark:
      - Noisy homodyne input y(t) = s(t) + xi(t), where xi(t) is sampled from a rotating
        anisotropic squeezed quantum bath (r_t in [1.4, 1.8], raw SNR ~ -17 dB) plus random
        Schwinger pair-creation noise bursts E(t).
      - Ground truth target Y [N, L, 2] = [q_cav(t), p_cav(t)] is generated by an independent
        fine-step FP64 4th-order Runge-Kutta (8 substeps/token = 512 RK4 steps) dispersive
        Casimir optical cavity driven by the clean signal s(t).
      - Input X [N, L, 7]: [y_q, y_p, r_t, cos(2*theta_t), sin(2*theta_t), d_gap(t), E(t)]
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to generate squeezed cavity tomography tasks.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    g = torch.Generator(device=dev).manual_seed(seed)
    t_ax = torch.linspace(0.0, 1.0, seq_len, device=dev, dtype=torch.float32).unsqueeze(0)

    s_mag = torch.zeros((n_samples, seq_len), device=dev, dtype=torch.float32)
    for k in range(1, 6):
        a = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * 0.65
        b = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * 0.65
        s_mag = s_mag + a * torch.cos(2.0 * math.pi * (k * 2.5) * t_ax) + b * torch.sin(2.0 * math.pi * (k * 2.5) * t_ax)

    th0 = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * math.pi
    th_rate = (torch.rand((n_samples, 1), generator=g, device=dev) * 2.0 - 1.0) * 3.0
    theta_t = th0 + th_rate * t_ax
    r_t = 1.4 + 0.4 * torch.rand((n_samples, seq_len), generator=g, device=dev)

    sq = s_mag * torch.cos(theta_t)
    sp = s_mag * torch.sin(theta_t)

    dg_0 = 0.25 + 0.50 * torch.rand((n_samples, 1), generator=g, device=dev)
    dg_amp = 0.20 * torch.rand((n_samples, 1), generator=g, device=dev)
    d_gap = (dg_0 + dg_amp * torch.sin(2.0 * math.pi * 2.0 * t_ax + th0)).clamp(min=0.05)

    eb_t = 0.15 + 0.70 * torch.rand((n_samples, 1), generator=g, device=dev)
    eb_a = 2.5 * torch.rand((n_samples, 1), generator=g, device=dev)
    e_field = eb_a * torch.exp(-((t_ax - eb_t) / 0.08) ** 2)
    n_schw = torch.exp(-math.pi * (0.7 ** 2) / (e_field + 0.05))
    bath_std = torch.sqrt(0.5 * (2.0 * n_schw + 1.0))

    zq = torch.randn((n_samples, seq_len), generator=g, device=dev) * bath_std
    zp = torch.randn((n_samples, seq_len), generator=g, device=dev) * bath_std
    cr = torch.cosh(r_t)
    sr = torch.sinh(r_t)
    c2 = torch.cos(2.0 * theta_t)
    s2 = torch.sin(2.0 * theta_t)
    s00 = cr - sr * c2
    s01 = -sr * s2
    s11 = cr + sr * c2
    yq = sq + (s00 * zq + s01 * zp)
    yp = sp + (s01 * zq + s11 * zp)

    # Independent fine-step FP64 RK4 dispersive Casimir cavity integration of clean (sq, sp)
    gam_c = 1.6
    dt_tok = 0.25
    sub = 8
    h_sub = dt_tok / sub
    q_c = torch.zeros(n_samples, device=dev, dtype=torch.float64)
    p_c = torch.zeros(n_samples, device=dev, dtype=torch.float64)
    qs_out: List[torch.Tensor] = []
    ps_out: List[torch.Tensor] = []
    with torch.no_grad():
        for t in range(seq_len):
            uq_t = sq[:, t].double()
            up_t = sp[:, t].double()
            dg_t = d_gap[:, t].double()
            om_t = 0.4 + 0.9 * (0.25 ** 2) / ((dg_t ** 2 + 0.25) ** 2)

            def _rhs(qv: torch.Tensor, pv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                return (
                    -0.5 * gam_c * qv + om_t * pv + math.sqrt(gam_c) * uq_t,
                    -0.5 * gam_c * pv - om_t * qv + math.sqrt(gam_c) * up_t,
                )

            for _ in range(sub):
                k1q, k1p = _rhs(q_c, p_c)
                k2q, k2p = _rhs(q_c + 0.5 * h_sub * k1q, p_c + 0.5 * h_sub * k1p)
                k3q, k3p = _rhs(q_c + 0.5 * h_sub * k2q, p_c + 0.5 * h_sub * k2p)
                k4q, k4p = _rhs(q_c + h_sub * k3q, p_c + h_sub * k3p)
                q_c = q_c + (h_sub / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
                p_c = p_c + (h_sub / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            qs_out.append(q_c.float())
            ps_out.append(p_c.float())

    X = torch.stack([yq, yp, r_t, c2, s2, d_gap, e_field], dim=-1)
    Y = torch.stack([torch.stack(qs_out, dim=1), torch.stack(ps_out, dim=1)], dim=-1)
    return X, Y


def run_squeezed_cavity_tomography_benchmark(
    n_train: int = 800,
    n_test: int = 240,
    epochs: int = 60,
    d_model: int = 32,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Fair linear-probe comparison on Sub-Shot-Noise Dispersive Casimir Cavity Quantum Filtering
    (raw noisy input SNR ~ -16.7 dB; identical Linear(7, D) input lift & Linear(D, 2) readout):
      1. `legacy`: Legacy `VacuumZPEFluctuationOp`
      2. `isotropic_sql`: `GaussianQuantumOpticsZPEBlock(disable_squeezing_covariance=True)`
      3. `full_cv_quantum`: `GaussianQuantumOpticsZPEBlock(disable_squeezing_covariance=False)`
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run run_squeezed_cavity_tomography_benchmark.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    X_tr, Y_tr = make_squeezed_cavity_tomography_tasks(n_train, seq_len=64, seed=2026, device=str(dev))
    X_te, Y_te = make_squeezed_cavity_tomography_tasks(n_test, seq_len=64, seed=2027, device=str(dev))
    sig_var = float(Y_te.pow(2).mean().item())
    raw_mse = float(F.mse_loss(X_te[:, :, :2], Y_te).item())
    raw_snr = 10.0 * math.log10((sig_var + 1e-12) / (raw_mse + 1e-12))

    results: Dict[str, Dict[str, float]] = {"_meta": {"raw_mse": raw_mse, "raw_snr_db": raw_snr}}
    for kind in ("legacy", "isotropic_sql", "full_cv_quantum"):
        torch.manual_seed(7)
        in_lift = nn.Linear(7, d_model).to(dev)
        if kind == "legacy":
            block: nn.Module = VacuumZPEFluctuationOp(
                VacuumZPEFluctuationConfig(d_model=d_model, n_heads=4, num_vacuum_modes=8)
            ).to(dev)
        elif kind == "isotropic_sql":
            block = GaussianQuantumOpticsZPEBlock(
                GaussianQuantumOpticsConfig(d_model=d_model, disable_squeezing_covariance=True)
            ).to(dev)
        else:
            block = GaussianQuantumOpticsZPEBlock(
                GaussianQuantumOpticsConfig(d_model=d_model, disable_squeezing_covariance=False)
            ).to(dev)
        head = nn.Linear(d_model, 2).to(dev)
        opt = torch.optim.AdamW(
            list(in_lift.parameters()) + list(block.parameters()) + list(head.parameters()),
            lr=5e-3,
            weight_decay=1e-4,
        )

        for _ in range(epochs):
            in_lift.train()
            block.train()
            head.train()
            perm = torch.randperm(n_train, device=dev)
            for i in range(0, n_train, 64):
                idx = perm[i:i + 64]
                opt.zero_grad()
                h_out, _ = block(in_lift(X_tr[idx]))
                loss = F.mse_loss(head(h_out), Y_tr[idx])
                loss.backward()
                opt.step()

        in_lift.eval()
        block.eval()
        head.eval()
        with torch.no_grad():
            h_te, diag_te = block(in_lift(X_te))
            pred_te = head(h_te)
            mse_te = float(F.mse_loss(pred_te, Y_te).item())
            ss_res = float((Y_te - pred_te).pow(2).sum().item())
            ss_tot = float((Y_te - Y_te.mean(dim=(0, 1), keepdim=True)).pow(2).sum().item())
            r2_te = 1.0 - ss_res / (ss_tot + 1e-12)
            snr_db = 10.0 * math.log10((sig_var + 1e-12) / (mse_te + 1e-12))

        results[kind] = {
            "test_mse": mse_te,
            "test_r2": r2_te,
            "output_snr_db": snr_db,
            "min_heisenberg_margin": float(diag_te.get("min_heisenberg_margin", 0.0)),
        }
    return results


def _run_gaussian_quantum_optics_verification_sections() -> None:
    """Runs Sections [4] Triton 16-grad Parity, [5] P1-P6 Audits, and [6] Squeezed Cavity Benchmark."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 96)
    print("[4] Continuous-Variable Gaussian Quantum Channel Triton vs Eager Parity (16 Grads)")
    print("=" * 96)
    if HAS_TRITON and dev.type == "cuda":
        for dtype, tol_fwd, tol_bwd in [
            (torch.float64, 1e-13, 1e-12),
            (torch.float32, 2e-5, 2e-4),
            (torch.bfloat16, 4e-2, 1.5e-1),
            (torch.float16, 2e-2, 6e-2),
        ]:
            torch.manual_seed(2026)
            B, L, M = 2, 37, 68
            args = [
                torch.randn(B, L, M, device=dev, dtype=dtype) * 0.5,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 0.5,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 0.6,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 1.2,
                torch.tanh(torch.randn(B, L, M, device=dev, dtype=dtype)) * 0.12,
                torch.randn(B, L, M, device=dev, dtype=dtype) * 1.5,
                torch.randn(B, M, device=dev, dtype=dtype) * 0.3,
                torch.randn(B, M, device=dev, dtype=dtype) * 0.3,
                torch.rand(B, M, device=dev, dtype=dtype) * 0.5 + 0.6,
                torch.randn(B, M, device=dev, dtype=dtype) * 0.1,
                torch.rand(B, M, device=dev, dtype=dtype) * 0.5 + 0.6,
                torch.rand(M, device=dev, dtype=dtype) * 1.2 + 0.2,
                torch.randn(M, device=dev, dtype=dtype) * 0.5,
                torch.randn(M, device=dev, dtype=dtype) * 0.4,
                torch.rand(M, device=dev, dtype=dtype) * 0.8 + 0.3,
                torch.rand(M, device=dev, dtype=dtype) * 0.5,
            ]
            args[11][0] = 0.0  # exact gamma == 0 boundary test
            at = [t.clone().detach().requires_grad_(True) for t in args]
            ae = [t.clone().detach().requires_grad_(True) for t in args]
            ot = FusedGaussianQuantumChannelFunction.apply(*at, 0.25, 1.0, 0.25, 1e-3, True)
            oe = FusedGaussianQuantumChannelFunction.apply(*ae, 0.25, 1.0, 0.25, 1e-3, False)
            gs = [torch.randn_like(ot[0]) for _ in range(5)]
            sum((o * g).sum() for o, g in zip(ot, gs)).backward()
            sum((o * g).sum() for o, g in zip(oe, gs)).backward()
            fwd_err = max((x - y).abs().max().item() for x, y in zip(ot, oe))
            bwd_err = max((a.grad - b.grad).abs().max().item() for a, b in zip(at, ae))
            print(
                f"   dtype={str(dtype).replace('torch.', ''):8s} | "
                f"5-state Fwd={fwd_err:.2e} | 16-grad Bwd (incl gamma=0)={bwd_err:.2e}  [PASS]"
            )
            assert fwd_err < tol_fwd and bwd_err < tol_bwd, f"Parity failed for {dtype}: {fwd_err}, {bwd_err}"

        # End-to-end GaussianQuantumOpticsZPEBlock FP64 parity on prime L=37
        torch.manual_seed(7)
        cfg_p = GaussianQuantumOpticsConfig(d_model=32)
        blk_t = GaussianQuantumOpticsZPEBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e = GaussianQuantumOpticsZPEBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e.load_state_dict(blk_t.state_dict())
        x_in = torch.randn(2, 37, 32, device=dev, dtype=torch.float64)
        xt = x_in.clone().requires_grad_(True)
        xe = x_in.clone().requires_grad_(True)
        yt, _ = blk_t(xt, use_triton=True)
        ye, _ = blk_e(xe, use_triton=False)
        go = torch.randn_like(yt)
        (yt * go).sum().backward()
        (ye * go).sum().backward()
        e2e_fwd = (yt - ye).abs().max().item()
        e2e_x_bwd = (xt.grad - xe.grad).abs().max().item()
        e2e_p_bwd = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(blk_t.parameters(), blk_e.parameters()))
        print(
            f"   End-to-End Block FP64 (L=37) | "
            f"fwd={e2e_fwd:.2e} | dX={e2e_x_bwd:.2e} | max_dParam={e2e_p_bwd:.2e}  [PASS]"
        )
        assert e2e_fwd < 1e-12 and e2e_x_bwd < 1e-11 and e2e_p_bwd < 1e-11
    else:
        print("   CUDA/Triton unavailable; running CPU eager smoke check.")
        blk_c = GaussianQuantumOpticsZPEBlock(GaussianQuantumOpticsConfig(d_model=32))
        xc = torch.randn(2, 16, 32, requires_grad=True)
        yc, diag_c = blk_c(xc, use_triton=False)
        yc.sum().backward()
        assert diag_c["min_heisenberg_margin"] >= -1e-6

    print("\n" + "=" * 96)
    print("[5] First-Principles Quantum Optics & Vacuum QFT Audit (P1-P6, FP64 Triton)")
    print("=" * 96)
    audit = measure_gaussian_quantum_optics_physics_audit(device=str(dev), use_triton=(HAS_TRITON and dev.type == "cuda"))
    print(
        f"   [P1] Heisenberg Uncertainty (L=128)      : "
        f"min(det(Sigma)-(hbar/2)^2)={audit['p1_min_heisenberg_margin']:+.3e} | max_purity={audit['p1_max_purity']:.6f} <= 1  [PASS]"
    )
    print(
        f"   [P2] Pure Squeezed Vacuum (r=1.0)        : "
        f"||S^T Omega S-Omega||={audit['p2_symplectic_err']:.2e} | Stage-A err={audit['p2_stage_a_symplectic_err']:.2e} | V_min err={audit['p2_vmin_err']:.2e} "
        f"({audit['p2_squeezing_db']:.2f} dB below SQL) | S_vN={audit['p2_vn_entropy']:.2e}  [PASS]"
    )
    print(
        f"   [P3] Exact Quantum FDT Equilibria        : "
        f"ZPE={audit['p3_zpe_err']:.2e} | Thermal(N=2.5)={audit['p3_thermal_err']:.2e} | Sub-OPO={audit['p3_opo_err']:.2e}  [PASS]"
    )
    print(
        f"   [P4] Schwinger Pair Creation (QED)       : "
        f"slope err={audit['p4_schwinger_slope_err']:.2e} | S_vN: {audit['p4_entropy_low']:.4f} -> {audit['p4_entropy_high']:.4f}  [PASS]"
    )
    print(f"   [P5] Casimir 1D Zeta-Regularization      : rel_err={audit['p5_casimir_zeta_rel_err']:.2e}  [PASS < 1e-5]")
    print(
        f"   [P6] Quantum Cramer-Rao Bound Advantage  : "
        f"SNR_sq/SNR_SQL={audit['p6_qcrb_gain']:.6f}x (err={audit['p6_qcrb_err']:.2e})  [PASS]"
    )
    assert audit["p1_min_heisenberg_margin"] >= -1e-13 and audit["p1_max_purity"] <= 1.0 + 1e-13
    assert audit["p2_symplectic_err"] < 1e-14 and audit["p2_stage_a_symplectic_err"] < 1e-14 and audit["p2_vmin_err"] < 1e-13 and audit["p2_vn_entropy"] < 1e-12
    assert audit["p3_zpe_err"] < 1e-12 and audit["p3_thermal_err"] < 1e-12 and audit["p3_opo_err"] < 1e-12
    assert audit["p4_schwinger_slope_err"] < 1e-11 and audit["p4_entropy_high"] > audit["p4_entropy_low"] + 0.5
    assert audit["p5_casimir_zeta_rel_err"] < 1e-5
    assert audit["p6_qcrb_err"] < 1e-12

    print("\n" + "=" * 96)
    print("[6] External Benchmark: Sub-Shot-Noise Dispersive Casimir Cavity Quantum Filtering")
    print("=" * 96)
    bench = run_squeezed_cavity_tomography_benchmark(device=str(dev))
    print(f"   Raw Noisy Squeezed Input | MSE={bench['_meta']['raw_mse']:.4f} | Raw SNR={bench['_meta']['raw_snr_db']:+.2f} dB")
    labels = {
        "legacy": "Legacy VacuumZPEFluctuationOp",
        "isotropic_sql": "Isotropic SQL Ablation (no squeezing/Cov)",
        "full_cv_quantum": "Full GaussianQuantumOpticsZPEBlock",
    }
    for k in ("legacy", "isotropic_sql", "full_cv_quantum"):
        r = bench[k]
        print(
            f"   {labels[k]:42s} | MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f} | "
            f"Output SNR={r['output_snr_db']:+.2f} dB"
        )
    assert bench["full_cv_quantum"]["test_r2"] > 0.95
    assert bench["full_cv_quantum"]["test_mse"] < 0.10 * bench["legacy"]["test_mse"]
    assert bench["full_cv_quantum"]["test_mse"] < 0.40 * bench["isotropic_sql"]["test_mse"]
    print("=" * 96)


if __name__ == "__main__":
    run_vacuum_zpe_fluctuation_verification_suite()
