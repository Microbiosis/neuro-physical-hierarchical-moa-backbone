#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.supermembrane_spacetime_operators.supermembrane_spacetime_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.supermembrane_spacetime_operators import supermembrane_spacetime_operators as _op

_OWN_NAMES = set(['_bind_operator', '_covariant_nambu_goto_rhs', '_op', '_run_symplectic_brane_verification_sections', 'make_covariant_nambu_goto_tasks', 'measure_symplectic_brane_physics_audit', 'run_covariant_nambu_goto_benchmark', 'run_supermembrane_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_supermembrane_verification_suite() -> None:
    """
    Executes central finite-difference gradcheck on all 7 inputs & supermembrane
    physical parameters, verifies Triton tile simulator parity, and profiles
    11D (4D Base + 7D Extra) M-Theory projection & AdS geodesic attention.
    """
    rng = np.random.default_rng(11)  # 11-Dimensional M-Theory seed
    print("=" * 92)
    print("1. Analytical vs. Finite-Difference Gradcheck (Supermembrane DBI + Warped Projection Op)")
    print("=" * 92)

    B, L, D, K = 2, 4, 5, 4
    tau_brane, beta_flux, warp_eps = 0.75, 0.50, 1e-4

    x_base = rng.standard_normal((B, L, D)).astype(np.float64) * 0.6
    y_extra = rng.standard_normal((B, L, D, K)).astype(np.float64) * 0.5
    flux_f = rng.standard_normal((B, L, D)).astype(np.float64) * 0.5
    w_kk = rng.standard_normal((K,)).astype(np.float64) * 0.4
    kappa_warp = rng.uniform(0.2, 0.9, size=(K,)).astype(np.float64)
    omega_kk = rng.uniform(0.3, 1.5, size=(K,)).astype(np.float64)
    alpha_proj = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
        x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
        tau_brane, beta_flux, warp_eps
    )
    ana_grads = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "x_base": (x_base, ana_grads["d_xbase"]),
        "y_extra": (y_extra, ana_grads["d_yextra"]),
        "flux_f": (flux_f, ana_grads["d_flux"]),
        "w_kk": (w_kk, ana_grads["d_wkk"]),
        "kappa_warp": (kappa_warp, ana_grads["d_kappa"]),
        "omega_kk": (omega_kk, ana_grads["d_omega"]),
        "alpha_proj": (alpha_proj, ana_grads["d_alphaproj"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
                x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
                tau_brane, beta_flux, warp_eps
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
                x_base, y_extra, flux_f, w_kk, kappa_warp, omega_kk, alpha_proj,
                tau_brane, beta_flux, warp_eps
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 92)
    print("2. 11D M-Theory Bulk-to-Brane Projection (K=7 Extra Dims) & Triton HBM Benchmark")
    print("=" * 92)
    B_b, L_b, D_b, K_b, H_b = 2, 64, 256, 7, 8
    xb_b = rng.standard_normal((B_b, L_b, D_b)) * 0.5
    ye_b = rng.standard_normal((B_b, L_b, D_b, K_b)) * 0.5
    fl_b = rng.standard_normal((B_b, L_b, D_b)) * 0.4
    wkk_b = np.ones((K_b,)) / math.sqrt(K_b)
    kap_b = np.linspace(0.2, 1.0, K_b)
    omg_b = np.arange(1, K_b + 1, dtype=np.float64) * 0.5
    alp_b = np.ones((D_b,)) * 0.6

    out_ref, cache_b = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
        xb_b, ye_b, fl_b, wkk_b, kap_b, omg_b, alp_b
    )
    out_tri, hbm_stats = simulate_triton_supermembrane_kernel(
        xb_b, ye_b, fl_b, wkk_b, kap_b, omg_b, alp_b, block_d=64
    )
    max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

    # Test Causal AdS Chordal Geodesic Worldvolume Attention
    D_h = D_b // H_b
    q_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    k_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    v_b = rng.standard_normal((B_b, H_b, L_b, D_h)) * 0.3
    z_depth_b = np.log1p(np.exp(rng.standard_normal((B_b, H_b, L_b)))) + 0.1
    ads_scale_b = np.full((H_b,), 0.35)
    ads_out, d_ads_mat = SupermembraneAnalyticalKernels.causal_ads_geodesic_brane_attention_forward(
        q_b, k_b, v_b, z_depth_b, ads_scale_b
    )

    print(f"   High-Dim Bulk Tensor Y_extra Shape   : {ye_b.shape} (K={K_b} compactified fiber dims)")
    print(f"   Projected Brane Worldvolume Shape    : {out_tri.shape}")
    print(f"   Causal AdS Geodesic Attention Shape  : {ads_out.shape} (Geodesic Matrix: {d_ads_mat.shape})")
    print(f"   Triton Tile Simulator Max Abs Diff   : {max_tile_diff:.2e}  [PASS == 0.00e+00]")
    print(f"   Mean DBI Relativistic Action Factor  : {float(np.mean(cache_b['dbi_factor'])):.4f}")
    print(f"   Mean AdS_11 Chordal Geodesic Distance: {float(np.mean(d_ads_mat)):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)         : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)"
    )
    assert max_tile_diff < 1e-14
    print("=" * 92)

    if HAS_TORCH:
        _run_symplectic_brane_verification_sections()


def measure_symplectic_brane_physics_audit(
    device: Optional[str] = None,
    use_triton: bool = True,
) -> Dict[str, float]:
    """
    Runs 6 exact first-principles geometric & relativistic physics audits (P1-P6) on
    `symplectic_brane_propagate` in float64 precision:
      P1: Exact Symplectic Matrix J^T Omega J == Omega & Liouville det(J) == 1
      P2: Exact Time-Reversal Symmetry (phi, pi) -> (phi_T, -pi_T) -> (phi_0, pi_0)
      P3: Long-Horizon Symplectic Energy Conservation (zero drift, exact O(dt^2) ~4x convergence)
      P4: Relativistic Causal Light-Cone Bound & Linear d'Alembert Wave Speed c
      P5: Relativistic Lorentz Speed Limit |dphi/dt| < c (at pi = 100*T) & Nambu-Goto Nonlinear Slowing
      P6: Discrete Noether Spatial Momentum Conservation & Damped Minimal-Surface Area Reduction
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run measure_symplectic_brane_physics_audit.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float64

    # P1: Exact Symplecticity J^T Omega J == Omega & det(J) == 1 (through live Triton autograd!)
    L_sym = 12
    dx_sym = 0.25
    gen = torch.Generator(device=dev).manual_seed(11)
    z0 = torch.randn((2 * L_sym,), generator=gen, device=dev, dtype=dtype) * 0.6
    f_ext_s = torch.randn((1, L_sym, 1), generator=gen, device=dev, dtype=dtype) * 0.3
    T_s = torch.tensor([1.3], device=dev, dtype=dtype)
    c_s = torch.tensor([1.1], device=dev, dtype=dtype)
    m2_s = torch.tensor([0.4], device=dev, dtype=dtype)
    w_s = torch.tensor([0.35, -0.20, 0.15], device=dev, dtype=dtype)
    kap_s = torch.tensor([0.20, 0.50, 0.80], device=dev, dtype=dtype)
    omg_s = torch.tensor([0.80, 1.50, 2.30], device=dev, dtype=dtype)

    def _symp_map(z_vec: torch.Tensor) -> torch.Tensor:
        ph = z_vec[:L_sym].view(1, L_sym, 1)
        pp = z_vec[L_sym:].view(1, L_sym, 1)
        ph_T, pp_T = symplectic_brane_propagate(
            ph, pp, f_ext_s, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s,
            n_steps=10, dt_step=0.08, dx_grid=dx_sym, use_triton=use_triton,
        )
        return torch.cat([ph_T.view(-1), pp_T.view(-1)], dim=0)

    J = torch.autograd.functional.jacobian(_symp_map, z0)
    eye_n = torch.eye(L_sym, device=dev, dtype=dtype)
    zero_n = torch.zeros((L_sym, L_sym), device=dev, dtype=dtype)
    Omega = torch.cat([torch.cat([zero_n, eye_n], dim=1), torch.cat([-eye_n, zero_n], dim=1)], dim=0)
    p1_symplectic_err = float((J.T @ Omega @ J - Omega).abs().max().item())
    p1_liouville_det_err = abs(float(torch.linalg.det(J).item()) - 1.0)

    L = 128
    dx = 0.25
    x = torch.arange(L, device=dev, dtype=dtype) * dx
    with torch.no_grad():
        # P2: Exact Time-Reversal Symmetry (40 steps)
        phi0 = torch.randn((2, L, 3), generator=gen, device=dev, dtype=dtype) * 0.5
        pi0 = torch.randn((2, L, 3), generator=gen, device=dev, dtype=dtype) * 0.5
        f_ext = torch.randn((2, L, 3), generator=gen, device=dev, dtype=dtype) * 0.4
        T_v = torch.tensor([1.0, 1.5, 2.0], device=dev, dtype=dtype)
        c_v = torch.tensor([0.8, 1.0, 1.4], device=dev, dtype=dtype)
        m2_v = torch.tensor([0.2, 0.5, 0.9], device=dev, dtype=dtype)

        ph_f, pi_f = symplectic_brane_propagate(
            phi0, pi0, f_ext, T_v, T_v, c_v, m2_v, w_s, kap_s, omg_s,
            n_steps=40, dt_step=0.05, dx_grid=dx, use_triton=use_triton,
        )
        ph_b, pi_b = symplectic_brane_propagate(
            ph_f, -pi_f, f_ext, T_v, T_v, c_v, m2_v, w_s, kap_s, omg_s,
            n_steps=40, dt_step=0.05, dx_grid=dx, use_triton=use_triton,
        )
        pi_b = -pi_b
        p2_time_reversal_err = max(
            float((ph_b - phi0).abs().max().item()),
            float((pi_b - pi0).abs().max().item()),
        )

        # P3: Long-Horizon Energy Conservation & Exact O(dt^2) ~4x Convergence
        ph_e0 = (1.2 * torch.exp(-((x - 16.0) / 2.0) ** 2)).view(1, L, 1)
        pi_e0 = (0.8 * torch.sin(0.5 * x) * torch.exp(-((x - 16.0) / 2.5) ** 2)).view(1, L, 1)
        z_f = torch.zeros_like(ph_e0)
        H0 = float(brane_hamiltonian_energy(ph_e0, pi_e0, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s, dx).item())
        max_de: Dict[float, float] = {}
        for dt_e, n_e in ((0.02, 200), (0.01, 400)):
            ph_c, pi_c = ph_e0.clone(), pi_e0.clone()
            worst = 0.0
            for _ in range(n_e):
                ph_c, pi_c = symplectic_brane_propagate(
                    ph_c, pi_c, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s,
                    n_steps=1, dt_step=dt_e, dx_grid=dx, use_triton=use_triton,
                )
                Ht = float(brane_hamiltonian_energy(ph_c, pi_c, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s, dx).item())
                worst = max(worst, abs(Ht - H0) / (abs(H0) + 1e-12))
            max_de[dt_e] = worst
        p3_o2_ratio = max_de[0.02] / (max_de[0.01] + 1e-15)

        # P4: Relativistic Causal Light Cone & Linear d'Alembert Wave Speed c
        c_lc = torch.tensor([1.5], device=dev, dtype=dtype)
        T_lc = torch.tensor([1.0], device=dev, dtype=dtype)
        z_1 = torch.zeros((1,), device=dev, dtype=dtype)
        x0_lc = 16.0
        t_lc = 5.0
        ph_lc0 = (1e-3 * torch.exp(-((x - x0_lc) / 0.8) ** 2)).view(1, L, 1)
        pi_lc0 = torch.zeros_like(ph_lc0)
        ph_lcT, _ = symplectic_brane_propagate(
            ph_lc0, pi_lc0, z_f, T_lc, T_lc, c_lc, z_1, z_1, z_1, z_1,
            n_steps=200, dt_step=t_lc / 200.0, dx_grid=dx, use_triton=use_triton,
        )
        prof = ph_lcT[0, :, 0].abs()
        r_mask = x > x0_lc
        l_mask = x < x0_lc
        w_r = prof[r_mask].pow(2)
        w_l = prof[l_mask].pow(2)
        x_cent_r = float((x[r_mask] * w_r).sum().item() / (w_r.sum().item() + 1e-15))
        x_cent_l = float((x[l_mask] * w_l).sum().item() / (w_l.sum().item() + 1e-15))
        p4_measured_speed = 0.5 * ((x_cent_r - x0_lc) + (x0_lc - x_cent_l)) / t_lc
        outside_leak = float(prof[(x - x0_lc).abs() > c_lc.item() * t_lc + 4.0].max().item())
        p4_lightcone_leak = outside_leak / (float(prof.max().item()) + 1e-15)

        # P5: Relativistic Lorentz Speed Limit |dphi/dt| < c & Nonlinear Nambu-Goto Slowing
        pi_ultra = torch.full((1, L, 1), 100.0, device=dev, dtype=dtype)
        ph_u1 = FusedBraneRelativisticDriftFunction.apply(
            torch.zeros_like(pi_ultra), pi_ultra, T_lc, c_lc, 1.0, use_triton
        )
        p5_ultra_speed = float(ph_u1.abs().max().item())
        ph_hi0 = (2.5 * torch.exp(-((x - x0_lc) / 0.8) ** 2)).view(1, L, 1)
        ph_hiT, _ = symplectic_brane_propagate(
            ph_hi0, pi_lc0, z_f, T_lc, T_lc, c_lc, z_1, z_1, z_1, z_1,
            n_steps=200, dt_step=t_lc / 200.0, dx_grid=dx, use_triton=use_triton,
        )
        prof_hi = ph_hiT[0, :, 0].abs()
        rms_lo = math.sqrt(float((((x - x0_lc) ** 2) * prof.pow(2)).sum().item() / (prof.pow(2).sum().item() + 1e-15)))
        rms_hi = math.sqrt(float((((x - x0_lc) ** 2) * prof_hi.pow(2)).sum().item() / (prof_hi.pow(2).sum().item() + 1e-15)))
        p5_ng_slow_ratio = rms_hi / (rms_lo + 1e-15)

        # P6: Noether Spatial Momentum Conservation & Minimal-Surface Area Reduction
        ph_n0 = (0.8 * torch.exp(-((x - 12.0) / 1.8) ** 2)).view(1, L, 1)
        dph_n0 = (torch.roll(ph_n0, -1, dims=1) - torch.roll(ph_n0, 1, dims=1)) / (2.0 * dx)
        pi_n0 = -1.1 * dph_n0
        P0 = float((-(pi_n0 * dph_n0).sum() * dx).item())
        ph_nT, pi_nT = symplectic_brane_propagate(
            ph_n0, pi_n0, z_f, T_s, T_s, c_s, m2_s, w_s, kap_s, omg_s,
            n_steps=200, dt_step=0.02, dx_grid=dx, use_triton=use_triton,
        )
        dph_nT = (torch.roll(ph_nT, -1, dims=1) - torch.roll(ph_nT, 1, dims=1)) / (2.0 * dx)
        PT = float((-(pi_nT * dph_nT).sum() * dx).item())
        p6_noether_rel_err = abs(PT - P0) / (abs(P0) + 1e-12)

        ph_a = (1.5 * torch.sin(2.0 * math.pi * x / (L * dx)) + 0.7 * torch.cos(6.0 * math.pi * x / (L * dx))).view(1, L, 1)
        pi_a = torch.zeros_like(ph_a)
        area_fn = lambda p: float((torch.sqrt(1.0 + ((torch.roll(p, -1, dims=1) - p) / dx).pow(2)).sum() * dx).item())
        A0 = area_fn(ph_a)
        ph_aT, _ = symplectic_brane_propagate(
            ph_a, pi_a, z_f, T_lc, T_lc, c_lc, z_1, z_1, z_1, z_1,
            n_steps=120, dt_step=0.05, dx_grid=dx, damping=1.5, use_triton=use_triton,
        )
        AT = area_fn(ph_aT)

    return {
        "p1_symplectic_err": p1_symplectic_err,
        "p1_liouville_det_err": p1_liouville_det_err,
        "p2_time_reversal_err": p2_time_reversal_err,
        "p3_energy_err_dt002": max_de[0.02],
        "p3_energy_err_dt001": max_de[0.01],
        "p3_o2_ratio": p3_o2_ratio,
        "p4_measured_speed": p4_measured_speed,
        "p4_lightcone_leak": p4_lightcone_leak,
        "p5_ultra_speed": p5_ultra_speed,
        "p5_ng_slow_ratio": p5_ng_slow_ratio,
        "p6_noether_rel_err": p6_noether_rel_err,
        "p6_area_init": A0,
        "p6_area_final": AT,
        "p6_area_min": float(L * dx),
    }


def _covariant_nambu_goto_rhs(
    phi: "torch.Tensor",
    phi_t: "torch.Tensor",
    f_ext: "torch.Tensor",
    dx: float,
    c: float = 1.2,
    T: float = 1.0,
    w_sg: float = 0.6,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Independent exact covariant Euler-Lagrange PDE of the non-separable 1+1D
    Nambu-Goto + Kaluza-Klein Sine-Gordon action:
      L = -T * sqrt(1 - c^{-2} phi_t^2 + phi_x^2) - w_sg * (1 - cos(phi)) - f_ext * phi
    """
    inv_2dx = 1.0 / (2.0 * dx)
    inv_dx2 = 1.0 / (dx * dx)
    phi_p = torch.roll(phi, -1, dims=1)
    phi_m = torch.roll(phi, 1, dims=1)
    pt_p = torch.roll(phi_t, -1, dims=1)
    pt_m = torch.roll(phi_t, 1, dims=1)

    phi_x = (phi_p - phi_m) * inv_2dx
    phi_xx = (phi_p - 2.0 * phi + phi_m) * inv_dx2
    phi_tx = (pt_p - pt_m) * inv_2dx

    inv_c2 = 1.0 / (c * c)
    beta2 = (inv_c2 * phi_t * phi_t).clamp(max=0.92)
    det_h = (1.0 - beta2 + phi_x * phi_x).clamp(min=0.05)
    force = w_sg * torch.sin(phi) + f_ext
    phi_tt = (
        2.0 * phi_t * phi_x * phi_tx
        + (c * c) * (1.0 - beta2) * phi_xx
        - ((c * c) / T) * (det_h ** 1.5) * force
    ) / (1.0 + phi_x * phi_x)
    return phi_t, phi_tt


def make_covariant_nambu_goto_tasks(
    n_samples: int = 512,
    seq_len: int = 64,
    horizon_steps: int = 360,
    dt_rk4: float = 0.005,
    seed: int = 11,
    device: Optional[str] = None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    External non-tautological relativistic brane forecasting benchmark generated by an
    independent FP64 4th-order Runge-Kutta solver of the non-separable covariant
    Nambu-Goto + Sine-Gordon PDE (ZERO oracle coordinates):
      - Input X [N, L, 3]: [phi_0(x), phi_t0(x), F_ext(x)] + observation noise
      - Target Y [N, L, 2]: [phi(x, T), phi_t(x, T)] at T = horizon_steps * dt_rk4
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to generate covariant Nambu-Goto tasks.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    g = torch.Generator(device=dev).manual_seed(seed)
    dx = 0.25
    L_dom = seq_len * dx
    x = torch.arange(seq_len, device=dev, dtype=torch.float64) * dx
    c_val = 1.2

    n1 = n_samples // 2
    n2 = n_samples - n1

    # Regime 1: Relativistic single brane pulse scattering off an external brane defect
    x0 = 3.0 + 10.0 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)
    sign_v = torch.where(torch.rand((n1, 1), generator=g, device=dev) > 0.5, 1.0, -1.0).to(torch.float64)
    amp1 = (0.35 + 0.85 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)) * torch.where(
        torch.rand((n1, 1), generator=g, device=dev) > 0.5, 1.0, -1.0
    ).to(torch.float64)
    sig1 = 0.85 + 0.30 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)
    dx1 = torch.remainder(x.unsqueeze(0) - x0 + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    phi1 = amp1 * torch.exp(-(dx1 ** 2) / (2.0 * sig1 ** 2))
    v1 = sign_v * (0.45 + 0.40 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64)) * c_val
    pt1 = -v1 * (phi1 * (-dx1 / (sig1 ** 2)))

    x_def = (x0 + sign_v * (1.8 + 1.5 * torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64))) % L_dom
    dx_def = torch.remainder(x.unsqueeze(0) - x_def + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    F1 = (torch.rand((n1, 1), generator=g, device=dev, dtype=torch.float64) * 2.0 - 1.0) * 1.0 * torch.exp(-(dx_def / 0.75) ** 2)

    # Regime 2: Counter-propagating nonlinear relativistic brane pulse collision
    xm = 4.0 + 8.0 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64)
    sep = 3.2 + 1.8 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64)
    dx_a = torch.remainder(x.unsqueeze(0) - (xm - 0.5 * sep) + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    dx_b = torch.remainder(x.unsqueeze(0) - (xm + 0.5 * sep) + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    amp_a = 0.40 + 0.65 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64)
    rel_s = torch.where(torch.rand((n2, 1), generator=g, device=dev) > 0.5, 1.0, -1.0).to(torch.float64)
    amp_b = rel_s * (0.40 + 0.65 * torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64))
    sig2 = 0.90
    ga = amp_a * torch.exp(-(dx_a ** 2) / (2.0 * sig2 ** 2))
    gb = amp_b * torch.exp(-(dx_b ** 2) / (2.0 * sig2 ** 2))
    phi2 = ga + gb
    v2 = 0.72 * c_val
    pt2 = -v2 * (ga * (-dx_a / (sig2 ** 2))) + v2 * (gb * (-dx_b / (sig2 ** 2)))
    dx_m = torch.remainder(x.unsqueeze(0) - xm + 0.5 * L_dom, L_dom) - 0.5 * L_dom
    F2 = (torch.rand((n2, 1), generator=g, device=dev, dtype=torch.float64) * 2.0 - 1.0) * 0.75 * torch.exp(-(dx_m / 0.8) ** 2)

    phi0 = torch.cat([phi1, phi2], dim=0)
    pt0 = torch.cat([pt1, pt2], dim=0)
    F_all = torch.cat([F1, F2], dim=0)

    ph = phi0.clone()
    pt = pt0.clone()
    with torch.no_grad():
        for _ in range(horizon_steps):
            k1_p, k1_v = _covariant_nambu_goto_rhs(ph, pt, F_all, dx, c=c_val)
            k2_p, k2_v = _covariant_nambu_goto_rhs(ph + 0.5 * dt_rk4 * k1_p, pt + 0.5 * dt_rk4 * k1_v, F_all, dx, c=c_val)
            k3_p, k3_v = _covariant_nambu_goto_rhs(ph + 0.5 * dt_rk4 * k2_p, pt + 0.5 * dt_rk4 * k2_v, F_all, dx, c=c_val)
            k4_p, k4_v = _covariant_nambu_goto_rhs(ph + dt_rk4 * k3_p, pt + dt_rk4 * k3_v, F_all, dx, c=c_val)
            ph = ph + (dt_rk4 / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            pt = pt + (dt_rk4 / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    X = torch.stack([phi0, pt0, F_all], dim=-1).to(torch.float32)
    X = X + 0.015 * torch.randn(X.shape, generator=g, device=dev, dtype=torch.float32)
    Y = torch.stack([ph, pt], dim=-1).to(torch.float32)
    if not torch.isfinite(Y).all():
        raise RuntimeError("Non-finite values in covariant Nambu-Goto RK4 ground truth.")
    perm = torch.randperm(n_samples, generator=g, device=dev)
    return X[perm], Y[perm]


def run_covariant_nambu_goto_benchmark(
    n_train: int = 512,
    n_test: int = 200,
    epochs: int = 40,
    d_model: int = 32,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Fair comparison on independent FP64 RK4 Covariant Nambu-Goto + Sine-Gordon PDE forecasting:
      1. `legacy`: Legacy `SupermembraneSpacetimeOp` (pointwise DBI + causal AdS attn)
      2. `zero_tension`: `SymplecticRelativisticBraneBlock(disable_spatial_tension=True)`
      3. `full_symplectic_brane`: `SymplecticRelativisticBraneBlock(disable_spatial_tension=False)`
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to run run_covariant_nambu_goto_benchmark.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    X_tr, Y_tr = make_covariant_nambu_goto_tasks(n_train, seq_len=64, horizon_steps=360, dt_rk4=0.005, seed=11, device=str(dev))
    X_te, Y_te = make_covariant_nambu_goto_tasks(n_test, seq_len=64, horizon_steps=360, dt_rk4=0.005, seed=22, device=str(dev))

    results: Dict[str, Dict[str, float]] = {}
    for kind in ("legacy", "zero_tension", "full_symplectic_brane"):
        torch.manual_seed(7)
        in_lift = nn.Linear(3, d_model).to(dev)
        if kind == "legacy":
            block: nn.Module = SupermembraneSpacetimeOp(
                SupermembraneSpacetimeConfig(d_model=d_model, n_heads=4, num_extra_dims=4)
            ).to(dev)
        elif kind == "zero_tension":
            block = SymplecticRelativisticBraneBlock(
                SymplecticRelativisticBraneConfig(
                    d_model=d_model, n_steps=13, dt_step=0.14, dx_grid=0.25,
                    num_kk_modes=3, disable_spatial_tension=True,
                )
            ).to(dev)
        else:
            block = SymplecticRelativisticBraneBlock(
                SymplecticRelativisticBraneConfig(
                    d_model=d_model, n_steps=13, dt_step=0.14, dx_grid=0.25,
                    num_kk_modes=3, disable_spatial_tension=False,
                )
            ).to(dev)
        head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2)).to(dev)

        params = list(in_lift.parameters()) + list(block.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)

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
            L_seq = Y_te.shape[1]
            pk_err = (pred_te[:, :, 0].abs().argmax(dim=-1) - Y_te[:, :, 0].abs().argmax(dim=-1)).abs()
            pk_err = torch.minimum(pk_err, L_seq - pk_err)
            pk_acc = float((pk_err <= 2).float().mean().item())

        results[kind] = {
            "test_mse": mse_te,
            "test_r2": r2_te,
            "peak_loc_acc": pk_acc,
            "max_brane_speed_ratio": float(diag_te.get("max_brane_speed_ratio", -1.0)),
        }
    return results


def _run_symplectic_brane_verification_sections() -> None:
    """Runs Sections [3] Triton Parity, [4] P1-P6 Physics Audits, and [5] Covariant NG Benchmark."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 92)
    print("3. Symplectic Relativistic Brane Triton vs Eager Forward/Backward Parity")
    print("=" * 92)
    if HAS_TRITON and dev.type == "cuda":
        for dtype, tol_fwd, tol_bwd in [
            (torch.float64, 1e-13, 1e-12),
            (torch.float32, 2e-5, 2e-4),
            (torch.bfloat16, 3e-2, 8e-2),
            (torch.float16, 1e-2, 4e-2),
        ]:
            torch.manual_seed(11)
            B, L, M, K = 2, 37, 68, 3
            phi = torch.randn(B, L, M, device=dev, dtype=dtype) * 0.7
            pi = torch.randn(B, L, M, device=dev, dtype=dtype) * 0.7
            fe = torch.randn(B, L, M, device=dev, dtype=dtype) * 0.5
            T_sp = torch.rand(M, device=dev, dtype=dtype) * 1.2 + 0.3
            c_l = torch.rand(M, device=dev, dtype=dtype) * 1.0 + 0.3
            m2 = torch.rand(M, device=dev, dtype=dtype) * 0.6 + 0.1
            wkk = torch.randn(K, device=dev, dtype=dtype) * 0.3
            kap = torch.rand(K, device=dev, dtype=dtype) * 0.7 + 0.1
            omg = torch.rand(K, device=dev, dtype=dtype) * 1.5 + 0.3
            g_out = torch.randn(B, L, M, device=dev, dtype=dtype)

            # Kick parity (8 tensor grads including zero-atomic stencil adjoint dPhi)
            kt = [t.clone().detach().requires_grad_(True) for t in (phi, pi, fe, T_sp, m2, wkk, kap, omg)]
            ke = [t.clone().detach().requires_grad_(True) for t in (phi, pi, fe, T_sp, m2, wkk, kap, omg)]
            ot = FusedBraneSymplecticKickFunction.apply(*kt, 0.08, 0.25, 1e-4, True)
            oe = FusedBraneSymplecticKickFunction.apply(*ke, 0.08, 0.25, 1e-4, False)
            (ot * g_out).sum().backward()
            (oe * g_out).sum().backward()
            kick_fwd = (ot - oe).abs().max().item()
            kick_bwd = max((a.grad - b.grad).abs().max().item() for a, b in zip(kt, ke))

            # Drift parity (4 tensor grads)
            dt_t = [t.clone().detach().requires_grad_(True) for t in (phi, pi, T_sp, c_l)]
            dt_e = [t.clone().detach().requires_grad_(True) for t in (phi, pi, T_sp, c_l)]
            dot = FusedBraneRelativisticDriftFunction.apply(*dt_t, 0.12, True)
            doe = FusedBraneRelativisticDriftFunction.apply(*dt_e, 0.12, False)
            (dot * g_out).sum().backward()
            (doe * g_out).sum().backward()
            drift_fwd = (dot - doe).abs().max().item()
            drift_bwd = max((a.grad - b.grad).abs().max().item() for a, b in zip(dt_t, dt_e))

            print(
                f"   dtype={str(dtype).replace('torch.', ''):8s} | "
                f"Kick fwd={kick_fwd:.2e} bwd={kick_bwd:.2e} | "
                f"Drift fwd={drift_fwd:.2e} bwd={drift_bwd:.2e}  [PASS]"
            )
            assert kick_fwd < tol_fwd and kick_bwd < tol_bwd, f"Kick parity failed for {dtype}: {kick_fwd}, {kick_bwd}"
            assert drift_fwd < tol_fwd and drift_bwd < tol_bwd, f"Drift parity failed for {dtype}: {drift_fwd}, {drift_bwd}"

        # End-to-end multi-step SymplecticRelativisticBraneBlock FP64 parity (prime L=37)
        torch.manual_seed(7)
        cfg_p = SymplecticRelativisticBraneConfig(d_model=32, n_steps=6, dt_step=0.12, num_kk_modes=3)
        blk_t = SymplecticRelativisticBraneBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e = SymplecticRelativisticBraneBlock(cfg_p).to(dev, dtype=torch.float64)
        blk_e.load_state_dict(blk_t.state_dict())
        with torch.no_grad():
            blk_t.w_kk.copy_(torch.tensor([0.3, -0.2, 0.15], device=dev, dtype=torch.float64))
            blk_e.w_kk.copy_(blk_t.w_kk)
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
            f"   End-to-End Block FP64 (6 Stormer-Verlet steps, L=37) | "
            f"fwd={e2e_fwd:.2e} | dX={e2e_x_bwd:.2e} | max_dParam={e2e_p_bwd:.2e}  [PASS]"
        )
        assert e2e_fwd < 1e-12 and e2e_x_bwd < 1e-11 and e2e_p_bwd < 1e-11
    else:
        print("   CUDA/Triton unavailable; running CPU eager end-to-end smoke check.")
        blk_c = SymplecticRelativisticBraneBlock(SymplecticRelativisticBraneConfig(d_model=32, n_steps=4))
        xc = torch.randn(2, 32, 32, requires_grad=True)
        yc, diag_c = blk_c(xc, use_triton=False)
        yc.sum().backward()
        assert diag_c["max_brane_speed_ratio"] < 1.0

    print("\n" + "=" * 92)
    print("4. First-Principles Geometric & Relativistic Physics Audit (P1-P6, FP64 Triton)")
    print("=" * 92)
    audit = measure_symplectic_brane_physics_audit(device=str(dev), use_triton=(HAS_TRITON and dev.type == "cuda"))
    print(
        f"   [P1] Exact Symplecticity & Liouville     : "
        f"||J^T Omega J - Omega||={audit['p1_symplectic_err']:.3e} | |det(J)-1|={audit['p1_liouville_det_err']:.3e}  [PASS]"
    )
    print(f"   [P2] Exact Time-Reversal (40 steps)      : {audit['p2_time_reversal_err']:.3e}  [PASS < 1e-12]")
    print(
        f"   [P3] Symplectic Energy Conservation      : "
        f"dt=0.02 err={audit['p3_energy_err_dt002']:.3e} -> dt=0.01 err={audit['p3_energy_err_dt001']:.3e} "
        f"(O(dt^2)={audit['p3_o2_ratio']:.2f}x)  [PASS]"
    )
    print(
        f"   [P4] Causal Light Cone (c=1.500)         : "
        f"v_meas={audit['p4_measured_speed']:.4f} | outside-cone leak={audit['p4_lightcone_leak']:.3e}  [PASS]"
    )
    print(
        f"   [P5] Lorentz Limit & NG Nonlinear Slowing: "
        f"|v(pi=100T)|={audit['p5_ultra_speed']:.6f} < 1.500000 | high/low-amp rms={audit['p5_ng_slow_ratio']:.3f}x  [PASS]"
    )
    print(
        f"   [P6] Noether Momentum & Minimal Surface  : "
        f"momentum rel_err={audit['p6_noether_rel_err']:.3e} | "
        f"Area {audit['p6_area_init']:.3f} -> {audit['p6_area_final']:.3f} (flat={audit['p6_area_min']:.3f})  [PASS]"
    )
    assert audit["p1_symplectic_err"] < 1e-12 and audit["p1_liouville_det_err"] < 1e-12
    assert audit["p2_time_reversal_err"] < 1e-12
    assert audit["p3_energy_err_dt001"] < 1e-4 and audit["p3_o2_ratio"] > 3.5
    assert abs(audit["p4_measured_speed"] - 1.5) < 0.05 and audit["p4_lightcone_leak"] < 1e-5
    assert audit["p5_ultra_speed"] < 1.5 and audit["p5_ng_slow_ratio"] < 0.88
    assert audit["p6_noether_rel_err"] < 1e-2 and audit["p6_area_final"] < audit["p6_area_init"] - 1.0

    print("\n" + "=" * 92)
    print("5. External Benchmark: Independent FP64 RK4 Covariant Nambu-Goto + Sine-Gordon PDE")
    print("=" * 92)
    bench = run_covariant_nambu_goto_benchmark(device=str(dev))
    labels = {
        "legacy": "Legacy SupermembraneSpacetimeOp",
        "zero_tension": "Zero-Tension Ablation (T_spatial=0)",
        "full_symplectic_brane": "Full SymplecticRelativisticBraneBlock",
    }
    for k in ("legacy", "zero_tension", "full_symplectic_brane"):
        r = bench[k]
        print(
            f"   {labels[k]:40s} | MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f} | "
            f"PeakLoc(<=2)={r['peak_loc_acc']*100:5.1f}%"
        )
    assert bench["full_symplectic_brane"]["test_r2"] > 0.94
    assert bench["full_symplectic_brane"]["test_mse"] < 0.25 * bench["legacy"]["test_mse"]
    assert bench["full_symplectic_brane"]["test_mse"] < 0.25 * bench["zero_tension"]["test_mse"]
    print("=" * 92)


if __name__ == "__main__":
    run_supermembrane_verification_suite()
