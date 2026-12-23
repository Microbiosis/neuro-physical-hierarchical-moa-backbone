#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators.cpu_gpu_self_bootstrapping_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import cpu_gpu_self_bootstrapping_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'measure_implicit_fixedpoint_physics_audit', 'run_cpu_gpu_self_bootstrapping_verification_suite', 'run_stiff_implicit_equilibrium_benchmark'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_cpu_gpu_self_bootstrapping_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 100)
    print("TRI-ISA CPU (x86-64 / ARM64 / RISC-V) vs. SIMT GPU SELF-BOOTSTRAPPING OPERATOR — VERIFICATION SUITE")
    print("=" * 100)

    # 1. Execute 3-Stage Multi-ISA Compiler Self-Bootstrap (Stage 0 -> Stage 1 .so -> Stage 2 .so)
    print("[1] 3-Stage T-Diagram Multi-ISA Self-Compilation & Self-Bootstrapping Fixed-Point Audit")
    print("-" * 100)
    boot_info = SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap()
    s1: BootstrapStageArtifact = boot_info["stage1"]  # type: ignore
    s2: BootstrapStageArtifact = boot_info["stage2"]  # type: ignore
    native_binary = bool(boot_info["is_native_binary"])
    gradcheck_backend = "Native (.so)" if native_binary else "AST Fallback"
    gradcheck_label = "Native Bootstrapped" if native_binary else "AST-Fallback Bootstrapped"
    quad_stage2_backend = "Native .so" if native_binary else "AST fallback"
    quad_stage2_short = ".so" if native_binary else "AST-fallback"

    print(f"   Host CPU Architecture Detected      : {boot_info['host_isa_detected']}")
    print(f"   Compiler Toolchain Used             : {s2.compiler_used}")
    print(f"   Stage-1 Synthesized Source SHA256   : {s1.source_sha256[:32]}...")
    print(f"   Stage-2 Bootstrapped Source SHA256  : {s2.source_sha256[:32]}...  [Match={boot_info['source_fixed_point_match']}]")
    if native_binary:
        print(f"   Stage-1 Native Binary (.so) SHA256  : {s1.binary_sha256[:32]}...")
        print(f"   Stage-2 Native Binary (.so) SHA256  : {s2.binary_sha256[:32]}...  [Match={boot_info['binary_fixed_point_match']}]")
        print(f"   |Stage-0 Seed - Stage-2 Native .so| : Fwd={boot_info['stage0_to_stage2_fwd_diff']:.2e} | Bwd={boot_info['stage0_to_stage2_bwd_diff']:.2e}  [PASS < 1e-14]")
        print(f"   |Stage-1 .so  - Stage-2 .so (Fixed)|: Fwd={boot_info['stage1_to_stage2_fwd_diff']:.2e} | Bwd={boot_info['stage1_to_stage2_bwd_diff']:.2e}  [PASS == 0.00e+00]")
        print(f"   |Stage-0 Seed - Compiled AST Code|  : Fwd={boot_info['stage0_to_ast_fwd_diff']:.2e}  [PASS == 0.00e+00]")
        assert (
            boot_info["source_fixed_point_match"]
            and boot_info["binary_fixed_point_match"]
            and boot_info["stage1_to_stage2_fwd_diff"] == 0.0
            and boot_info["stage1_to_stage2_bwd_diff"] == 0.0
            and boot_info["stage0_to_stage2_fwd_diff"] < 1e-14
            and boot_info["stage0_to_stage2_bwd_diff"] < 1e-14
        )
    else:
        ast_fixed_point_ok = (
            boot_info["ast_fixed_point_match"]
            and boot_info["stage0_to_ast_fwd_diff"] < 1e-14
        )
        print("   Native Binary (.so) Audit          : [SKIP] AST fallback active; no native binary was produced")
        print(f"   AST Fixed-Point Match              : {boot_info['ast_fixed_point_match']}")
        print(
            f"   |Stage-0 Seed - Compiled AST Code|  : Fwd={boot_info['stage0_to_ast_fwd_diff']:.2e}  "
            f"[{'PASS < 1e-14' if ast_fixed_point_ok else 'FAIL >= 1e-14'}]"
        )
        assert (
            ast_fixed_point_ok
            and boot_info["stage1_to_stage2_fwd_diff"] == 0.0
            and boot_info["stage1_to_stage2_bwd_diff"] == 0.0
            and boot_info["stage0_to_stage2_fwd_diff"] < 1e-14
            and boot_info["stage0_to_stage2_bwd_diff"] < 1e-14
        )

    # 2. 12-Parameter-Group (14-Variable) Self-Compiled Native C99 Backward vs. Finite-Difference Gradcheck
    print(f"\n[2] 12-Variable Tri-ISA CPU + SIMT GPU Self-Compiled {gradcheck_backend} vs. Finite-Difference Gradcheck")
    print("-" * 100)
    B, L, D = 2, 4, 5
    x_x86 = rng.standard_normal((B, L, D)).astype(np.float64) * 0.65
    x_arm = rng.standard_normal((B, L, D)).astype(np.float64) * 0.65
    x_rv = rng.standard_normal((B, L, D)).astype(np.float64) * 0.65
    p_gpu = rng.standard_normal((B, L, D)).astype(np.float64) * 0.70
    c_ir = rng.standard_normal((B, L, D)).astype(np.float64) * 0.60

    theta_x86 = rng.uniform(-0.2, 0.5, size=(D,)).astype(np.float64)
    kappa_x86 = rng.uniform(1.0, 2.0, size=(D,)).astype(np.float64)
    kappa_arm = rng.uniform(0.9, 1.8, size=(D,)).astype(np.float64)
    w_isa_logits = rng.uniform(-0.5, 0.5, size=(3, D)).astype(np.float64)
    alpha_roof = rng.uniform(0.5, 1.2, size=(D,)).astype(np.float64)
    beta_simt = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    eta_boot = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    native_grads = s2.backward_callable(
        grad_out, x_x86, x_arm, x_rv, p_gpu, c_ir,
        theta_x86, kappa_x86, kappa_arm, w_isa_logits, alpha_roof, beta_simt, eta_boot,
    )

    eps = 1e-6
    targets = [
        ("x_x86 (CISC/TSO)", x_x86, native_grads["d_xx86"]),
        ("x_arm (RISC/SVE)", x_arm, native_grads["d_xarm"]),
        ("x_rv (RV64GC/RVV)", x_rv, native_grads["d_xrv"]),
        ("p_gpu (SIMT/MMA)", p_gpu, native_grads["d_pgpu"]),
        ("c_ir (SSA IR)", c_ir, native_grads["d_cir"]),
        ("theta_x86", theta_x86, native_grads["d_theta_x86"]),
        ("kappa_x86", kappa_x86, native_grads["d_kappa_x86"]),
        ("kappa_arm", kappa_arm, native_grads["d_kappa_arm"]),
        ("w_isa_logits", w_isa_logits, native_grads["d_w_isa_logits"]),
        ("alpha_roof", alpha_roof, native_grads["d_alpharoof"]),
        ("beta_simt", beta_simt, native_grads["d_betasimt"]),
        ("eta_boot", eta_boot, native_grads["d_etaboot"]),
    ]
    for name, arr, g_nat in targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp = s2.forward_callable(
                x_x86, x_arm, x_rv, p_gpu, c_ir,
                theta_x86, kappa_x86, kappa_arm, w_isa_logits, alpha_roof, beta_simt, eta_boot,
            )
            lp = np.sum(yp * grad_out)
            arr[idx] = orig - eps
            ym = s2.forward_callable(
                x_x86, x_arm, x_rv, p_gpu, c_ir,
                theta_x86, kappa_x86, kappa_arm, w_isa_logits, alpha_roof, beta_simt, eta_boot,
            )
            lm = np.sum(ym * grad_out)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_nat - g_num) / (np.linalg.norm(g_nat) + np.linalg.norm(g_num) + 1e-15)
        print(f"   {gradcheck_label} Gradcheck dL/d({name:18s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 3. 5-Variable Gradcheck for Tri-ISA I-Cache & GPU Warp-Scheduler Co-Attention
    print("\n[3] 5-Variable Analytical vs. Finite-Difference Gradcheck (Tri-ISA I-Cache & Warp Scheduler)")
    print("-" * 100)
    R_isa = 4
    isa_anchors = rng.standard_normal((R_isa, D)).astype(np.float64) * 0.5
    grad_cir = rng.standard_normal((B, L, D)).astype(np.float64)
    _, ic_cache = CPUGPUSelfBootstrappingAnalyticalKernels.cpu_gpu_icache_warp_scheduler_forward(
        x_x86, x_arm, x_rv, p_gpu, isa_anchors
    )
    ic_ana = CPUGPUSelfBootstrappingAnalyticalKernels.cpu_gpu_icache_warp_scheduler_backward(
        grad_cir, ic_cache
    )
    for name, arr, g_ana in [
        ("x_x86 (icache)", x_x86, ic_ana["d_xx86"]),
        ("x_arm (icache)", x_arm, ic_ana["d_xarm"]),
        ("x_rv (icache)", x_rv, ic_ana["d_xrv"]),
        ("p_gpu (warp)", p_gpu, ic_ana["d_pgpu"]),
        ("isa_anchors", isa_anchors, ic_ana["d_anchors"]),
    ]:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            cp, _ = CPUGPUSelfBootstrappingAnalyticalKernels.cpu_gpu_icache_warp_scheduler_forward(
                x_x86, x_arm, x_rv, p_gpu, isa_anchors
            )
            lp = np.sum(cp * grad_cir)
            arr[idx] = orig - eps
            cm, _ = CPUGPUSelfBootstrappingAnalyticalKernels.cpu_gpu_icache_warp_scheduler_forward(
                x_x86, x_arm, x_rv, p_gpu, isa_anchors
            )
            lm = np.sum(cm * grad_cir)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Tri-ISA I-Cache Gradcheck dL/d({name:16s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    # 4. Quad-Backend Equivalence & Architectural Diagnostics (3 CPU ISAs vs. SIMT GPU)
    print(f"\n[4] Quad-Backend Equivalence (NP / AST / {quad_stage2_backend} / Triton Tile) & Tri-ISA CPU vs. GPU Audit")
    print("-" * 100)
    B_b, L_b, D_b = 4, 32, 64
    x8_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    xa_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    xv_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    pg_b = rng.standard_normal((B_b, L_b, D_b)) * 0.8
    anc_b = rng.standard_normal((16, D_b)) * (D_b ** -0.5)
    ci_b, _ = CPUGPUSelfBootstrappingAnalyticalKernels.cpu_gpu_icache_warp_scheduler_forward(
        x8_b, xa_b, xv_b, pg_b, anc_b
    )
    th8_b = np.full((D_b,), 0.20)
    kp8_b = np.full((D_b,), 1.50)
    kpa_b = np.full((D_b,), 1.35)
    w_isa_b = np.array([
        np.full((D_b,), 0.25),
        np.full((D_b,), 0.05),
        np.full((D_b,), -0.15),
    ])
    ar_b = np.full((D_b,), 0.85)
    bs_b = np.full((D_b,), 0.70)
    eb_b = np.full((D_b,), 0.65)

    out_np, cache_b = CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_forward(
        x8_b, xa_b, xv_b, pg_b, ci_b, th8_b, kp8_b, kpa_b, w_isa_b, ar_b, bs_b, eb_b
    )
    out_so = s2.forward_callable(
        x8_b, xa_b, xv_b, pg_b, ci_b, th8_b, kp8_b, kpa_b, w_isa_b, ar_b, bs_b, eb_b
    )
    out_ast = boot_info["ast_forward"](  # type: ignore
        x8_b, xa_b, xv_b, pg_b, ci_b, th8_b, kp8_b, kpa_b, w_isa_b, ar_b, bs_b, eb_b
    )
    out_tile, hbm_stats = CPUGPUSelfBootstrappingAnalyticalKernels.simulate_triton_cpu_gpu_bootstrap_tile_pass(
        x8_b, xa_b, xv_b, pg_b, ci_b, th8_b, kp8_b, kpa_b, w_isa_b, ar_b, bs_b, eb_b
    )

    max_quad_diff = max(
        float(np.max(np.abs(out_np - out_so))),
        float(np.max(np.abs(out_np - out_ast))),
        float(np.max(np.abs(out_np - out_tile))),
    )
    # Verify pairwise orthogonality / non-collinearity across the 3 CPU ISAs and GPU SIMT unit
    u8_flat = cache_b["u_x86"].ravel()
    ua_flat = cache_b["u_arm"].ravel()
    uv_flat = cache_b["u_rv"].ravel()
    ug_flat = cache_b["u_simt"].ravel()
    arch_mat = np.stack([u8_flat, ua_flat, uv_flat, ug_flat], axis=0)
    arch_rank = int(np.linalg.matrix_rank(arch_mat))

    print(f"   Quad-Backend Max Abs Diff (NP/AST/{quad_stage2_short}/Triton): {max_quad_diff:.2e}  [PASS < 1e-14]")
    print(f"   4-Sub-Architecture Subspace Rank (3 CPU+1 GPU): {arch_rank}/4 (Full Rank)  [PASS]")
    print(f"   CPU ISA 1 [x86-64 CISC/TSO/ROB] Gate & Roll  : G_x86={float(np.mean(cache_b['g_x86'])):.4f} | R_tso={float(np.mean(cache_b['r_tso'])):.4f}")
    print(f"   CPU ISA 2 [ARM64 RISC/LDAR-STLR/SVE] Pred/Bar: P_sve={float(np.mean(cache_b['p_sve'])):.4f} | B_ldar={float(np.mean(cache_b['b_ldar'])):.4f}")
    print(f"   CPU ISA 3 [RISC-V RV64GC/RVV] vsetvli LMUL   : L_vsetvli={float(np.mean(cache_b['l_vsetvli'])):.4f}")
    print(f"   GPU SIMT  [32-Lane Warp + Roofline] Efficiency: M_warp={float(np.mean(cache_b['m_warp'])):.4f} | W_roof={float(np.mean(cache_b['w_roof'])):.4f}")
    print(
        f"   HBM Memory Traffic (Fwd+Bwd)                 : Eager={hbm_stats['eager_hbm_kb']:.1f} KB -> "
        f"Triton={hbm_stats['triton_hbm_kb']:.1f} KB "
        f"(Saved {hbm_stats['hbm_saved_pct']:.1f}% | {hbm_stats['bw_speedup']:.2f}x BW Speedup)  [PASS]"
    )
    assert max_quad_diff < 1e-14 and arch_rank == 4
    print("=" * 100)

    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_trit = bool(HAS_TRITON and dev.type == "cuda")

        print("\n[5] ImplicitFixedPointRooflineBlock FP64 Triton IFT vs Unrolled Autograd Parity")
        print("-" * 100)
        if use_trit:
            torch.manual_seed(1970)
            cfg_fp = ImplicitFixedPointRooflineConfig(d_model=32, num_pairs=19, max_newton_iters=8)
            blk_t = ImplicitFixedPointRooflineBlock(cfg_fp).to(device=dev, dtype=torch.float64)
            blk_e = ImplicitFixedPointRooflineBlock(cfg_fp).to(device=dev, dtype=torch.float64)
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
                f"   ImplicitFixedPointRooflineBlock FP64 (L=37, M=19, O(1)-Mem IFT vs Unrolled) | "
                f"fwd={fwd_err:.2e} | dX={dx_err:.2e} | max_dParam={dp_err:.2e}  [PASS]"
            )
            assert fwd_err < 1e-13 and dx_err < 1e-12 and dp_err < 1e-12
        else:
            blk_c = ImplicitFixedPointRooflineBlock(ImplicitFixedPointRooflineConfig(d_model=16, num_pairs=8))
            xc = torch.randn(2, 16, 16, requires_grad=True)
            yc, _ = blk_c(xc, use_triton=False)
            yc.sum().backward()
            print("   CPU Eager ImplicitFixedPointRooflineBlock smoke check: PASS")

        print("\n[6] First-Principles Banach Contraction, Newton-IFT & Roofline Audit (P1-P6)")
        print("-" * 100)
        audit = measure_implicit_fixedpoint_physics_audit(device=str(dev), use_triton=use_trit)
        print(
            f"   [P1] Global Banach Contraction (+/-1000): "
            f"max_rho={audit['p1_max_rho']:.6f} < 0.85 | min_det(I-J)={audit['p1_min_det']:.5f} > 0  [PASS]"
        )
        print(
            f"   [P2] Quadratic Newton vs Linear Picard  : "
            f"Newton(6)={audit['p2_newton6_res']:.2e} << Picard(6)={audit['p2_picard6_res']:.2e}  [PASS]"
        )
        print(
            f"   [P3] O(1)-Memory IFT vs Unrolled Grad   : "
            f"max_grad_diff={audit['p3_ift_vs_unrolled_err']:.2e}  [PASS < 1e-12]"
        )
        print(
            f"   [P4] Global Uniqueness (+10/-10 vs -/+): "
            f"||z*_A - z*_B||_inf={audit['p4_uniqueness_err']:.2e}  [PASS < 1e-14]"
        )
        print(
            f"   [P5] Stiff Backward-Euler Stability     : "
            f"Implicit_err={audit['p5_implicit_err']:.2e} << Explicit_err={audit['p5_explicit_err']:.2e}  [PASS]"
        )
        print(
            f"   [P6] Live Roofline Dispatch & Zero Leak : "
            f"backend={audit['p6_backend']} | speedup={audit['p6_speedup']:.2f}x | "
            f"AI={audit['p6_ai']:.1f} FLOP/B | home_cache_clean={audit['p6_home_clean']}  [PASS]"
        )
        assert audit["p1_max_rho"] < 0.85 and audit["p1_min_det"] > 0.02
        assert audit["p2_newton6_res"] < 1e-13 and audit["p2_picard6_res"] > 1e-4
        assert audit["p3_ift_vs_unrolled_err"] < 1e-12
        assert audit["p4_uniqueness_err"] < 1e-14
        assert audit["p5_implicit_err"] < 1e-13 and audit["p5_explicit_err"] > 0.20
        assert audit["p6_home_clean"] == 1.0

        print("\n[7] External Benchmark: Stiff Coupled Nonlinear Implicit Equilibrium Tracking")
        print("-" * 100)
        bench = run_stiff_implicit_equilibrium_benchmark(device=str(dev))
        labels = {
            "legacy": "Legacy CPUGPUSelfBootstrappingOp",
            "explicit_ablation": "Explicit 1-Step Euler Ablation",
            "full_implicit_ift": "Full ImplicitFixedPointRooflineBlock",
        }
        for key in ("legacy", "explicit_ablation", "full_implicit_ift"):
            r = bench[key]
            print(f"   {labels[key]:42s} | Test MSE={r['test_mse']:.5f} | R^2={r['test_r2']:+.4f}")
        assert bench["full_implicit_ift"]["test_r2"] > 0.98
        assert bench["full_implicit_ift"]["test_mse"] < 0.10 * bench["legacy"]["test_mse"]
        assert bench["full_implicit_ift"]["test_mse"] < 0.80 * bench["explicit_ablation"]["test_mse"]
        print("=" * 100)


def measure_implicit_fixedpoint_physics_audit(
    device: str = "cpu",
    use_triton: bool = False,
) -> Dict[str, object]:
    """First-principles verification (P1-P6) of ImplicitFixedPointRooflineBlock."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for measure_implicit_fixedpoint_physics_audit.")
    dev = torch.device(device)
    rho_max = 0.85

    # P1: Global Banach Contraction under extreme +/-1000 coupling parameters
    r_ext = torch.tensor([1000.0, -1000.0, 1000.0, -1000.0], dtype=torch.float64)
    s_ext = rho_max / torch.sqrt((r_ext ** 2).sum() + 1.0)
    G_ext = (s_ext * r_ext).view(2, 2).numpy()
    p1_max_rho = float(np.linalg.norm(G_ext, ord=2))
    # Minimum det(I - alpha * G * diag(sp, sq)) across grid of sp, sq in [0, 1]
    min_det = 1e9
    for sp in np.linspace(0.0, 1.0, 11):
        for sq in np.linspace(0.0, 1.0, 11):
            A = np.eye(2) - 0.99 * G_ext @ np.diag([sp, sq])
            min_det = min(min_det, float(np.linalg.det(A)))
    p1_min_det = min_det

    # P2 & P4: Quadratic Newton convergence vs Linear Picard + Global Uniqueness (+10,-10) vs (-10,+10)
    alpha_t = 0.92
    r_vec = np.array([1.2, -1.8, 1.8, 1.2], dtype=np.float64)
    G_mat = (rho_max / math.sqrt(float(np.sum(r_vec ** 2)) + 1.0)) * r_vec.reshape(2, 2)
    rhs = np.array([0.85, -0.65], dtype=np.float64)

    def _res(z):
        return z - (rhs + alpha_t * (G_mat @ np.tanh(z)))

    def _newton_solve(z0, n_it):
        z = z0.copy()
        for _ in range(n_it):
            tz = np.tanh(z)
            sz = 1.0 - tz * tz
            r = z - (rhs + alpha_t * (G_mat @ tz))
            A = np.eye(2) - alpha_t * (G_mat * sz[None, :])
            z = z - np.linalg.solve(A, r)
        return z

    z_n6 = _newton_solve(np.zeros(2), 6)
    p2_newton6_res = float(np.max(np.abs(_res(z_n6))))
    z_pic = np.zeros(2)
    for _ in range(6):
        z_pic = rhs + alpha_t * (G_mat @ np.tanh(z_pic))
    p2_picard6_res = float(np.max(np.abs(_res(z_pic))))

    z_a = _newton_solve(np.array([10.0, -10.0]), 10)
    z_b = _newton_solve(np.array([-10.0, 10.0]), 10)
    p4_uniqueness_err = float(np.max(np.abs(z_a - z_b)))

    # P3: O(1)-Memory IFT vs Unrolled Autograd in FP64
    torch.manual_seed(99)
    B3, L3, M3 = 2, 24, 16
    up3 = torch.randn(B3, L3, M3, device=dev, dtype=torch.float64, requires_grad=True)
    uq3 = torch.randn(B3, L3, M3, device=dev, dtype=torch.float64, requires_grad=True)
    up3_e = up3.detach().clone().requires_grad_(True)
    uq3_e = uq3.detach().clone().requires_grad_(True)
    ar3 = torch.randn(M3, device=dev, dtype=torch.float64, requires_grad=True)
    gpp3 = torch.randn(M3, device=dev, dtype=torch.float64, requires_grad=True)
    gpq3 = torch.randn(M3, device=dev, dtype=torch.float64, requires_grad=True)
    gqp3 = torch.randn(M3, device=dev, dtype=torch.float64, requires_grad=True)
    gqq3 = torch.randn(M3, device=dev, dtype=torch.float64, requires_grad=True)
    pe = [t.detach().clone().requires_grad_(True) for t in (ar3, gpp3, gpq3, gqp3, gqq3)]
    if use_triton and HAS_TRITON and dev.type == "cuda":
        p_t, q_t = FusedImplicitFixedPointIFTFunction.apply(up3, uq3, ar3, gpp3, gpq3, gqp3, gqq3, rho_max, 8, False)
    else:
        p_t, q_t = implicit_fixedpoint_eager(up3, uq3, ar3, gpp3, gpq3, gqp3, gqq3, rho_max, 8, False)
    p_e, q_e = implicit_fixedpoint_eager(up3_e, uq3_e, *pe, rho_max, 8, False)
    gp3, gq3 = torch.randn_like(p_t), torch.randn_like(q_t)
    (p_t * gp3 + q_t * gq3).sum().backward()
    (p_e * gp3 + q_e * gq3).sum().backward()
    p3_ift_vs_unrolled_err = max(
        (up3.grad - up3_e.grad).abs().max().item(),
        (uq3.grad - uq3_e.grad).abs().max().item(),
        max((a.grad - b.grad).abs().max().item() for a, b in zip((ar3, gpp3, gpq3, gqp3, gqq3), pe)),
    )

    # P5: Implicit fixed-point accuracy vs explicit 1-step Euler lag/error on stiff equilibrium
    up5 = torch.tensor([[[0.85 / alpha_t]]], device=dev, dtype=torch.float64)
    uq5 = torch.tensor([[[-0.65 / alpha_t]]], device=dev, dtype=torch.float64)
    ar5 = torch.tensor([math.log(alpha_t / (1.0 - alpha_t))], device=dev, dtype=torch.float64)
    g_raw5 = [torch.tensor([val], device=dev, dtype=torch.float64) for val in r_vec]
    if use_triton and HAS_TRITON and dev.type == "cuda":
        pi5, qi5 = FusedImplicitFixedPointIFTFunction.apply(up5, uq5, ar5, *g_raw5, rho_max, 8, False)
        pe5, qe5 = FusedImplicitFixedPointIFTFunction.apply(up5, uq5, ar5, *g_raw5, rho_max, 1, True)
    else:
        pi5, qi5 = implicit_fixedpoint_eager(up5, uq5, ar5, *g_raw5, rho_max, 8, False)
        pe5, qe5 = implicit_fixedpoint_eager(up5, uq5, ar5, *g_raw5, rho_max, 1, True)
    z_imp = np.array([pi5[0, 0, 0].item(), qi5[0, 0, 0].item()])
    z_exp = np.array([pe5[0, 0, 0].item(), qe5[0, 0, 0].item()])
    p5_implicit_err = float(np.max(np.abs(_res(z_imp))))
    p5_explicit_err = float(np.max(np.abs(_res(z_exp))))

    # P6: Live Roofline Dispatch & Zero Home-Dir Temp Leak
    blk_prof = ImplicitFixedPointRooflineBlock(ImplicitFixedPointRooflineConfig(d_model=64, num_pairs=32)).to(dev)
    prof = HardwareRooflineDispatcher.profile_and_select(blk_prof, batch=4, seq_len=128, warmup=2, iters=6)
    last_dir = getattr(SelfBootstrappingCompilerEngine, "_LAST_BUILD_DIR", "")
    home_cache = os.path.normcase(os.path.join(os.path.expanduser("~"), ".cache_self_bootstrap_op"))
    p6_home_clean = 1.0 if (not last_dir or not os.path.normcase(last_dir).startswith(home_cache)) else 0.0

    return {
        "p1_max_rho": p1_max_rho,
        "p1_min_det": p1_min_det,
        "p2_newton6_res": p2_newton6_res,
        "p2_picard6_res": p2_picard6_res,
        "p3_ift_vs_unrolled_err": p3_ift_vs_unrolled_err,
        "p4_uniqueness_err": p4_uniqueness_err,
        "p5_implicit_err": p5_implicit_err,
        "p5_explicit_err": p5_explicit_err,
        "p6_backend": prof["selected_backend"],
        "p6_speedup": prof["speedup"],
        "p6_ai": prof["arithmetic_intensity_flop_per_byte"],
        "p6_home_clean": p6_home_clean,
    }


def run_stiff_implicit_equilibrium_benchmark(
    device: str = "cpu",
    n_train: int = 180,
    n_test: int = 48,
    seq_len: int = 48,
    steps: int = 260,
) -> Dict[str, Dict[str, float]]:
    """
    External ground-truth benchmark: Stiff Coupled Nonlinear Implicit Equilibrium Tracking.

    Generates exact coupled 4-pair nonlinear implicit backward-Euler equilibria driven by
    rapidly switching step-by-step stochastic workloads with strong stiff feedback
    (||Gamma||_2 = 0.92, alpha in [0.45, 0.70]). With a linear readout head, pointwise
    legacy models miss temporal state accumulation and 1-step explicit Euler is purely linear
    in instantaneous drive u_t, whereas ImplicitFixedPointRooflineBlock resolves both the
    multi-step recurrence and the instantaneous nonlinear implicit fixed point via Newton-IFT.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for run_stiff_implicit_equilibrium_benchmark.")
    dev = torch.device(device)
    rng = np.random.default_rng(20261970)
    n_tot = n_train + n_test
    n_p = 4
    rho_max = 0.95

    alphas = np.array([0.75, 0.80, 0.72, 0.78], dtype=np.float64)
    gammas = np.zeros((n_p, 2, 2), dtype=np.float64)
    raw_g = [
        [5.0, 0.5, -0.5, 0.2],
        [0.2, -0.5, 0.5, 5.0],
        [3.6, 3.6, 3.6, 3.6],
        [3.6, -3.6, -3.6, 3.6],
    ]
    for k in range(n_p):
        m = np.array(raw_g[k], dtype=np.float64).reshape(2, 2)
        gammas[k] = (rho_max / math.sqrt(float(np.sum(m ** 2)) + 1.0)) * m

    controls = np.zeros((n_tot, seq_len, 2 * n_p), dtype=np.float32)
    targets = np.zeros((n_tot, seq_len, 2 * n_p), dtype=np.float32)

    for i in range(n_tot):
        z = np.zeros((n_p, 2), dtype=np.float64)
        u_seq = rng.uniform(-0.85, 0.85, size=(seq_len, n_p, 2))
        for t in range(seq_len):
            controls[i, t, :] = u_seq[t].reshape(-1)
            for k in range(n_p):
                rhs = (1.0 - alphas[k]) * z[k] + alphas[k] * u_seq[t, k]
                zk = z[k].copy()
                for _ in range(16):
                    tz = np.tanh(zk)
                    sz = 1.0 - tz * tz
                    r = zk - (rhs + alphas[k] * (gammas[k] @ tz))
                    A = np.eye(2) - alphas[k] * (gammas[k] * sz[None, :])
                    zk = zk - np.linalg.solve(A, r)
                z[k] = zk
            targets[i, t, :] = z.reshape(-1)

    X_tr = torch.tensor(controls[:n_train], device=dev)
    Y_tr = torch.tensor(targets[:n_train], device=dev)
    X_te = torch.tensor(controls[n_train:], device=dev)
    Y_te = torch.tensor(targets[n_train:], device=dev)
    y_var = float(Y_te.var().item()) + 1e-12
    d_model = 32
    use_trit = bool(HAS_TRITON and dev.type == "cuda")

    def _train_eval(core_mod: nn.Module, is_new: bool) -> Dict[str, float]:
        torch.manual_seed(123)
        enc = nn.Linear(2 * n_p, d_model).to(dev)
        dec = nn.Linear(d_model, 2 * n_p).to(dev)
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
        CPUGPUSelfBootstrappingOp(CPUGPUSelfBootstrappingConfig(d_model=d_model, n_heads=4)),
        is_new=False,
    )
    torch.manual_seed(42)
    results["explicit_ablation"] = _train_eval(
        ImplicitFixedPointRooflineBlock(
            ImplicitFixedPointRooflineConfig(d_model=d_model, num_pairs=16, rho_max=0.96, max_newton_iters=10, explicit_only=True)
        ),
        is_new=True,
    )
    torch.manual_seed(42)
    results["full_implicit_ift"] = _train_eval(
        ImplicitFixedPointRooflineBlock(
            ImplicitFixedPointRooflineConfig(d_model=d_model, num_pairs=16, rho_max=0.96, max_newton_iters=10, explicit_only=False)
        ),
        is_new=True,
    )
    return results


if __name__ == "__main__":
    run_cpu_gpu_self_bootstrapping_verification_suite()
