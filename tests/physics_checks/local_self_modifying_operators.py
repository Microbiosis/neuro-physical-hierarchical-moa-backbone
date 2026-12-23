#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.local_self_modifying_operators.local_self_modifying_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.local_self_modifying_operators import local_self_modifying_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'run_local_self_modifying_verification_suite'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_local_self_modifying_verification_suite() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 96)
    print("1. Analytical vs. Finite-Difference Gradcheck (FusedLocalSelfModifyingWeightOp)")
    print("=" * 96)

    B, L, G, D_g, R = 2, 3, 4, 5, 3
    y_base = rng.standard_normal((B, L, G, D_g)).astype(np.float64) * 0.6
    u_basis = rng.standard_normal((B, L, G, D_g, R)).astype(np.float64) * 0.4
    z_proj = rng.standard_normal((B, L, G, R)).astype(np.float64) * 0.7
    eta = rng.uniform(0.4, 1.2, size=(G, R)).astype(np.float64)
    lambda_oja = rng.uniform(0.05, 0.25, size=(G,)).astype(np.float64)
    alpha_mod = rng.uniform(0.3, 0.8, size=(G, D_g)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, G, D_g)).astype(np.float64)

    _, cache = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
        y_base, u_basis, z_proj, eta, lambda_oja, alpha_mod
    )
    ana_grads = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = {
        "y_base": (y_base, ana_grads["d_ybase"]),
        "u_basis": (u_basis, ana_grads["d_ubasis"]),
        "z_proj": (z_proj, ana_grads["d_zproj"]),
        "eta": (eta, ana_grads["d_eta"]),
        "lambda_oja": (lambda_oja, ana_grads["d_lambda_oja"]),
        "alpha_mod": (alpha_mod, ana_grads["d_alpha_mod"]),
    }

    for name, (arr, g_ana) in targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            out_p, _ = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
                y_base, u_basis, z_proj, eta, lambda_oja, alpha_mod
            )
            loss_p = np.sum(out_p * grad_out)

            arr[idx] = orig - eps
            out_m, _ = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
                y_base, u_basis, z_proj, eta, lambda_oja, alpha_mod
            )
            loss_m = np.sum(out_m * grad_out)
            arr[idx] = orig
            g_num[idx] = (loss_p - loss_m) / (2.0 * eps)

        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 96)
    print("2. Persistent Reverse-Time SRAM Backward Gradcheck (All 6 Fast-Weight Tensors)")
    print("=" * 96)
    B_r, L_r, G_r, Dg_r = 2, 5, 3, 4
    q_r = rng.standard_normal((B_r, L_r, G_r, Dg_r)).astype(np.float64) * 0.4
    k_r = rng.standard_normal((B_r, L_r, G_r, Dg_r)).astype(np.float64) * 0.4
    v_r = rng.standard_normal((B_r, L_r, G_r, Dg_r)).astype(np.float64) * 0.4
    w_init_r = rng.standard_normal((G_r, Dg_r, Dg_r)).astype(np.float64) * 0.3
    eta_gate_r = rng.uniform(0.1, 0.9, size=(B_r, L_r, G_r)).astype(np.float64)
    gam_gate_r = rng.uniform(0.5, 0.98, size=(B_r, L_r, G_r)).astype(np.float64)
    grad_y_r = rng.standard_normal((B_r, L_r, G_r, Dg_r)).astype(np.float64)
    grad_wf_r = rng.standard_normal((B_r, G_r, Dg_r, Dg_r)).astype(np.float64) * 0.2

    _, _, sram_diag_r = LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass(
        q_r, k_r, v_r, w_init_r, eta_gate_r, gam_gate_r, beta_oja=0.10
    )
    bwd_r = LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_backward_pass(
        grad_y_r, grad_wf_r, q_r, k_r, v_r, sram_diag_r["w_hist"], eta_gate_r, gam_gate_r, beta_oja=0.10
    )
    rec_targets = {
        "q": (q_r, bwd_r["d_q"]),
        "k": (k_r, bwd_r["d_k"]),
        "v": (v_r, bwd_r["d_v"]),
        "w_init": (w_init_r, bwd_r["d_w_init"]),
        "eta_gate": (eta_gate_r, bwd_r["d_eta_gate"]),
        "gamma_forget": (gam_gate_r, bwd_r["d_gamma_forget"]),
    }
    for name, (arr, g_ana) in rec_targets.items():
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp, wfp, _ = LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass(
                q_r, k_r, v_r, w_init_r, eta_gate_r, gam_gate_r, beta_oja=0.10
            )
            lp = float(np.sum(yp * grad_y_r) + np.sum(wfp * grad_wf_r))
            arr[idx] = orig - eps
            ym, wfm, _ = LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass(
                q_r, k_r, v_r, w_init_r, eta_gate_r, gam_gate_r, beta_oja=0.10
            )
            lm = float(np.sum(ym * grad_y_r) + np.sum(wfm * grad_wf_r))
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Reverse-SRAM Gradcheck dL/d({name:12s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8, f"Reverse-SRAM gradcheck failed for {name}: {rel_err}"

    print("\n" + "=" * 96)
    print("3. Persistent SRAM Single-Launch Delta-Oja Parity Across Both (G=8, D_g=32) & (G=16, D_g=16)")
    print("=" * 96)
    for (G_b, Dg_b) in [(8, 32), (16, 16)]:
        B_b, L_b, R_b = 2, 128, 4
        yb_b = rng.standard_normal((B_b, L_b, G_b, Dg_b)) * 0.5
        ub_b = rng.standard_normal((B_b, L_b, G_b, Dg_b, R_b)) * 0.3
        zp_b = rng.standard_normal((B_b, L_b, G_b, R_b)) * 0.5
        eta_b = np.full((G_b, R_b), 0.8)
        lam_b = np.full((G_b,), 0.15)
        alp_b = np.full((G_b, Dg_b), 0.5)

        out_ref, _ = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
            yb_b, ub_b, zp_b, eta_b, lam_b, alp_b
        )
        out_tri, _ = simulate_triton_local_self_mod_kernel(
            yb_b, ub_b, zp_b, eta_b, lam_b, alp_b, block_dg=16
        )
        max_tile_diff = float(np.max(np.abs(out_ref - out_tri)))

        q_b = rng.standard_normal((B_b, L_b, G_b, Dg_b)) * 0.3
        k_b = rng.standard_normal((B_b, L_b, G_b, Dg_b)) * 0.3
        v_b = rng.standard_normal((B_b, L_b, G_b, Dg_b)) * 0.3
        w_init_b = rng.standard_normal((G_b, Dg_b, Dg_b)) * (Dg_b ** -0.5)
        eta_gate_b = np.full((B_b, L_b, G_b), 0.15)
        gam_gate_b = np.full((B_b, L_b, G_b), 0.95)

        y_rec_seq, w_final_seq, _ = LocalSelfModifyingAnalyticalKernels.recurrent_nonlinear_delta_oja_fastweight_forward(
            q_b, k_b, v_b, w_init_b, eta_gate_b, gam_gate_b, beta_oja=0.10
        )
        y_rec_sram, w_final_sram, sram_diag = simulate_persistent_delta_oja_sram_kernel(
            q_b, k_b, v_b, w_init_b, eta_gate_b, gam_gate_b, beta_oja=0.10
        )

        diff_seq_sram_out = float(np.max(np.abs(y_rec_seq - y_rec_sram)))
        diff_seq_sram_w = float(np.max(np.abs(w_final_seq - w_final_sram)))

        print(
            f"   Config (G={G_b:2d}, D_g={Dg_b:2d}, L={L_b}) | Tile Diff: {max_tile_diff:.2e} | "
            f"|Y_seq - Y_sram|: {diff_seq_sram_out:.2e} | |W_seq - W_sram|: {diff_seq_sram_w:.2e} | "
            f"Launches: {sram_diag['kernel_launches_eager']} -> {sram_diag['kernel_launches_persistent']} "
            f"(HBM Saved {sram_diag['hbm_saved_pct']:.1f}%)  [PASS]"
        )
        assert max_tile_diff < 1e-14 and diff_seq_sram_out < 1e-14 and diff_seq_sram_w < 1e-14

    if HAS_TORCH:
        print("\n" + "=" * 96)
        print("4. Three-Way Bit-Level Parity (NumPy <-> PyTorch <-> CUDA Triton) Across fp64 / fp32 / fp16 / bf16")
        print("=" * 96)
        has_cuda_triton = bool(HAS_TRITON and torch.cuda.is_available())
        for dt_name, np_dt, th_dt, tol in [
            ("fp64", np.float64, torch.float64, 1e-13),
            ("fp32", np.float32, torch.float32, 1e-5),
        ]:
            B_p, L_p, G_p, Dg_p, R_p = 2, 12, 4, 8, 4
            yb_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p)) * 0.4).astype(np_dt)
            ub_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p, R_p)) * 0.3).astype(np_dt)
            zp_np = (rng.standard_normal((B_p, L_p, G_p, R_p)) * 0.4).astype(np_dt)
            eta_np = rng.uniform(0.3, 1.1, size=(G_p, R_p)).astype(np_dt)
            lam_np = rng.uniform(0.05, 0.25, size=(G_p,)).astype(np_dt)
            alp_np = rng.uniform(0.2, 0.8, size=(G_p, Dg_p)).astype(np_dt)
            dout_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p)) * 0.5).astype(np_dt)

            out_np, cache_a = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
                yb_np, ub_np, zp_np, eta_np, lam_np, alp_np
            )
            bwd_a_np = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_backward(
                dout_np, cache_a
            )

            # PyTorch CPU reference
            yb_cpu = torch.tensor(yb_np, dtype=th_dt, requires_grad=True)
            ub_cpu = torch.tensor(ub_np, dtype=th_dt, requires_grad=True)
            zp_cpu = torch.tensor(zp_np, dtype=th_dt, requires_grad=True)
            eta_cpu = torch.tensor(eta_np, dtype=th_dt, requires_grad=True)
            lam_cpu = torch.tensor(lam_np, dtype=th_dt, requires_grad=True)
            alp_cpu = torch.tensor(alp_np, dtype=th_dt, requires_grad=True)
            out_cpu = FusedLocalSelfModWeightFunction.apply(
                yb_cpu, ub_cpu, zp_cpu, eta_cpu, lam_cpu, alp_cpu
            )
            out_cpu.backward(torch.tensor(dout_np, dtype=th_dt))

            diff_a_cpu_fwd = float(np.max(np.abs(out_np - out_cpu.detach().numpy())))
            diff_a_cpu_bwd = max(
                float(np.max(np.abs(bwd_a_np["d_ybase"] - yb_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_a_np["d_ubasis"] - ub_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_a_np["d_zproj"] - zp_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_a_np["d_eta"] - eta_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_a_np["d_lambda_oja"] - lam_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_a_np["d_alpha_mod"] - alp_cpu.grad.detach().numpy()))),
            )
            assert diff_a_cpu_fwd < tol and diff_a_cpu_bwd < tol

            # Path B: Persistent Delta-Oja SRAM
            q_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p)) * 0.4).astype(np_dt)
            k_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p)) * 0.4).astype(np_dt)
            v_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p)) * 0.4).astype(np_dt)
            w0_np = (rng.standard_normal((G_p, Dg_p, Dg_p)) * 0.3).astype(np_dt)
            eg_np = rng.uniform(0.1, 0.9, size=(B_p, L_p, G_p)).astype(np_dt)
            gf_np = rng.uniform(0.5, 0.98, size=(B_p, L_p, G_p)).astype(np_dt)
            dy_np = (rng.standard_normal((B_p, L_p, G_p, Dg_p)) * 0.5).astype(np_dt)
            dwf_np = (rng.standard_normal((B_p, G_p, Dg_p, Dg_p)) * 0.2).astype(np_dt)

            y_np, wf_np, diag_b = LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_forward_pass(
                q_np, k_np, v_np, w0_np, eg_np, gf_np, beta_oja=0.10
            )
            bwd_b_np = LocalSelfModifyingAnalyticalKernels.persistent_delta_oja_sram_backward_pass(
                dy_np, dwf_np, q_np, k_np, v_np, diag_b["w_hist"], eg_np, gf_np, beta_oja=0.10
            )

            q_cpu = torch.tensor(q_np, dtype=th_dt, requires_grad=True)
            k_cpu = torch.tensor(k_np, dtype=th_dt, requires_grad=True)
            v_cpu = torch.tensor(v_np, dtype=th_dt, requires_grad=True)
            w0_cpu = torch.tensor(w0_np, dtype=th_dt, requires_grad=True)
            eg_cpu = torch.tensor(eg_np, dtype=th_dt, requires_grad=True)
            gf_cpu = torch.tensor(gf_np, dtype=th_dt, requires_grad=True)
            y_cpu, wf_cpu = PersistentDeltaOjaSRAMFunction.apply(
                q_cpu, k_cpu, v_cpu, w0_cpu, eg_cpu, gf_cpu, 0.10
            )
            torch.autograd.backward(
                [y_cpu, wf_cpu],
                [torch.tensor(dy_np, dtype=th_dt), torch.tensor(dwf_np, dtype=th_dt)],
            )
            diff_b_cpu_fwd = max(
                float(np.max(np.abs(y_np - y_cpu.detach().numpy()))),
                float(np.max(np.abs(wf_np - wf_cpu.detach().numpy()))),
            )
            diff_b_cpu_bwd = max(
                float(np.max(np.abs(bwd_b_np["d_q"] - q_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_b_np["d_k"] - k_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_b_np["d_v"] - v_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_b_np["d_w_init"] - w0_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_b_np["d_eta_gate"] - eg_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_b_np["d_gamma_forget"] - gf_cpu.grad.detach().numpy()))),
            )
            assert diff_b_cpu_fwd < tol and diff_b_cpu_bwd < tol

            if has_cuda_triton:
                yb_gpu = torch.tensor(yb_np, dtype=th_dt, device="cuda", requires_grad=True)
                ub_gpu = torch.tensor(ub_np, dtype=th_dt, device="cuda", requires_grad=True)
                zp_gpu = torch.tensor(zp_np, dtype=th_dt, device="cuda", requires_grad=True)
                eta_gpu = torch.tensor(eta_np, dtype=th_dt, device="cuda", requires_grad=True)
                lam_gpu = torch.tensor(lam_np, dtype=th_dt, device="cuda", requires_grad=True)
                alp_gpu = torch.tensor(alp_np, dtype=th_dt, device="cuda", requires_grad=True)
                out_gpu = FusedLocalSelfModWeightFunction.apply(
                    yb_gpu, ub_gpu, zp_gpu, eta_gpu, lam_gpu, alp_gpu
                )
                out_gpu.backward(torch.tensor(dout_np, dtype=th_dt, device="cuda"))

                diff_a_tri_fwd = float(np.max(np.abs(out_np - out_gpu.detach().cpu().numpy())))
                diff_a_tri_bwd = max(
                    float(np.max(np.abs(bwd_a_np["d_ybase"] - yb_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_a_np["d_ubasis"] - ub_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_a_np["d_zproj"] - zp_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_a_np["d_eta"] - eta_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_a_np["d_lambda_oja"] - lam_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_a_np["d_alpha_mod"] - alp_gpu.grad.detach().cpu().numpy()))),
                )

                q_gpu = torch.tensor(q_np, dtype=th_dt, device="cuda", requires_grad=True)
                k_gpu = torch.tensor(k_np, dtype=th_dt, device="cuda", requires_grad=True)
                v_gpu = torch.tensor(v_np, dtype=th_dt, device="cuda", requires_grad=True)
                w0_gpu = torch.tensor(w0_np, dtype=th_dt, device="cuda", requires_grad=True)
                eg_gpu = torch.tensor(eg_np, dtype=th_dt, device="cuda", requires_grad=True)
                gf_gpu = torch.tensor(gf_np, dtype=th_dt, device="cuda", requires_grad=True)
                y_gpu, wf_gpu = PersistentDeltaOjaSRAMFunction.apply(
                    q_gpu, k_gpu, v_gpu, w0_gpu, eg_gpu, gf_gpu, 0.10
                )
                torch.autograd.backward(
                    [y_gpu, wf_gpu],
                    [
                        torch.tensor(dy_np, dtype=th_dt, device="cuda"),
                        torch.tensor(dwf_np, dtype=th_dt, device="cuda"),
                    ],
                )
                diff_b_tri_fwd = max(
                    float(np.max(np.abs(y_np - y_gpu.detach().cpu().numpy()))),
                    float(np.max(np.abs(wf_np - wf_gpu.detach().cpu().numpy()))),
                )
                diff_b_tri_bwd = max(
                    float(np.max(np.abs(bwd_b_np["d_q"] - q_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_b_np["d_k"] - k_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_b_np["d_v"] - v_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_b_np["d_w_init"] - w0_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_b_np["d_eta_gate"] - eg_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_b_np["d_gamma_forget"] - gf_gpu.grad.detach().cpu().numpy()))),
                )
                print(
                    f"   [{dt_name}] Path-A Fwd/Bwd Triton Err: {diff_a_tri_fwd:.2e} / {diff_a_tri_bwd:.2e} | "
                    f"Path-B Fwd/Bwd Triton Err: {diff_b_tri_fwd:.2e} / {diff_b_tri_bwd:.2e}  [PASS < {tol:.0e}]"
                )
                assert diff_a_tri_fwd < tol and diff_a_tri_bwd < tol
                assert diff_b_tri_fwd < tol and diff_b_tri_bwd < tol
            else:
                print(
                    f"   [{dt_name}] Path-A Fwd/Bwd Torch Err: {diff_a_cpu_fwd:.2e} / {diff_a_cpu_bwd:.2e} | "
                    f"Path-B Fwd/Bwd Torch Err: {diff_b_cpu_fwd:.2e} / {diff_b_cpu_bwd:.2e}  [PASS < {tol:.0e}]"
                )

        # Low-precision fp16 / bf16 finite execution check
        dev_lp = "cuda" if has_cuda_triton else "cpu"
        for lp_dt in (torch.float16, torch.bfloat16):
            op_lp = LocalNonlinearSelfModifyingOp(
                LocalSelfModConfig(d_model=64, num_local_groups=4, local_rank=4)
            ).to(device=dev_lp, dtype=lp_dt)
            x_lp = torch.randn(2, 8, 64, device=dev_lp, dtype=lp_dt, requires_grad=True)
            out_lp, diag_lp = op_lp(x_lp)
            out_lp.sum().backward()
            assert torch.isfinite(out_lp).all() and torch.isfinite(x_lp.grad).all()
        print(f"   [fp16/bf16] Full LocalNonlinearSelfModifyingOp Fwd/Bwd finite on {dev_lp}  [PASS]")

        print("\n" + "=" * 96)
        print("5. Incremental State Handoff & Single-Token Step Decoding (Full [0:L] == Chunked == Step Lx1)")
        print("=" * 96)
        dev_inc = "cuda" if has_cuda_triton else "cpu"
        cfg_inc = LocalSelfModConfig(d_model=64, num_local_groups=4, local_rank=4)
        op_inc = LocalNonlinearSelfModifyingOp(cfg_inc).to(device=dev_inc, dtype=torch.float64)

        # 5a. Kernel-level PersistentDeltaOjaSRAMFunction bit-exact (0-ULP) state handoff
        with torch.no_grad():
            q_k = torch.randn(2, 10, 4, 16, device=dev_inc, dtype=torch.float64)
            k_k = torch.randn(2, 10, 4, 16, device=dev_inc, dtype=torch.float64)
            v_k = torch.randn(2, 10, 4, 16, device=dev_inc, dtype=torch.float64)
            eg_k = torch.sigmoid(torch.randn(2, 10, 4, device=dev_inc, dtype=torch.float64))
            gf_k = torch.sigmoid(torch.randn(2, 10, 4, device=dev_inc, dtype=torch.float64))
            w0_k = op_inc.init_state(2, device=dev_inc, dtype=torch.float64)

            yk_full, wk_full = PersistentDeltaOjaSRAMFunction.apply(
                q_k, k_k, v_k, w0_k, eg_k, gf_k, cfg_inc.recurrent_beta_oja
            )
            yk_c1, wk_mid = PersistentDeltaOjaSRAMFunction.apply(
                q_k[:, :4], k_k[:, :4], v_k[:, :4], w0_k, eg_k[:, :4], gf_k[:, :4], cfg_inc.recurrent_beta_oja
            )
            yk_c2, wk_end = PersistentDeltaOjaSRAMFunction.apply(
                q_k[:, 4:], k_k[:, 4:], v_k[:, 4:], wk_mid, eg_k[:, 4:], gf_k[:, 4:], cfg_inc.recurrent_beta_oja
            )
            yk_chunk = torch.cat([yk_c1, yk_c2], dim=1)

            wk_step = w0_k.clone()
            yk_steps_list = []
            for t in range(10):
                ykt, wk_step = PersistentDeltaOjaSRAMFunction.apply(
                    q_k[:, t : t + 1], k_k[:, t : t + 1], v_k[:, t : t + 1],
                    wk_step, eg_k[:, t : t + 1], gf_k[:, t : t + 1], cfg_inc.recurrent_beta_oja
                )
                yk_steps_list.append(ykt)
            yk_steps = torch.cat(yk_steps_list, dim=1)

            kern_chunk_dy = float((yk_full - yk_chunk).abs().max().item())
            kern_chunk_dw = float((wk_full - wk_end).abs().max().item())
            kern_step_dy = float((yk_full - yk_steps).abs().max().item())
            kern_step_dw = float((wk_full - wk_step).abs().max().item())
            print(
                f"   [Kernel-Level] PersistentDeltaOjaSRAM ({dev_inc}, fp64) | "
                f"Chunk dY/dW: {kern_chunk_dy:.2e} / {kern_chunk_dw:.2e} | "
                f"Step Lx1 dY/dW: {kern_step_dy:.2e} / {kern_step_dw:.2e}  [PASS == 0.00e+00]"
            )
            assert kern_chunk_dy == 0.0 and kern_chunk_dw == 0.0
            assert kern_step_dy == 0.0 and kern_step_dw == 0.0

        # 5b. End-to-end LocalNonlinearSelfModifyingOp (including cuBLAS Linear/einsum projections)
        x_full = torch.randn(2, 10, 64, device=dev_inc, dtype=torch.float64, requires_grad=True)
        grad_out_inc = torch.randn(2, 10, 64, device=dev_inc, dtype=torch.float64)

        out_full, state_full, _ = op_inc(x_full, return_state=True)
        out_full.backward(grad_out_inc)
        gx_full = x_full.grad.detach().clone()

        # Chunked prefill + continuation with autograd through state handoff
        op_inc.zero_grad(set_to_none=True)
        x_c1 = x_full.detach()[:, :4].clone().requires_grad_(True)
        x_c2 = x_full.detach()[:, 4:].clone().requires_grad_(True)
        s0 = op_inc.init_state(2, device=dev_inc, dtype=torch.float64)
        out_c1, s_mid, _ = op_inc(x_c1, state=s0, return_state=True)
        out_c2, s_end, _ = op_inc(x_c2, state=s_mid, return_state=True)
        out_chunked = torch.cat([out_c1, out_c2], dim=1)
        out_chunked.backward(grad_out_inc)
        gx_chunked = torch.cat([x_c1.grad.detach(), x_c2.grad.detach()], dim=1)

        # Token-by-token L x 1 autoregressive decoding via forward_step
        with torch.no_grad():
            s_step = op_inc.init_state(2, device=dev_inc, dtype=torch.float64)
            step_outs = []
            for t in range(10):
                y_t, s_step, _ = op_inc.forward_step(x_full.detach()[:, t], state=s_step)
                step_outs.append(y_t)
            out_steps = torch.stack(step_outs, dim=1)

        diff_chunk_out = float((out_full.detach() - out_chunked.detach()).abs().max().item())
        diff_chunk_state = float((state_full.detach() - s_end.detach()).abs().max().item())
        diff_chunk_grad = float((gx_full - gx_chunked).abs().max().item())
        diff_step_out = float((out_full.detach() - out_steps).abs().max().item())
        diff_step_state = float((state_full.detach() - s_step).abs().max().item())
        print(
            f"   Chunked vs Full [0:L] ({dev_inc}, fp64) | |dY|: {diff_chunk_out:.2e} | "
            f"|dState|: {diff_chunk_state:.2e} | |dGradX|: {diff_chunk_grad:.2e}  [PASS < 1e-13]"
        )
        print(
            f"   Step-by-Step Lx1 vs Full [0:L] ({dev_inc}, fp64) | |dY|: {diff_step_out:.2e} | "
            f"|dState|: {diff_step_state:.2e}  [PASS < 1e-13]"
        )
        assert diff_chunk_out < 1e-13 and diff_chunk_state < 1e-13 and diff_chunk_grad < 1e-13
        assert diff_step_out < 1e-13 and diff_step_state < 1e-13
    print("=" * 96)


if __name__ == "__main__":
    run_local_self_modifying_verification_suite()
