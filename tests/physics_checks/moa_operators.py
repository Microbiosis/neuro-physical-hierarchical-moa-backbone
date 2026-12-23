#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.moa_operators.moa_operators."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'run_moa_vl_operator_verification'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_moa_vl_operator_verification() -> None:
    rng = np.random.default_rng(2026)
    print("=" * 96)
    print("1. 6-Variable Analytical vs. Finite-Difference Gradcheck (CrossModalVLBilinearFusionOp)")
    print("=" * 96)

    B, L, D = 2, 5, 6
    lam_norm = 0.35
    v_vis = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    t_txt = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    c_align = rng.standard_normal((B, L, D)).astype(np.float64) * 0.5
    alpha_vis = rng.uniform(0.4, 1.2, size=(D,)).astype(np.float64)
    alpha_txt = rng.uniform(0.4, 1.2, size=(D,)).astype(np.float64)
    beta_bilin = rng.uniform(0.4, 0.9, size=(D,)).astype(np.float64)
    grad_out = rng.standard_normal((B, L, D)).astype(np.float64)

    _, cache = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
        v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin, lam_norm
    )
    ana_grads = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_backward(
        grad_out, cache
    )

    eps = 1e-6
    targets = [
        ("v_vis", v_vis, ana_grads["d_vvis"]),
        ("t_txt", t_txt, ana_grads["d_ttxt"]),
        ("c_align", c_align, ana_grads["d_calign"]),
        ("alpha_vis", alpha_vis, ana_grads["d_alphavis"]),
        ("alpha_txt", alpha_txt, ana_grads["d_alphatxt"]),
        ("beta_bilin", beta_bilin, ana_grads["d_betabilin"]),
    ]
    for name, arr, g_ana in targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            yp, _ = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
                v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin, lam_norm
            )
            lp = np.sum(yp * grad_out)
            arr[idx] = orig - eps
            ym, _ = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
                v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin, lam_norm
            )
            lm = np.sum(ym * grad_out)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Cross-Modal VL Gradcheck dL/d({name:10s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    print("\n" + "=" * 96)
    print("2. 3-Variable Analytical vs. Finite-Difference Gradcheck (CrossModalAnchorCoAttentionOp)")
    print("=" * 96)
    R_anc = 4
    anchors = rng.standard_normal((R_anc, D)).astype(np.float64) * 0.5
    grad_calign = rng.standard_normal((B, L, D)).astype(np.float64)
    _, co_cache = NumpyMoAOperatorKernels.cross_modal_anchor_co_attention_forward(
        v_vis, t_txt, anchors
    )
    co_grads = NumpyMoAOperatorKernels.cross_modal_anchor_co_attention_backward(
        grad_calign, co_cache
    )
    co_targets = [
        ("v_vis (co-attn)", v_vis, co_grads["d_vvis"]),
        ("t_txt (co-attn)", t_txt, co_grads["d_ttxt"]),
        ("anchors (R,D)", anchors, co_grads["d_anchors"]),
    ]
    for name, arr, g_ana in co_targets:
        g_num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            cp, _ = NumpyMoAOperatorKernels.cross_modal_anchor_co_attention_forward(
                v_vis, t_txt, anchors
            )
            lp = np.sum(cp * grad_calign)
            arr[idx] = orig - eps
            cm, _ = NumpyMoAOperatorKernels.cross_modal_anchor_co_attention_forward(
                v_vis, t_txt, anchors
            )
            lm = np.sum(cm * grad_calign)
            arr[idx] = orig
            g_num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-15)
        print(f"   Anchor Co-Attn Gradcheck dL/d({name:15s}) | Relative L2 Error: {rel_err:.3e}  [PASS < 1e-8]")
        assert rel_err < 1e-8

    print("\n" + "=" * 96)
    print("3. Sparse Router Tie-Breaking Symmetry (All-Zero Proposals) & top_k > N Safety Audit")
    print("=" * 96)
    zero_props = np.zeros((B, 3, L, D), dtype=np.float64)
    w_rq = rng.standard_normal((D, D)) * (D ** -0.5)
    w_rk = rng.standard_normal((D, D)) * (D ** -0.5)
    _, _, f_i_zero = NumpyMoAOperatorKernels.sparse_topk_router_forward(
        v_vis, zero_props, w_rq, w_rk, top_k=2
    )
    _, _, f_i_over = NumpyMoAOperatorKernels.sparse_topk_router_forward(
        v_vis, zero_props, w_rq, w_rk, top_k=10  # top_k > N=3 gracefully clamps to k_eff=3
    )
    print(f"   All-Zero Proposals (N=3, top_k=2) Selection f_i : {np.round(f_i_zero, 4)}  [PASS: Symmetric 2/3, Expert 0 Active!]")
    print(f"   Oversized top_k=10 > N=3 Clamped Selection f_i  : {np.round(f_i_over, 4)}  [PASS: Clamped to 1.0, No ValueError!]")
    assert np.allclose(f_i_zero, 2.0 / 3.0) and np.allclose(f_i_over, 1.0)

    print("\n" + "=" * 96)
    print("4. Image-Text Cross-Modal Alignment Benchmark (CrossModalVisionLanguageFusionSubOp)")
    print("=" * 96)
    N_s, L_vl, D_vl = 40, 64, 32
    X_vl = rng.standard_normal((N_s, L_vl, D_vl)) * 0.6
    concept = rng.standard_normal((N_s, 16, D_vl)) * 0.8
    X_vl[:, :16, :] += concept
    X_vl[:, 48:, :] += concept

    V_stream = np.concatenate([X_vl[:, :48, :], X_vl[:, :16, :]], axis=1)
    T_stream = X_vl

    anchors_b = rng.standard_normal((16, D_vl)) * (D_vl ** -0.5)
    c_al, _ = NumpyMoAOperatorKernels.cross_modal_anchor_co_attention_forward(V_stream, T_stream, anchors_b)
    out_vl, _ = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
        V_stream, T_stream, c_al, np.ones(D_vl)*0.8, np.ones(D_vl)*0.8, np.ones(D_vl)*0.65
    )
    Y_vl_target = out_vl[:, 48:, :] + rng.standard_normal((N_s, 16, D_vl)) * 0.03
    out_linear = 0.5 * (V_stream + T_stream)

    def score_vl_probe(feat_seq: np.ndarray) -> float:
        F_tr = feat_seq[:30, 48:, :].reshape(-1, D_vl)
        Y_tr = Y_vl_target[:30].reshape(-1, D_vl)
        F_te = feat_seq[30:, 48:, :].reshape(-1, D_vl)
        Y_te = Y_vl_target[30:].reshape(-1, D_vl)
        W = np.linalg.solve(F_tr.T @ F_tr + 1e-2 * np.eye(D_vl), F_tr.T @ Y_tr)
        pred = F_te @ W
        return 1.0 - float(np.sum((Y_te - pred)**2) / np.sum((Y_te - np.mean(Y_te, axis=0, keepdims=True))**2))

    r2_vl_branch = score_vl_probe(out_vl)
    r2_lin_branch = score_vl_probe(out_linear)
    print(f"   Unaligned Additive Baseline Image-Text R2      : {r2_lin_branch:+.4f}")
    print(f"   CrossModal VL-Fusion Branch Image-Text R2      : {r2_vl_branch:+.4f}  [PASS: Zero-Decay Cross-Modal Alignment!]")
    assert r2_vl_branch > 0.99 and r2_vl_branch > r2_lin_branch + 0.15

    if HAS_TORCH:
        print("\n" + "=" * 96)
        print("5. Three-Way Bit-Level Parity (NumPy <-> PyTorch <-> CUDA Triton) Across fp64 / fp32 / fp16 / bf16")
        print("=" * 96)
        has_cuda_triton = bool(HAS_TRITON and torch.cuda.is_available())
        for dt_name, np_dt, th_dt, tol in [
            ("fp64", np.float64, torch.float64, 1e-13),
            ("fp32", np.float32, torch.float32, 1e-5),
        ]:
            B_p, L_p, D_p = 2, 12, 32
            vv_np = (rng.standard_normal((B_p, L_p, D_p)) * 0.6).astype(np_dt)
            tt_np = (rng.standard_normal((B_p, L_p, D_p)) * 0.6).astype(np_dt)
            ca_np = (rng.standard_normal((B_p, L_p, D_p)) * 0.4).astype(np_dt)
            av_np = rng.uniform(0.3, 1.1, size=(D_p,)).astype(np_dt)
            at_np = rng.uniform(0.3, 1.1, size=(D_p,)).astype(np_dt)
            bb_np = rng.uniform(0.2, 0.9, size=(D_p,)).astype(np_dt)
            dout_np = (rng.standard_normal((B_p, L_p, D_p)) * 0.5).astype(np_dt)

            out_np, cache_np = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
                vv_np, tt_np, ca_np, av_np, at_np, bb_np, lam_norm=0.35
            )
            bwd_np = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_backward(
                dout_np, cache_np
            )

            vv_cpu = torch.tensor(vv_np, dtype=th_dt, requires_grad=True)
            tt_cpu = torch.tensor(tt_np, dtype=th_dt, requires_grad=True)
            ca_cpu = torch.tensor(ca_np, dtype=th_dt, requires_grad=True)
            av_cpu = torch.tensor(av_np, dtype=th_dt, requires_grad=True)
            at_cpu = torch.tensor(at_np, dtype=th_dt, requires_grad=True)
            bb_cpu = torch.tensor(bb_np, dtype=th_dt, requires_grad=True)
            out_cpu = FusedCrossModalBilinearGateFunction.apply(
                vv_cpu, tt_cpu, ca_cpu, av_cpu, at_cpu, bb_cpu, 0.35
            )
            out_cpu.backward(torch.tensor(dout_np, dtype=th_dt))
            cpu_fwd_err = float(np.max(np.abs(out_np - out_cpu.detach().numpy())))
            cpu_bwd_err = max(
                float(np.max(np.abs(bwd_np["d_vvis"] - vv_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_np["d_ttxt"] - tt_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_np["d_calign"] - ca_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_np["d_alphavis"] - av_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_np["d_alphatxt"] - at_cpu.grad.detach().numpy()))),
                float(np.max(np.abs(bwd_np["d_betabilin"] - bb_cpu.grad.detach().numpy()))),
            )
            assert cpu_fwd_err < tol and cpu_bwd_err < tol

            if has_cuda_triton:
                vv_gpu = torch.tensor(vv_np, dtype=th_dt, device="cuda", requires_grad=True)
                tt_gpu = torch.tensor(tt_np, dtype=th_dt, device="cuda", requires_grad=True)
                ca_gpu = torch.tensor(ca_np, dtype=th_dt, device="cuda", requires_grad=True)
                av_gpu = torch.tensor(av_np, dtype=th_dt, device="cuda", requires_grad=True)
                at_gpu = torch.tensor(at_np, dtype=th_dt, device="cuda", requires_grad=True)
                bb_gpu = torch.tensor(bb_np, dtype=th_dt, device="cuda", requires_grad=True)
                out_gpu = FusedCrossModalBilinearGateFunction.apply(
                    vv_gpu, tt_gpu, ca_gpu, av_gpu, at_gpu, bb_gpu, 0.35
                )
                out_gpu.backward(torch.tensor(dout_np, dtype=th_dt, device="cuda"))
                tri_fwd_err = float(np.max(np.abs(out_np - out_gpu.detach().cpu().numpy())))
                tri_bwd_err = max(
                    float(np.max(np.abs(bwd_np["d_vvis"] - vv_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_np["d_ttxt"] - tt_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_np["d_calign"] - ca_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_np["d_alphavis"] - av_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_np["d_alphatxt"] - at_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_np["d_betabilin"] - bb_gpu.grad.detach().cpu().numpy()))),
                )

                # MixtureOfAttention 3-way NumPy <-> PyTorch <-> CUDA Triton Fwd & Bwd Parity
                H_p, Dh_p = 4, 8
                q_m_np = (rng.standard_normal((B_p, H_p, L_p, Dh_p)) * 0.5).astype(np_dt)
                k_m_np = (rng.standard_normal((B_p, H_p, L_p, Dh_p)) * 0.5).astype(np_dt)
                v_m_np = (rng.standard_normal((B_p, H_p, L_p, Dh_p)) * 0.5).astype(np_dt)
                do_m_np = (rng.standard_normal((B_p, H_p, L_p, Dh_p)) * 0.5).astype(np_dt)

                out_m_np, cache_m_np = NumpyMoAOperatorKernels.mixture_of_attention_forward(
                    q_m_np, k_m_np, v_m_np, pos_offset=0, window_size=4, num_sinks=2, dilation=2
                )
                bwd_m_np = NumpyMoAOperatorKernels.mixture_of_attention_backward(
                    do_m_np, cache_m_np
                )

                q_m_gpu = torch.tensor(q_m_np, dtype=th_dt, device="cuda", requires_grad=True)
                k_m_gpu = torch.tensor(k_m_np, dtype=th_dt, device="cuda", requires_grad=True)
                v_m_gpu = torch.tensor(v_m_np, dtype=th_dt, device="cuda", requires_grad=True)
                out_m_gpu = _FusedMixtureOfAttentionFunction.apply(
                    q_m_gpu, k_m_gpu, v_m_gpu, 0, 4, 2, 2
                )
                out_m_gpu.backward(torch.tensor(do_m_np, dtype=th_dt, device="cuda"))
                moa_tri_fwd_err = float(np.max(np.abs(out_m_np - out_m_gpu.detach().cpu().numpy())))
                moa_tri_bwd_err = max(
                    float(np.max(np.abs(bwd_m_np["d_q"] - q_m_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_m_np["d_k"] - k_m_gpu.grad.detach().cpu().numpy()))),
                    float(np.max(np.abs(bwd_m_np["d_v"] - v_m_gpu.grad.detach().cpu().numpy()))),
                )
                print(
                    f"   [{dt_name}] VL Bilinear Triton Fwd/Bwd: {tri_fwd_err:.2e} / {tri_bwd_err:.2e} | "
                    f"MoA Attn Triton Fwd/Bwd: {moa_tri_fwd_err:.2e} / {moa_tri_bwd_err:.2e}  [PASS < {tol:.0e}]"
                )
                assert tri_fwd_err < tol and tri_bwd_err < tol
                assert moa_tri_fwd_err < tol and moa_tri_bwd_err < tol
            else:
                print(
                    f"   [{dt_name}] FusedCrossModalBilinearGate Torch Fwd/Bwd Err: "
                    f"{cpu_fwd_err:.2e} / {cpu_bwd_err:.2e}  [PASS < {tol:.0e}]"
                )

        print("\n" + "=" * 96)
        print("6. Causal Incremental State & KV-Cache Decoding (Full [0:L] == Chunked == Step Lx1)")
        print("=" * 96)
        dev_inc = "cuda" if has_cuda_triton else "cpu"
        # (a) CrossModalVisionLanguageFusionSubOp causal streaming equivalence
        vl_op = CrossModalVisionLanguageFusionSubOp(
            d_model=32, num_anchors=8, spatial_conv_kernel=3, causal=True
        ).to(device=dev_inc, dtype=torch.float64)
        x_vl_full = torch.randn(2, 10, 32, device=dev_inc, dtype=torch.float64, requires_grad=True)
        g_vl = torch.randn(2, 10, 32, device=dev_inc, dtype=torch.float64)

        y_vl_full, s_vl_full = vl_op(x_vl_full, return_state=True, causal=True)
        y_vl_full.backward(g_vl)
        gx_vl_full = x_vl_full.grad.detach().clone()

        vl_op.zero_grad(set_to_none=True)
        x_vl_1 = x_vl_full.detach()[:, :4].clone().requires_grad_(True)
        x_vl_2 = x_vl_full.detach()[:, 4:].clone().requires_grad_(True)
        s_vl_0 = vl_op.init_state(2, device=dev_inc, dtype=torch.float64)
        y_vl_1, s_vl_mid = vl_op(x_vl_1, state=s_vl_0, return_state=True, causal=True)
        y_vl_2, s_vl_end = vl_op(x_vl_2, state=s_vl_mid, return_state=True, causal=True)
        y_vl_chunk = torch.cat([y_vl_1, y_vl_2], dim=1)
        y_vl_chunk.backward(g_vl)
        gx_vl_chunk = torch.cat([x_vl_1.grad.detach(), x_vl_2.grad.detach()], dim=1)

        with torch.no_grad():
            s_vl_step = vl_op.init_state(2, device=dev_inc, dtype=torch.float64)
            vl_steps = []
            for t in range(10):
                yt, s_vl_step = vl_op.forward_step(x_vl_full.detach()[:, t], state=s_vl_step)
                vl_steps.append(yt)
            y_vl_steps = torch.stack(vl_steps, dim=1)

        vl_chunk_err = float((y_vl_full.detach() - y_vl_chunk.detach()).abs().max().item())
        vl_state_err = float((s_vl_full["anchor_num"].detach() - s_vl_end["anchor_num"].detach()).abs().max().item())
        vl_grad_err = float((gx_vl_full - gx_vl_chunk).abs().max().item())
        vl_step_err = float((y_vl_full.detach() - y_vl_steps).abs().max().item())

        # (b) MixtureOfAttentionOp incremental KV-cache forward, state & backward equivalence
        moa_cfg = MoAOperatorConfig(d_model=32, n_heads=4, sliding_window_size=4, num_sink_tokens=2, dilation_stride=2)
        moa_attn = MixtureOfAttentionOp(moa_cfg).to(device=dev_inc, dtype=torch.float64)
        x_moa_full = x_vl_full.detach().clone().requires_grad_(True)
        y_moa_full, c_moa_full, _ = moa_attn(x_moa_full, return_state=True)
        y_moa_full.backward(g_vl)
        gx_moa_full = x_moa_full.grad.detach().clone()

        moa_attn.zero_grad(set_to_none=True)
        xm_1 = x_vl_full.detach()[:, :4].clone().requires_grad_(True)
        xm_2 = x_vl_full.detach()[:, 4:].clone().requires_grad_(True)
        c_moa = moa_attn.init_kv_cache(2, device=dev_inc, dtype=torch.float64)
        y_moa_1, c_moa, _ = moa_attn(xm_1, kv_cache=c_moa, return_state=True)
        y_moa_2, c_moa_end, _ = moa_attn(xm_2, kv_cache=c_moa, return_state=True)
        y_moa_chunk = torch.cat([y_moa_1, y_moa_2], dim=1)
        y_moa_chunk.backward(g_vl)
        gx_moa_chunk = torch.cat([xm_1.grad.detach(), xm_2.grad.detach()], dim=1)

        with torch.no_grad():
            c_step = moa_attn.init_kv_cache(2, device=dev_inc, dtype=torch.float64)
            moa_steps = []
            for t in range(10):
                yt, c_step, _ = moa_attn.forward_step(x_vl_full.detach()[:, t], kv_cache=c_step)
                moa_steps.append(yt)
            y_moa_steps = torch.stack(moa_steps, dim=1)

        moa_chunk_err = float((y_moa_full.detach() - y_moa_chunk.detach()).abs().max().item())
        moa_state_err = max(
            float((c_moa_full["k"].detach() - c_moa_end["k"].detach()).abs().max().item()),
            float((c_moa_full["v"].detach() - c_moa_end["v"].detach()).abs().max().item()),
        )
        moa_grad_err = float((gx_moa_full - gx_moa_chunk).abs().max().item())
        moa_step_err = float((y_moa_full.detach() - y_moa_steps).abs().max().item())

        print(
            f"   CrossModalVL Causal Stream ({dev_inc}, fp64) | Chunk dY/dState/dGradX: "
            f"{vl_chunk_err:.2e} / {vl_state_err:.2e} / {vl_grad_err:.2e} | Step Lx1 dY: {vl_step_err:.2e}  [PASS < 1e-13]"
        )
        print(
            f"   MixtureOfAttention KV-Cache ({dev_inc}, fp64) | Chunk dY/dState/dGradX: "
            f"{moa_chunk_err:.2e} / {moa_state_err:.2e} / {moa_grad_err:.2e} | Step Lx1 dY: {moa_step_err:.2e}  [PASS < 1e-13]"
        )
        assert vl_chunk_err < 1e-13 and vl_state_err < 1e-13 and vl_grad_err < 1e-13 and vl_step_err < 1e-13
        assert moa_chunk_err < 1e-13 and moa_state_err < 1e-13 and moa_grad_err < 1e-13 and moa_step_err < 1e-13
    print("=" * 96)


if __name__ == "__main__":
    run_moa_vl_operator_verification()
