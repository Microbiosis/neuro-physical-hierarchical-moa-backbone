#!/usr/bin/env python3
"""Relocated verification/audit/benchmark suite for hybrid_moa_vl_operator_suite.moa_triton_kernels.moa_triton_kernels."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.moa_triton_kernels import moa_triton_kernels as _op

_OWN_NAMES = set(['_bind_operator', '_op', 'run_triton_kernel_verification'])


def _bind_operator(mod):
    """Bind operator module symbols (supports isolated temp-dir testing)."""
    global _op
    _op = mod
    for k, v in vars(mod).items():
        if not k.startswith("__") and k not in _OWN_NAMES:
            globals()[k] = v


_bind_operator(_op)


def run_triton_kernel_verification() -> None:
    rng = np.random.default_rng(2026)
    B, N, L, D = 2, 4, 64, 128

    v_vis = rng.standard_normal((B, L, D)) * 0.6
    t_txt = rng.standard_normal((B, L, D)) * 0.6
    c_align = rng.standard_normal((B, L, D)) * 0.4
    a_v = np.full((D,), 0.8)
    a_t = np.full((D,), 0.8)
    b_b = np.full((D,), 0.65)

    _, rep_vl = TritonTileSimulator.simulate_fused_cross_modal_vl_bilinear(
        v_vis, t_txt, c_align, a_v, a_t, b_b
    )

    proposals = rng.standard_normal((B, N, L, D)) * 0.5
    gamma = np.ones((D,))
    scale = np.ones((N, D))
    logits = rng.standard_normal((B, L, N))
    _, rep_mega = TritonTileSimulator.simulate_persistent_norm_sparse_topk_megakernel(
        proposals, gamma, scale, logits, top_k=2
    )

    print("=" * 92)
    for r in [rep_vl, rep_mega]:
        print(
            f"Kernel: {r.kernel_name:40s} | Diff: {r.max_abs_diff_vs_ref:.2e} | "
            f"Launches: {r.eager_launches}->{r.triton_launches} | "
            f"HBM Saved: {r.bandwidth_reduction_pct:.1f}%  [PASS]"
        )
        assert r.max_abs_diff_vs_ref < 1e-14

    if HAS_TRITON and torch.cuda.is_available():
        for dt_name, np_dt, th_dt, tol in [
            ("fp64", np.float64, torch.float64, 1e-13),
            ("fp32", np.float32, torch.float32, 1e-5),
        ]:
            B_t, N_t, L_t, D_t, K_t = 2, 4, 16, 64, 2
            vv_np = (rng.standard_normal((B_t, L_t, D_t)) * 0.6).astype(np_dt)
            tt_np = (rng.standard_normal((B_t, L_t, D_t)) * 0.6).astype(np_dt)
            ca_np = (rng.standard_normal((B_t, L_t, D_t)) * 0.4).astype(np_dt)
            av_np = rng.uniform(0.3, 1.1, size=(D_t,)).astype(np_dt)
            at_np = rng.uniform(0.3, 1.1, size=(D_t,)).astype(np_dt)
            bb_np = rng.uniform(0.2, 0.9, size=(D_t,)).astype(np_dt)
            dout_np = (rng.standard_normal((B_t, L_t, D_t)) * 0.5).astype(np_dt)
            lam_val = 0.35

            # PyTorch analytical reference
            vv_ref = torch.tensor(vv_np, dtype=th_dt, device="cuda", requires_grad=True)
            tt_ref = torch.tensor(tt_np, dtype=th_dt, device="cuda", requires_grad=True)
            ca_ref = torch.tensor(ca_np, dtype=th_dt, device="cuda", requires_grad=True)
            av_ref = torch.tensor(av_np, dtype=th_dt, device="cuda", requires_grad=True)
            at_ref = torch.tensor(at_np, dtype=th_dt, device="cuda", requires_grad=True)
            bb_ref = torch.tensor(bb_np, dtype=th_dt, device="cuda", requires_grad=True)
            dout_gpu = torch.tensor(dout_np, dtype=th_dt, device="cuda")

            g_ref = torch.sigmoid(av_ref.view(1, 1, -1) * vv_ref + at_ref.view(1, 1, -1) * tt_ref)
            inv_ref = torch.rsqrt(1.0 + lam_val * (vv_ref.pow(2) + tt_ref.pow(2)))
            out_ref = (
                g_ref * vv_ref
                + (1.0 - g_ref) * tt_ref
                + bb_ref.view(1, 1, -1) * (vv_ref * tt_ref + ca_ref) * inv_ref
            )
            out_ref.backward(dout_gpu)

            out_tri = launch_fused_cross_modal_vl_bilinear_triton(
                vv_ref.detach(), tt_ref.detach(), ca_ref.detach(),
                av_ref.detach(), at_ref.detach(), bb_ref.detach(), lam_norm=lam_val
            )
            dv_tri, dt_tri, dca_tri, dav_tri, dat_tri, dbb_tri = _launch_fused_cross_modal_vl_bilinear_bwd_triton(
                dout_gpu, vv_ref.detach(), tt_ref.detach(), ca_ref.detach(),
                av_ref.detach(), at_ref.detach(), bb_ref.detach(), lam_norm=lam_val
            )
            vl_fwd_err = float((out_ref.detach() - out_tri).abs().max().item())
            vl_bwd_err = max(
                float((vv_ref.grad - dv_tri).abs().max().item()),
                float((tt_ref.grad - dt_tri).abs().max().item()),
                float((ca_ref.grad - dca_tri).abs().max().item()),
                float((av_ref.grad - dav_tri).abs().max().item()),
                float((at_ref.grad - dat_tri).abs().max().item()),
                float((bb_ref.grad - dbb_tri).abs().max().item()),
            )

            # Megakernel 3-way Fwd + Bwd parity
            prop_np = (rng.standard_normal((B_t, N_t, L_t, D_t)) * 0.5).astype(np_dt)
            gam_np = rng.uniform(0.6, 1.4, size=(D_t,)).astype(np_dt)
            scl_np = rng.uniform(0.5, 1.3, size=(N_t, D_t)).astype(np_dt)
            logits_t = torch.tensor(rng.standard_normal((B_t, L_t, N_t)), dtype=th_dt, device="cuda")
            top_v, top_i = torch.topk(logits_t, k=K_t, dim=-1)
            top_w_init = torch.softmax(top_v, dim=-1).detach()

            prop_ref = torch.tensor(prop_np, dtype=th_dt, device="cuda", requires_grad=True)
            gam_ref = torch.tensor(gam_np, dtype=th_dt, device="cuda", requires_grad=True)
            scl_ref = torch.tensor(scl_np, dtype=th_dt, device="cuda", requires_grad=True)
            top_w_ref = top_w_init.clone().requires_grad_(True)

            inv_rms_p = torch.rsqrt(prop_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            p_norm_all = (prop_ref * inv_rms_p) * gam_ref.view(1, 1, 1, D_t) * scl_ref.view(1, N_t, 1, D_t)
            p_perm = p_norm_all.permute(0, 2, 1, 3)  # [B, L, N, D]
            idx_exp = top_i.unsqueeze(-1).expand(B_t, L_t, K_t, D_t)
            p_sel = torch.gather(p_perm, dim=2, index=idx_exp)
            out_mega_ref = (top_w_ref.unsqueeze(-1) * p_sel).sum(dim=2)
            out_mega_ref.backward(dout_gpu)

            out_mega_tri = launch_persistent_moa_megakernel_triton(
                prop_ref.detach(), gam_ref.detach(), scl_ref.detach(),
                top_i, top_w_ref.detach(), eps=1e-6
            )
            dp_tri, dgam_tri, dscl_tri, dw_tri = _launch_persistent_moa_megakernel_bwd_triton(
                dout_gpu, prop_ref.detach(), gam_ref.detach(), scl_ref.detach(),
                top_i, top_w_ref.detach(), eps=1e-6
            )
            mega_fwd_err = float((out_mega_ref.detach() - out_mega_tri).abs().max().item())
            mega_bwd_err = max(
                float((prop_ref.grad - dp_tri).abs().max().item()),
                float((gam_ref.grad - dgam_tri).abs().max().item()),
                float((scl_ref.grad - dscl_tri).abs().max().item()),
                float((top_w_ref.grad - dw_tri).abs().max().item()),
            )
            print(
                f"   [{dt_name}] VL Bilinear Triton Fwd/Bwd: {vl_fwd_err:.2e} / {vl_bwd_err:.2e} | "
                f"Megakernel Triton Fwd/Bwd: {mega_fwd_err:.2e} / {mega_bwd_err:.2e}  [PASS < {tol:.0e}]"
            )
            assert vl_fwd_err < tol and vl_bwd_err < tol
            assert mega_fwd_err < tol and mega_bwd_err < tol
    print("=" * 92)


if __name__ == "__main__":
    run_triton_kernel_verification()
