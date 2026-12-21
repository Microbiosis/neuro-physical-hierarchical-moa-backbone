"""Controlled PyTorch ablation benchmark directly invoking CrossModalSemigroupLayer.

Addresses R13 from ``docs/PRODUCTION_REVIEW.md`` without modifying or inventing
numbers in the standalone NumPy script ``exp_cross_modal_msa_vs_cosine.py``:
- Reuses ``generate_dual_modality_dataset`` (640 train / 160 held-out test,
  3 seeds: 0, 1, 2) with identical encoder/decoder capacity and Adam schedule.
- Directly calls ``CrossModalSemigroupLayer`` (``U -> D -> Phi``) for every
  semigroup variant while keeping each mathematical law distinct:
  1. ``infonce_only``: encoder/decoder + InfoNCE baseline (no semigroup layer,
     no spectral-ratio term, no private-fiber variance floor).
  2. ``full``: ``CrossModalSemigroupLayer`` + InfoNCE + ``d_SR`` + fiber floor.
  3. ``no_evolve``: freezes ``skew_a = skew_b = 0`` (isolates stage ``U``).
  4. ``no_mix``: freezes ``mix_logit = +50`` so ``sigmoid(mix_logit) == 1``
     (decouples modalities, isolates discrete mixing stage ``D``).
  5. ``no_dsr``: removes the spectral-ratio geometry alignment loss.
  6. ``no_fiber``: removes the private-fiber variance floor.
- Cross-checks held-out covariance alignment and ranks using
  ``cross_modal_align_loss_np``, and records wall-clock throughput and peak
  PyTorch memory (CUDA ``max_memory_allocated`` or CPU ``tracemalloc``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from exp_cross_modal_msa_vs_cosine import (  # noqa: E402
    Dataset,
    _linear_probe_r2,
    _retrieval_r1,
    generate_dual_modality_dataset,
)
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators.cross_modal_semigroup import (  # noqa: E402
    CrossModalSemigroupConfig,
    CrossModalSemigroupLayer,
    cross_modal_align_loss_np,
)


class TorchDualModalityModel(nn.Module):
    """2D CoordConv visual encoder + MLP acoustic encoder + CrossModalSemigroupLayer."""

    def __init__(
        self,
        variant: str,
        c_conv: int = 8,
        hidden: int = 32,
        d_shared: int = 4,
        d_priv: int = 3,
        dt: float = 0.25,
        lindblad_gamma: float = 0.05,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.d_shared = d_shared
        self.d_priv = d_priv
        d_tot = d_shared + d_priv
        flat_conv = c_conv * 16

        self.conv_a = nn.Conv2d(3, c_conv, kernel_size=3, stride=2, padding=1)
        self.enc_a1 = nn.Linear(flat_conv, hidden)
        self.enc_a2 = nn.Linear(hidden, d_tot)
        self.dec_a1 = nn.Linear(d_tot, hidden)
        self.dec_a2 = nn.Linear(hidden, 64)

        self.enc_b1 = nn.Linear(16, hidden)
        self.enc_b2 = nn.Linear(hidden, d_tot)
        self.dec_b1 = nn.Linear(d_tot, hidden)
        self.dec_b2 = nn.Linear(hidden, 16)

        self.semigroup = CrossModalSemigroupLayer(
            CrossModalSemigroupConfig(
                shared_dim=d_shared,
                dt=dt,
                lindblad_gamma=lindblad_gamma,
            )
        )
        if variant == "no_evolve":
            with torch.no_grad():
                self.semigroup.skew_a.zero_()
                self.semigroup.skew_b.zero_()
            self.semigroup.skew_a.requires_grad_(False)
            self.semigroup.skew_b.requires_grad_(False)
        elif variant == "no_mix":
            with torch.no_grad():
                self.semigroup.mix_logit.fill_(50.0)
            self.semigroup.mix_logit.requires_grad_(False)

        g = torch.linspace(-1.0, 1.0, 8)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0)  # (1, 2, 8, 8)
        self.register_buffer("coords", coords, persistent=False)

    def encode_unmixed(
        self, x_vis: torch.Tensor, x_aud: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = x_vis.shape[0]
        coords = self.coords.expand(n, -1, -1, -1).to(dtype=x_vis.dtype)
        ha_c = torch.tanh(self.conv_a(torch.cat([x_vis, coords], dim=1))).reshape(n, -1)
        ha = torch.tanh(self.enc_a1(ha_c))
        out_a = self.enc_a2(ha)
        sa, fa = out_a[:, : self.d_shared], out_a[:, self.d_shared :]

        hb = torch.tanh(self.enc_b1(x_aud))
        out_b = self.enc_b2(hb)
        sb, fb = out_b[:, : self.d_shared], out_b[:, self.d_shared :]
        return sa, fa, sb, fb

    def encode(
        self, x_vis: torch.Tensor, x_aud: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sa, fa, sb, fb = self.encode_unmixed(x_vis, x_aud)
        if self.variant != "infonce_only":
            sa, sb = self.semigroup(sa, sb)
        return sa, fa, sb, fb

    def decode(
        self, sa: torch.Tensor, fa: torch.Tensor, sb: torch.Tensor, fb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([sa, fa], dim=1)
        zb = torch.cat([sb, fb], dim=1)
        xa_hat = self.dec_a2(torch.tanh(self.dec_a1(za)))
        xb_hat = self.dec_b2(torch.tanh(self.dec_b1(zb)))
        return xa_hat, xb_hat


def _infonce_torch(sa: torch.Tensor, sb: torch.Tensor, tau: float = 0.12) -> torch.Tensor:
    ua = F.normalize(sa, dim=1, eps=1e-8)
    ub = F.normalize(sb, dim=1, eps=1e-8)
    logits = (ua @ ub.T) / tau
    labels = torch.arange(sa.shape[0], device=sa.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def _spectral_ratio_torch(sa: torch.Tensor, sb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n = sa.shape[0]
    d = sa.shape[1]
    sa_c = sa - sa.mean(dim=0, keepdim=True)
    sb_c = sb - sb.mean(dim=0, keepdim=True)
    eye = torch.eye(d, device=sa.device, dtype=sa.dtype)
    ga = 0.5 * ((sa_c.T @ sa_c) / n + ((sa_c.T @ sa_c) / n).T) + eps * eye
    gb = 0.5 * ((sb_c.T @ sb_c) / n + ((sb_c.T @ sb_c) / n).T) + eps * eye
    eb, ub = torch.linalg.eigh(gb)
    eb = eb.clamp_min(eps)
    inv_sqrt_gb = (ub * eb.rsqrt().unsqueeze(0)) @ ub.T
    m = inv_sqrt_gb @ ga @ inv_sqrt_gb
    m = 0.5 * (m + m.T)
    em = torch.linalg.eigvalsh(m)
    lam_min = em[0].clamp_min(eps)
    lam_max = torch.maximum(em[-1], lam_min + eps)
    return 1.0 - torch.sqrt(lam_min / lam_max)


def _train_and_eval(
    train_ds: Dataset,
    test_ds: Dataset,
    variant: str,
    seed: int,
    device: str,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 0.01,
    align_weight: float = 0.15,
    dsr_weight: float = 0.12,
    fiber_floor: float = 0.12,
    fiber_weight: float = 0.25,
) -> dict[str, float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 999)
    model = TorchDualModalityModel(variant=variant).to(device=device, dtype=torch.float32)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    x_vis_tr = torch.tensor(train_ds.x_vis, dtype=torch.float32, device=device)
    x_aud_tr = torch.tensor(train_ds.x_aud, dtype=torch.float32, device=device)
    x_vis_te = torch.tensor(test_ds.x_vis, dtype=torch.float32, device=device)
    x_aud_te = torch.tensor(test_ds.x_aud, dtype=torch.float32, device=device)

    n_tot = train_ds.x_vis.shape[0]
    samples_seen = 0
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    else:
        tracemalloc.start()
    t0 = time.perf_counter()

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_tot)
        for start in range(0, n_tot, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 32:
                continue
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            xb_v = x_vis_tr[idx_t]
            xb_a = x_aud_tr[idx_t]
            samples_seen += int(xb_v.shape[0])

            opt.zero_grad(set_to_none=True)
            sa, fa, sb, fb = model.encode(xb_v, xb_a)
            xv_hat, xa_hat = model.decode(sa, fa, sb, fb)
            loss = F.mse_loss(xv_hat, xb_v.reshape(xb_v.shape[0], 64)) + F.mse_loss(xa_hat, xb_a)
            loss = loss + align_weight * _infonce_torch(sa, sb)
            if variant not in ("infonce_only", "no_dsr"):
                loss = loss + dsr_weight * _spectral_ratio_torch(sa, sb)
            if variant not in ("infonce_only", "no_fiber"):
                var_fa = fa.var(dim=0, unbiased=False)
                var_fb = fb.var(dim=0, unbiased=False)
                loss = loss + fiber_weight * (
                    F.relu(fiber_floor - var_fa).sum() + F.relu(fiber_floor - var_fb).sum()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    if device == "cuda":
        torch.cuda.synchronize()
        peak_bytes = float(torch.cuda.max_memory_allocated())
    else:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_bytes = float(peak)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    model.eval()
    with torch.no_grad():
        sa_tr, fa_tr, sb_tr, fb_tr = model.encode(x_vis_tr, x_aud_tr)
        sa_te, fa_te, sb_te, fb_te = model.encode(x_vis_te, x_aud_te)
        sa_sc, _, _, _ = model.encode(3.0 * x_vis_te, x_aud_te)
        ua_te, _, ub_te, _ = model.encode_unmixed(x_vis_te, x_aud_te)
        ua_sc, _, _, _ = model.encode_unmixed(3.0 * x_vis_te, x_aud_te)

    sa_tr_np, fa_tr_np = sa_tr.cpu().double().numpy(), fa_tr.cpu().double().numpy()
    sb_tr_np, fb_tr_np = sb_tr.cpu().double().numpy(), fb_tr.cpu().double().numpy()
    sa_te_np, fa_te_np = sa_te.cpu().double().numpy(), fa_te.cpu().double().numpy()
    sb_te_np, fb_te_np = sb_te.cpu().double().numpy(), fb_te.cpu().double().numpy()
    sa_sc_np = sa_sc.cpu().double().numpy()
    ua_te_np, ub_te_np = ua_te.cpu().double().numpy(), ub_te.cpu().double().numpy()
    ua_sc_np = ua_sc.cpu().double().numpy()

    def _cov_reg(arr: np.ndarray) -> np.ndarray:
        c = arr - arr.mean(axis=0, keepdims=True)
        return (c.T @ c) / len(arr) + 1e-9 * np.eye(arr.shape[1])

    align_diag = cross_modal_align_loss_np(
        _cov_reg(sa_te_np), _cov_reg(sb_te_np), fiber_a=fa_te_np, fiber_b=fb_te_np
    )
    unmixed_diag = cross_modal_align_loss_np(_cov_reg(ua_te_np), _cov_reg(ub_te_np))

    return {
        "shared_r2_vis": _linear_probe_r2(sa_tr_np, train_ds.z_shared, sa_te_np, test_ds.z_shared),
        "shared_r2_aud": _linear_probe_r2(sb_tr_np, train_ds.z_shared, sb_te_np, test_ds.z_shared),
        "priv_r2_vis": _linear_probe_r2(fa_tr_np, train_ds.p_vis, fa_te_np, test_ds.p_vis),
        "priv_r2_aud": _linear_probe_r2(fb_tr_np, train_ds.p_aud, fb_te_np, test_ds.p_aud),
        "test_d_sr_paired": float(align_diag["d_sr_shared"]),
        "test_d_sr_unmixed": float(unmixed_diag["d_sr_shared"]),
        "common_rank": float(align_diag["common_rank"]),
        "fiber_var_a": float(align_diag["fiber_var_a"]),
        "fiber_var_b": float(align_diag["fiber_var_b"]),
        "retrieval_r1_unmixed": _retrieval_r1(ua_te_np, ub_te_np),
        "retrieval_r1_unmixed_x3": _retrieval_r1(ua_sc_np, ub_te_np),
        "retrieval_r1_paired_fused": _retrieval_r1(sa_te_np, sb_te_np),
        "retrieval_r1_paired_x3": _retrieval_r1(sa_sc_np, sb_te_np),
        "samples_per_sec": float(samples_seen / elapsed),
        "peak_bytes": peak_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    train_ds = generate_dual_modality_dataset(n_samples=640, seed=100)
    test_ds = generate_dual_modality_dataset(n_samples=160, seed=200)
    seeds = (0, 1, 2)
    variants = ("infonce_only", "full", "no_evolve", "no_mix", "no_dsr", "no_fiber")
    summary: dict[str, dict[str, dict[str, float]]] = {}

    for variant in variants:
        runs = [
            _train_and_eval(train_ds, test_ds, variant=variant, seed=sd, device=args.device, epochs=args.epochs)
            for sd in seeds
        ]
        summary[variant] = {
            k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
            for k in runs[0]
        }

    print(json.dumps({"device": args.device, "epochs": args.epochs, "seeds": list(seeds), "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
