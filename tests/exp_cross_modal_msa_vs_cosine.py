"""Controlled 2D-Conv dual-modality benchmark: Cosine vs. InfoNCE vs. MSA d_SR.

Upgrades the visual encoder from a flat MLP to a genuine 2D convolutional
feature extractor (3x3 Conv2d with exact analytic im2col backprop + spatial
coordinate channels + tanh pooling) so Modality A truly learns 2D spatial
position, velocity stretch, and illumination attributes without any ground-truth
projection matrices.

Controlled comparison (3 random seeds, identical capacity & Adam schedule):
1. `cosine`: reconstruction + bare Euclidean cosine alignment on shared z.
2. `infonce`: reconstruction + symmetric CLIP-style InfoNCE (strong baseline).
3. `msa_dsr`: reconstruction + InfoNCE + zero-ridge Spectral Ratio (`d_SR`)
   geometry alignment + private-fiber variance floor.

All evaluation metrics are computed strictly on a held-out test split.
The three-way comparison uses NumPy analytic gradients. A separate PyTorch
experiment exercises ``CrossModalSemigroupLayer`` and the pullback metric with autograd.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """Paired dual-modality dataset with ground-truth latent and private factors."""

    x_vis: np.ndarray  # (N, 1, 8, 8)
    x_aud: np.ndarray  # (N, 16)
    z_shared: np.ndarray  # (N, 4) -> (px, py, vx, vy)
    p_vis: np.ndarray  # (N, 3) -> (alpha_v, beta_x, beta_y)
    p_aud: np.ndarray  # (N, 2) -> (cos phi_a, sin phi_a)


def generate_dual_modality_dataset(
    n_samples: int, seed: int, noise_std: float = 0.02
) -> Dataset:
    """Generate nonlinear paired 2D-visual and 1D-event observations."""
    rng = np.random.default_rng(seed)

    px = rng.uniform(0.18, 0.82, size=n_samples)
    py = rng.uniform(0.18, 0.82, size=n_samples)
    vx = rng.uniform(-1.0, 1.0, size=n_samples)
    vy = rng.uniform(-1.0, 1.0, size=n_samples)
    z_shared = np.stack([px, py, vx, vy], axis=1)

    alpha_v = rng.uniform(0.5, 1.6, size=n_samples)
    beta_x = rng.uniform(-0.25, 0.25, size=n_samples)
    beta_y = rng.uniform(-0.25, 0.25, size=n_samples)
    p_vis = np.stack([alpha_v, beta_x, beta_y], axis=1)

    phi_a = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)
    p_aud = np.stack([np.cos(phi_a), np.sin(phi_a)], axis=1)

    grid = np.linspace(0.0, 1.0, 8)
    gx, gy = np.meshgrid(grid, grid, indexing="xy")  # (8, 8)
    dx = gx[None, :, :] - px[:, None, None] - 0.12 * vx[:, None, None]
    dy = gy[None, :, :] - py[:, None, None] - 0.12 * vy[:, None, None]
    blob = np.exp(-((dx**2 + dy**2) / (2.0 * 0.17**2)))
    illum_grad = (beta_x[:, None, None] * (gx[None, :, :] - 0.5)) + (
        beta_y[:, None, None] * (gy[None, :, :] - 0.5)
    )
    img = (
        alpha_v[:, None, None] * blob
        + illum_grad
        + rng.normal(0.0, noise_std, (n_samples, 8, 8))
    )

    freqs = np.linspace(1.0, 4.0, 16)[None, :]
    phases = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)[None, :]
    speed = np.sqrt(vx**2 + vy**2)[:, None]
    wall_dist = np.minimum(np.minimum(px, 1.0 - px), np.minimum(py, 1.0 - py))[:, None]
    logits = (
        2.2 * (px[:, None] - 0.5) * np.cos(phases)
        + 2.2 * (py[:, None] - 0.5) * np.sin(phases)
        + 1.1 * vx[:, None] * np.cos(2.0 * phases)
        + 1.1 * vy[:, None] * np.sin(2.0 * phases)
        + 0.7 * speed * np.cos(phases)
        - 0.6 * wall_dist
        + 0.9 * np.cos(freqs * 0.5 + phases - phi_a[:, None])
    )
    logits = logits + rng.normal(0.0, noise_std * 2.0, (n_samples, 16))
    x_aud = 1.0 / (1.0 + np.exp(-logits))

    return Dataset(
        x_vis=img[:, None, :, :].astype(np.float64),
        x_aud=x_aud.astype(np.float64),
        z_shared=z_shared.astype(np.float64),
        p_vis=p_vis.astype(np.float64),
        p_aud=p_aud.astype(np.float64),
    )


def _xavier(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    fan_in = int(np.prod(shape[1:])) if len(shape) > 2 else shape[0]
    fan_out = shape[0] if len(shape) > 2 else shape[1]
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape)


def _im2col_3x3_stride2_pad1(x: np.ndarray) -> np.ndarray:
    """Convert ``(N, C, 8, 8)`` into patches ``(N, 16, C*9)`` (output 4x4)."""
    n, c, _, _ = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    cols = np.empty((n, 16, c * 9), dtype=x.dtype)
    idx = 0
    for oh in range(4):
        sh = oh * 2
        for ow in range(4):
            sw = ow * 2
            cols[:, idx, :] = xp[:, :, sh : sh + 3, sw : sw + 3].reshape(n, c * 9)
            idx += 1
    return cols


def _build_coord_channels(n: int) -> np.ndarray:
    """Construct static normalized ``(x, y)`` CoordConv channels ``(N, 2, 8, 8)``."""
    g = np.linspace(-1.0, 1.0, 8)
    gx, gy = np.meshgrid(g, g, indexing="xy")
    coords = np.stack([gx, gy], axis=0)[None, :, :, :]
    return np.repeat(coords, n, axis=0)


class ConvTwoModalityModel:
    """2D-Conv visual encoder + MLP acoustic encoder with exact analytic grads."""

    def __init__(
        self,
        c_conv: int = 8,
        hidden: int = 32,
        d_shared: int = 4,
        d_priv: int = 3,
        seed: int = 0,
    ) -> None:
        """Initialize 2D-Conv visual and MLP acoustic parameters."""
        rng = np.random.default_rng(seed)
        d_tot = d_shared + d_priv
        self.c_conv = c_conv
        self.d_shared = d_shared
        self.d_priv = d_priv
        # Visual input uses CoordConv: (img, gx, gy) -> 3 channels of 8x8
        c_in = 3
        flat_conv = c_conv * 16  # 4x4 spatial map * c_conv
        self.params: dict[str, np.ndarray] = {
            # Visual 2D Conv Encoder: (3, 8, 8) -> (c_conv, 4, 4) -> hidden -> d_tot
            "Wc": _xavier(rng, (c_conv, c_in * 9)),
            "bc": np.zeros(c_conv),
            "Wa1": _xavier(rng, (flat_conv, hidden)),
            "ba1": np.zeros(hidden),
            "Wa2": _xavier(rng, (hidden, d_tot)),
            "ba2": np.zeros(d_tot),
            # Visual Decoder: d_tot -> hidden -> 64
            "Da1": _xavier(rng, (d_tot, hidden)),
            "da1": np.zeros(hidden),
            "Da2": _xavier(rng, (hidden, 64)),
            "da2": np.zeros(64),
            # Acoustic 1D MLP Encoder: 16 -> hidden -> d_tot
            "Wb1": _xavier(rng, (16, hidden)),
            "bb1": np.zeros(hidden),
            "Wb2": _xavier(rng, (hidden, d_tot)),
            "bb2": np.zeros(d_tot),
            # Acoustic Decoder: d_tot -> hidden -> 16
            "Db1": _xavier(rng, (d_tot, hidden)),
            "db1": np.zeros(hidden),
            "Db2": _xavier(rng, (hidden, 16)),
            "db2": np.zeros(16),
        }

    def encode_a(
        self, x_vis: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode a batch of 2D visual frames via 3x3 CoordConv."""
        p = self.params
        n = x_vis.shape[0]
        coords = _build_coord_channels(n)
        x_in = np.concatenate([x_vis, coords], axis=1)  # (N, 3, 8, 8)
        cols = _im2col_3x3_stride2_pad1(x_in)  # (N, 16, 27)
        conv_pre = np.einsum("npi,oi->npo", cols, p["Wc"]) + p["bc"]
        conv_act = np.tanh(conv_pre)  # (N, 16, c_conv)
        flat = conv_act.reshape(n, -1)
        h = np.tanh(flat @ p["Wa1"] + p["ba1"])
        out = h @ p["Wa2"] + p["ba2"]
        return cols, conv_act, h, out[:, : self.d_shared], out[:, self.d_shared :]

    def encode_b(self, x_aud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode a batch of 1D discrete event probability vectors."""
        p = self.params
        h = np.tanh(x_aud @ p["Wb1"] + p["bb1"])
        out = h @ p["Wb2"] + p["bb2"]
        return h, out[:, : self.d_shared], out[:, self.d_shared :]

    def decode_a(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode concatenated latent vector back to flattened visual frame."""
        p = self.params
        h = np.tanh(z @ p["Da1"] + p["da1"])
        return h, h @ p["Da2"] + p["da2"]

    def decode_b(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode concatenated latent vector back to 1D event probabilities."""
        p = self.params
        h = np.tanh(z @ p["Db1"] + p["db1"])
        return h, h @ p["Db2"] + p["db2"]


def _spectral_ratio_and_grads(
    cov_a: np.ndarray, cov_b: np.ndarray, eps: float = 1e-6
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Spectral Ratio d_SR and exact gradients wrt (cov_a, cov_b)."""
    d = cov_a.shape[0]
    ga = 0.5 * (cov_a + cov_a.T) + eps * np.eye(d)
    gb = 0.5 * (cov_b + cov_b.T) + eps * np.eye(d)

    eb, ub = np.linalg.eigh(gb)
    eb = np.maximum(eb, eps)
    inv_sqrt_gb = (ub * (1.0 / np.sqrt(eb))) @ ub.T

    m = inv_sqrt_gb @ ga @ inv_sqrt_gb
    m = 0.5 * (m + m.T)
    em, wm = np.linalg.eigh(m)
    lam_min = float(max(em[0], eps))
    lam_max = float(max(em[-1], lam_min + eps))
    sqrt_r = math.sqrt(lam_min / lam_max)
    d_sr = 1.0 - sqrt_r

    v_min = inv_sqrt_gb @ wm[:, 0]
    v_max = inv_sqrt_gb @ wm[:, -1]
    vv_min = np.outer(v_min, v_min)
    vv_max = np.outer(v_max, v_max)

    dl_min = -1.0 / (2.0 * max(sqrt_r, 1e-8) * lam_max)
    dl_max = sqrt_r / (2.0 * lam_max)
    g_a = dl_min * vv_min + dl_max * vv_max
    g_b = dl_min * (-lam_min * vv_min) + dl_max * (-lam_max * vv_max)
    return d_sr, 0.5 * (g_a + g_a.T), 0.5 * (g_b + g_b.T)


def _infonce_loss_and_grads(
    sa: np.ndarray, sb: np.ndarray, tau: float = 0.12
) -> tuple[float, np.ndarray, np.ndarray]:
    """Symmetric CLIP-style InfoNCE loss and exact gradients wrt (sa, sb)."""
    n = sa.shape[0]
    na = np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8
    nb = np.linalg.norm(sb, axis=1, keepdims=True) + 1e-8
    ua, ub = sa / na, sb / nb

    logits = (ua @ ub.T) / tau
    l_row = logits - logits.max(axis=1, keepdims=True)
    e_row = np.exp(l_row)
    p_row = e_row / e_row.sum(axis=1, keepdims=True)
    loss_ab = -float(np.mean(np.log(np.maximum(np.diag(p_row), 1e-12))))

    l_col = logits.T - logits.T.max(axis=1, keepdims=True)
    e_col = np.exp(l_col)
    p_col = e_col / e_col.sum(axis=1, keepdims=True)
    loss_ba = -float(np.mean(np.log(np.maximum(np.diag(p_col), 1e-12))))

    eye = np.eye(n)
    d_logits = 0.5 * ((p_row - eye) + (p_col - eye).T) / (n * tau)
    d_ua = d_logits @ ub
    d_ub = d_logits.T @ ua
    d_sa = (d_ua - ua * np.sum(d_ua * ua, axis=1, keepdims=True)) / na
    d_sb = (d_ub - ub * np.sum(d_ub * ub, axis=1, keepdims=True)) / nb
    return 0.5 * (loss_ab + loss_ba), d_sa, d_sb


def _train_model(
    train: Dataset,
    method: str,
    seed: int,
    epochs: int = 320,
    batch_size: int = 128,
    lr: float = 0.01,
    rec_weight: float = 1.0,
    align_weight: float = 0.15,
    dsr_weight: float = 0.12,
    fiber_floor: float = 0.12,
    fiber_weight: float = 0.25,
) -> ConvTwoModalityModel:
    model = ConvTwoModalityModel(seed=seed)
    rng = np.random.default_rng(seed + 999)
    n_tot = train.x_vis.shape[0]
    m_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    step = 0

    for _ in range(epochs):
        perm = rng.permutation(n_tot)
        for start in range(0, n_tot, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 32:
                continue
            step += 1
            xb_vis = train.x_vis[idx]
            xb_aud = train.x_aud[idx]
            n = len(idx)

            cols, conv_act, ha_enc, sa, fa = model.encode_a(xb_vis)
            hb_enc, sb, fb = model.encode_b(xb_aud)
            za = np.concatenate([sa, fa], axis=1)
            zb = np.concatenate([sb, fb], axis=1)

            ha_dec, x_vis_hat = model.decode_a(za)
            hb_dec, x_aud_hat = model.decode_b(zb)

            diff_a = x_vis_hat - xb_vis.reshape(n, 64)
            diff_b = x_aud_hat - xb_aud
            d_x_vis_hat = rec_weight * (2.0 / diff_a.size) * diff_a
            d_x_aud_hat = rec_weight * (2.0 / diff_b.size) * diff_b

            d_sa_align = np.zeros_like(sa)
            d_sb_align = np.zeros_like(sb)
            d_fa_floor = np.zeros_like(fa)
            d_fb_floor = np.zeros_like(fb)

            if method == "cosine":
                na = np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8
                nb = np.linalg.norm(sb, axis=1, keepdims=True) + 1e-8
                ua, ub = sa / na, sb / nb
                cos_sim = np.sum(ua * ub, axis=1)
                coeff = -align_weight / n
                d_sa_align = coeff * (ub - cos_sim[:, None] * ua) / na
                d_sb_align = coeff * (ua - cos_sim[:, None] * ub) / nb
            elif method == "infonce":
                _, gsa, gsb = _infonce_loss_and_grads(sa, sb)
                d_sa_align = align_weight * gsa
                d_sb_align = align_weight * gsb
            elif method == "msa_dsr":
                _, gsa, gsb = _infonce_loss_and_grads(sa, sb)
                sa_c = sa - sa.mean(axis=0, keepdims=True)
                sb_c = sb - sb.mean(axis=0, keepdims=True)
                cov_a = (sa_c.T @ sa_c) / n
                cov_b = (sb_c.T @ sb_c) / n
                _, g_cov_a, g_cov_b = _spectral_ratio_and_grads(cov_a, cov_b)
                d_sa_dsr = (2.0 / n) * (sa_c @ g_cov_a)
                d_sb_dsr = (2.0 / n) * (sb_c @ g_cov_b)
                d_sa_align = align_weight * gsa + dsr_weight * d_sa_dsr
                d_sb_align = align_weight * gsb + dsr_weight * d_sb_dsr

                var_fa = np.var(fa, axis=0)
                var_fb = np.var(fb, axis=0)
                fa_c = fa - fa.mean(axis=0, keepdims=True)
                fb_c = fb - fb.mean(axis=0, keepdims=True)
                mask_a = (var_fa < fiber_floor).astype(np.float64)
                mask_b = (var_fb < fiber_floor).astype(np.float64)
                d_fa_floor = -fiber_weight * (2.0 / n) * fa_c * mask_a[None, :]
                d_fb_floor = -fiber_weight * (2.0 / n) * fb_c * mask_b[None, :]
            else:
                msg = f"Unknown method: {method}"
                raise ValueError(msg)

            p = model.params
            grads: dict[str, np.ndarray] = {}
            grads["Da2"] = ha_dec.T @ d_x_vis_hat
            grads["da2"] = d_x_vis_hat.sum(axis=0)
            d_ha_dec = (d_x_vis_hat @ p["Da2"].T) * (1.0 - ha_dec**2)
            grads["Da1"] = za.T @ d_ha_dec
            grads["da1"] = d_ha_dec.sum(axis=0)
            d_za = d_ha_dec @ p["Da1"].T

            grads["Db2"] = hb_dec.T @ d_x_aud_hat
            grads["db2"] = d_x_aud_hat.sum(axis=0)
            d_hb_dec = (d_x_aud_hat @ p["Db2"].T) * (1.0 - hb_dec**2)
            grads["Db1"] = zb.T @ d_hb_dec
            grads["db1"] = d_hb_dec.sum(axis=0)
            d_zb = d_hb_dec @ p["Db1"].T

            d_za[:, : model.d_shared] += d_sa_align
            d_za[:, model.d_shared :] += d_fa_floor
            d_zb[:, : model.d_shared] += d_sb_align
            d_zb[:, model.d_shared :] += d_fb_floor

            # Visual 2D-Conv Encoder backprop
            grads["Wa2"] = ha_enc.T @ d_za
            grads["ba2"] = d_za.sum(axis=0)
            d_ha_enc = (d_za @ p["Wa2"].T) * (1.0 - ha_enc**2)
            flat = conv_act.reshape(n, -1)
            grads["Wa1"] = flat.T @ d_ha_enc
            grads["ba1"] = d_ha_enc.sum(axis=0)
            d_conv_act = (d_ha_enc @ p["Wa1"].T).reshape(n, 16, model.c_conv)
            d_conv_pre = d_conv_act * (1.0 - conv_act**2)
            grads["Wc"] = np.einsum("npo,npi->oi", d_conv_pre, cols)
            grads["bc"] = d_conv_pre.sum(axis=(0, 1))

            # Acoustic Encoder backprop
            grads["Wb2"] = hb_enc.T @ d_zb
            grads["bb2"] = d_zb.sum(axis=0)
            d_hb_enc = (d_zb @ p["Wb2"].T) * (1.0 - hb_enc**2)
            grads["Wb1"] = xb_aud.T @ d_hb_enc
            grads["bb1"] = d_hb_enc.sum(axis=0)

            for k, g in grads.items():
                g_clip = np.clip(g, -5.0, 5.0)
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g_clip
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g_clip**2)
                m_hat = m_adam[k] / (1.0 - beta1**step)
                v_hat = v_adam[k] / (1.0 - beta2**step)
                p[k] -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)

    return model


def _linear_probe_r2(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray
) -> float:
    ones_tr = np.ones((x_tr.shape[0], 1))
    ones_te = np.ones((x_te.shape[0], 1))
    xt = np.concatenate([x_tr, ones_tr], axis=1)
    xe = np.concatenate([x_te, ones_te], axis=1)
    reg = 1e-4 * np.eye(xt.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xt.T @ xt + reg, xt.T @ y_tr)
    pred = xe @ w
    ss_res = float(np.sum((y_te - pred) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _retrieval_r1(sa: np.ndarray, sb: np.ndarray) -> float:
    sa_n = sa / (np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8)
    sb_n = sb / (np.linalg.norm(sb, axis=1, keepdims=True) + 1e-8)
    sim = sa_n @ sb_n.T
    return float(np.mean(np.argmax(sim, axis=1) == np.arange(sa.shape[0])))


def _evaluate(
    model: ConvTwoModalityModel, train: Dataset, test: Dataset
) -> dict[str, float]:
    _, _, _, sa_tr, fa_tr = model.encode_a(train.x_vis)
    _, sb_tr, fb_tr = model.encode_b(train.x_aud)
    _, _, _, sa_te, fa_te = model.encode_a(test.x_vis)
    _, sb_te, fb_te = model.encode_b(test.x_aud)

    sa_c = sa_te - sa_te.mean(axis=0, keepdims=True)
    sb_c = sb_te - sb_te.mean(axis=0, keepdims=True)
    cov_a = (sa_c.T @ sa_c) / len(sa_te)
    cov_b = (sb_c.T @ sb_c) / len(sb_te)
    d_sr, _, _ = _spectral_ratio_and_grads(cov_a, cov_b, eps=1e-9)

    _, _, _, sa_scaled, _ = model.encode_a(3.0 * test.x_vis)
    return {
        "shared_r2_vis": _linear_probe_r2(sa_tr, train.z_shared, sa_te, test.z_shared),
        "shared_r2_aud": _linear_probe_r2(sb_tr, train.z_shared, sb_te, test.z_shared),
        "priv_r2_vis": _linear_probe_r2(fa_tr, train.p_vis, fa_te, test.p_vis),
        "priv_r2_aud": _linear_probe_r2(fb_tr, train.p_aud, fb_te, test.p_aud),
        "test_d_sr": d_sr,
        "retrieval_r1": _retrieval_r1(sa_te, sb_te),
        "retrieval_r1_x3": _retrieval_r1(sa_scaled, sb_te),
    }


def train_tensor_alignment(device=None):
    """固定两路不同尺度映射，优化实际半群层，分别测量点误差与拉回度量距离。"""
    import torch
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators.cross_modal_semigroup import (
        CrossModalSemigroupConfig, CrossModalSemigroupLayer,
    )
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators.riemannian_msa_diagnostics import (
        PullbackMSADiagnostic,
    )

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    layer = CrossModalSemigroupLayer(CrossModalSemigroupConfig(shared_dim=4)).to(device).double()
    diagnostic = PullbackMSADiagnostic(spd_ridge=1e-10)
    points = torch.randn((64, 4), generator=torch.Generator().manual_seed(100),
                         dtype=torch.float64).to(device)
    scale = points.new_tensor([.5, 1., 1.4, 2.])
    optimizer = torch.optim.Adam(layer.parameters(), lr=.08)

    def pair(z):
        return layer(z, z * scale)

    def measure():
        with torch.no_grad():
            a, b = pair(points)
            distance = diagnostic(lambda z: pair(z)[0], lambda z: pair(z)[1], points[:2])
            return float((a - b).square().mean()), float(distance["msa_distance"])

    loss_before, msa_before = measure()
    for _ in range(16):
        optimizer.zero_grad(set_to_none=True)
        a, b = pair(points)
        loss = (a - b).square().mean()
        loss.backward()
        optimizer.step()
    loss_after, msa_after = measure()
    metrics = dict(device=str(device), loss_before=loss_before, loss_after=loss_after,
                   msa_before=msa_before, msa_after=msa_after)
    if not (loss_after < loss_before and msa_after < msa_before):
        raise AssertionError(f"张量对齐实验未改善 {metrics}")
    return metrics


def train_digit_views(device=None):
    """将真实手写数字图像的奇偶行分作两路，保留独立测试集。"""
    import torch
    from sklearn.datasets import load_digits
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators.cross_modal_semigroup import (
        CrossModalSemigroupConfig, CrossModalSemigroupLayer,
    )

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = load_digits()
    order = np.random.default_rng(2026).permutation(len(dataset.target))
    x = torch.as_tensor(dataset.images[order] / 16., device=device, dtype=torch.float32)
    labels = torch.as_tensor(dataset.target[order], device=device, dtype=torch.long)
    train, test = slice(0, 1400), slice(1400, None)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        encoders = torch.nn.ModuleList([torch.nn.Linear(32, 16) for _ in range(2)])
        fusion = CrossModalSemigroupLayer(CrossModalSemigroupConfig(shared_dim=16))
        classifier = torch.nn.Linear(32, 10)
    modules = torch.nn.ModuleList([encoders, fusion, classifier]).to(device)
    optimizer = torch.optim.Adam(modules.parameters(), lr=.025)

    def predict(index):
        views = [torch.tanh(enc(x[index, i::2, :].flatten(1))) for i, enc in enumerate(encoders)]
        return classifier(torch.cat(fusion(*views), dim=1))

    with torch.no_grad():
        initial = float(torch.nn.functional.cross_entropy(predict(test), labels[test]))
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(predict(train), labels[train]).backward()
        optimizer.step()
    with torch.no_grad():
        scores = predict(test)
        final = float(torch.nn.functional.cross_entropy(scores, labels[test]))
        accuracy = float((scores.argmax(-1) == labels[test]).float().mean())
    if not (final < initial and accuracy > .80):
        raise AssertionError("双视图手写数字实验未收敛")
    return dict(train_size=1400, test_size=len(labels[test]), test_loss_before=initial,
                test_loss_after=final, test_accuracy=accuracy)


def _evaluate_seed(method, seed, train, test):
    """每次训练有独立的随机数生成器，汇总时仍按原方法和种子顺序取值。"""
    return _evaluate(_train_model(train, method=method, seed=seed), train, test)


def main() -> int:
    """Run controlled multi-seed 2D-Conv comparison."""
    import argparse
    import multiprocessing
    import os
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor-only", action="store_true", help="仅运行真实张量对齐")
    parser.add_argument("--digits", action="store_true", help="增加离线手写数字双视图实验，需 scikit-learn")
    parser.add_argument("--workers", type=int, default=min(9, os.cpu_count() or 1),
                        help="三种方法与三组种子的并行进程上限，设为 1 可顺序执行")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers 必须为正整数")
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    def run_tensor():
        print("张量对齐", train_tensor_alignment(), flush=True)
        if args.digits:
            print("手写数字双视图", train_digit_views(), flush=True)

    if args.tensor_only:
        run_tensor()
        return 0
    train = generate_dual_modality_dataset(n_samples=640, seed=100)
    test = generate_dual_modality_dataset(n_samples=160, seed=200)
    results = {method: [] for method in ("cosine", "infonce", "msa_dsr")}
    jobs = [(method, sd) for sd in range(3) for method in results]
    if args.workers == 1:
        run_tensor()
        for method, seed in jobs:
            results[method].append(_evaluate_seed(method, seed, train, test))
    else:
        # 子进程仅使用 NumPy。主进程同时加载张量库，在支持时使用 CUDA。
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = [(method, pool.submit(_evaluate_seed, method, seed, train, test))
                       for method, seed in jobs]
            run_tensor()
            for method, future in pending:
                results[method].append(future.result())

    keys = [
        "shared_r2_vis",
        "shared_r2_aud",
        "priv_r2_vis",
        "priv_r2_aud",
        "test_d_sr",
        "retrieval_r1",
        "retrieval_r1_x3",
    ]
    print(
        "Metric          | Cosine (mean±std) | InfoNCE (mean±std) "
        "| InfoNCE+MSA+Fiber"
    )
    print("-" * 80)
    for k in keys:
        c = np.array([r[k] for r in results["cosine"]])
        inf = np.array([r[k] for r in results["infonce"]])
        m = np.array([r[k] for r in results["msa_dsr"]])
        print(
            f"{k:15s} | {c.mean():6.3f} ± {c.std():5.3f}    "
            f"| {inf.mean():6.3f} ± {inf.std():5.3f}     "
            f"| {m.mean():6.3f} ± {m.std():5.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
