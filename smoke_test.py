"""
Clean-room smoke test for the Hybrid MoA Vision-Language Operator Suite.

Runs on CPU with numpy alone; the torch / Triton-simulator sections are skipped
automatically when torch is missing. No GPU and no Triton install required.

Checks, in order:

  1. the package imports cleanly without sys.path side effects and all 51 operator
     modules load under their canonical names
  2. numpy analytical kernels
       - branch RMSNorm forward/backward (+ finite-difference gradient check)
       - cross-modal anchor co-attention (bidirectional, zero distance decay)
       - cross-modal VL Hadamard-bilinear gated fusion (+ gradient check)
       - per-head Mixture-of-Attention mask (sink+window / dilated / full causal)
       - sparse top-k router
  3. torch nn.Module operators run forward + backward
       (CrossModalVisionLanguageFusionSubOp, HeterogeneousProposerOp,
        CrossProposalAggregatorOp in both modes, MixtureOfAttentionOp,
        two domain operators)
  4. Triton tile simulators reproduce the analytical references

Usage:
    python smoke_test.py            # run every check whose deps are available
    python smoke_test.py --quick    # imports + numpy kernels only

Exit code 0 = all available checks passed, 1 = at least one failed.
"""

from __future__ import annotations

import importlib
import math
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

PKG = "hybrid_moa_vl_operator_suite"
WPDU_MODULES = (
    "schrodinger_wpdu_operators.schrodinger_wpdu_operators",
    "schrodinger_wpdu_operators.hybrid_interleaved_operator",
    "schrodinger_wpdu_operators.compositional_synergy_operator",
    "schrodinger_wpdu_operators.snn_lnn_hybrid_operator",
    "schrodinger_wpdu_operators.riemannian_msa_diagnostics",
    "schrodinger_wpdu_operators.cross_modal_semigroup",
)
SUBMODULES = [
    *WPDU_MODULES,
    "moa_operators.moa_operators",
    "moa_triton_kernels.moa_triton_kernels",
    "quantum_tidal_operators.quantum_tidal_operators",
    "neuro_nonlinear_operators.neuro_nonlinear_operators",
    "local_self_modifying_operators.local_self_modifying_operators",
    "supermembrane_spacetime_operators.supermembrane_spacetime_operators",
    "spinal_cord_pathway_operators.spinal_cord_pathway_operators",
    "tulpa_neuro_operators.tulpa_neuro_operators",
    "dissociative_trauma_neuro_operators.dissociative_trauma_neuro_operators",
    "corticospinal_chaotic_operators.corticospinal_chaotic_operators",
    "baryogenesis_parity_operators.baryogenesis_parity_operators",
    "sleep_subconscious_neuro_operators.sleep_subconscious_neuro_operators",
    "vacuum_zpe_fluctuation_operators.vacuum_zpe_fluctuation_operators",
    "cpu_gpu_self_bootstrapping_operators.cpu_gpu_self_bootstrapping_operators",
    "quantum_resource_phasing_operators.quantum_resource_phasing_operators",
    "physical_wave_dynamics_operators.physical_wave_dynamics_operators",
    "high_order_pde_ode_megakernels.high_order_pde_ode_megakernels",
    "adaptive_checkpointed_adjoint_megakernels.adaptive_checkpointed_adjoint_megakernels",
    "distributed_sequence_parallel_adjoint.distributed_sequence_parallel_adjoint",
    "deepspeed_megatron_physics_plugin.deepspeed_megatron_physics_plugin",
    "llm_hierarchy_operators.llm_hierarchy_operators",
    "spin_chirality.operator",
    "nbsc_omega_operator.nbsc_omega_operator",
    "payload.payload_core",
    "payload.payload_survival",
    "payload.viral_operator",
    "payload.viral_host_operator",
    "payload.viral_ecology",
    "payload.viral_lineage",
    "payload.viral_recombination",
    "payload.viral_spatial",
    "payload.viral_channels",
]
# 全部算子模块（编排层、内置自检与审计脚本已剥离，按子包目录组织的 38 个纯算子/内核模块）
STANDALONE = list(SUBMODULES)

RESULTS: list[tuple[str, bool, str]] = []


def check(name, fn):
    try:
        detail = fn()
        RESULTS.append((name, True, detail or "ok"))
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"  FAIL  {name}  {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc(limit=2)


def _isolated_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}


def has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return False
        raise


def kernels():
    """NumpyMoAOperatorKernels from the package."""
    return importlib.import_module(f"{PKG}.moa_operators.moa_operators").NumpyMoAOperatorKernels


# --------------------------------------------------------------------------- #
# 1. imports
# --------------------------------------------------------------------------- #
def test_imports():
    pkg = importlib.import_module(PKG)
    _require(bool(pkg.__all__), "package exports nothing")
    pkg_dir = os.path.abspath(os.path.dirname(pkg.__file__))
    norm_sys_path = [os.path.abspath(p) for p in sys.path if p]
    _require(pkg_dir not in norm_sys_path, f"package polluted sys.path with {pkg_dir}")
    _require(
        hasattr(pkg, "ViralHostOperator") and hasattr(pkg, "Edge"),
        "ViralHostOperator/Edge not exported on package",
    )
    for sc_sym in (
        "SpinChiralityConfig",
        "SpinChiralityOperator",
        "RealSpinChiralityOperator",
        "fit_chiral_procrustes",
        "fit_su2_procrustes",
        "su2_exp",
        "propagator_sequence_numpy",
        "real_spin_chirality_numpy_forward",
        "LLMHierarchyConfig",
        "triton_rmsnorm_forward",
    ):
        _require(hasattr(pkg, sc_sym), f"{sc_sym} not exported on package")
    _require("main" not in pkg.__all__, "CLI entry 'main' leaked into package __all__")
    bad = []
    for name in SUBMODULES:
        try:
            importlib.import_module(f"{PKG}.{name}")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{name}: {exc}")
    for subpkg in ("payload", "spin_chirality"):
        try:
            importlib.import_module(f"{PKG}.{subpkg}")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{subpkg}: {exc}")

    for legacy in (
        "viral_operator",
        "payload_core",
        "spin_chirality_operators",
        "spin_chirality_lattice4d",
        "operator_independence_verification",
        "audit",
        "spin_chirality.ks_photon_mass",
        "spin_chirality.ks_omega",
    ):
        _require(not hasattr(pkg, legacy), f"legacy flat attribute leaked on package: {legacy}")
        try:
            importlib.import_module(f"{PKG}.{legacy}")
        except ModuleNotFoundError:
            pass
        else:
            bad.append(f"legacy flat path unexpectedly still importable: {PKG}.{legacy}")
    if bad:
        raise RuntimeError("; ".join(bad))
    return f"{len(SUBMODULES)}/{len(SUBMODULES)} modules, {len(pkg.__all__)} exports"


def _validate_self_check_result(name, result):
    if not isinstance(result, dict) or not result:
        raise ValueError(f"{name} self-check returned empty result.")
    error_keys = [
        k for k in result
        if not k.startswith("skipped") and not k.endswith("_magnitude")
    ]
    if not error_keys:
        raise ValueError(
            f"{name} self-check returned no effective error metrics (keys={sorted(result)})."
        )
    for key in error_keys:
        value = result[key]
        if isinstance(value, bool):
            raise ValueError(f"{name} metric {key} must be numeric, got bool.")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} metric {key} is not numeric: {value!r}") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"{name} metric {key} is not finite: {value!r}")


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def test_no_silent_skips():
    """检测「可选依赖或子模块缺失被静默跳过」：包形态下逐项跑关键自检入口，
    任何返回 skipped_* 的项都算失败。

    背景：spin_chirality 的 P17（3+1D 格点指标）与 P21/P22/P27/P34/P41/P43–P45
    在包形态下若子模块解析错误会静默返回 skipped_no_*。"""
    lattice4d = importlib.import_module("tests.physics_checks.spin_chirality.lattice4d")

    audit_mod = importlib.import_module("tests.physics_checks.spin_chirality.physics_audit")
    spin = importlib.import_module(f"{PKG}.spin_chirality.operator")
    skips = []
    for name in (
        "_check_index_4d",
        "_check_self_contained",
        "_check_lattice_1d",
        "_check_fock_space",
        "_check_ks_ed",
        "_check_ks_basis",
        "_check_axis_smoothness",
        "_check_strang_time_dependent",
        "_check_real_wrapper_procrustes",
    ):
        fn = getattr(audit_mod, name, None)
        if fn is None:
            skips.append(f"{name}: missing")
            continue
        r = fn()
        _validate_self_check_result(name, r)
        if isinstance(r, dict):
            for k, v in r.items():
                # 仅允许真实缺失的外部可选依赖，缺同族文件仍应失败。
                if k == "skipped_no_scipy" and not lattice4d.HAS_SCIPY:
                    continue
                if k == "skipped_no_torch" and not spin.HAS_TORCH:
                    continue
                if k == "skipped_no_triton" and not spin.HAS_TRITON:
                    continue
                if k == "skipped_no_cuda" and spin.HAS_TORCH and not spin.torch.cuda.is_available():
                    continue
                if k.startswith("skipped"):
                    skips.append(f"{name}: {k}={v}")
                elif not k.endswith("_magnitude") and not abs(float(v)) < 1e-5:
                    skips.append(f"{name}: {k}={v} 超差或非有限")
    if skips:
        raise RuntimeError("在包形态下被静默跳过或残差超标: " + "; ".join(skips))
    return "spin P17/P21/P22/P27/P34/P41/P43–P45 在包形态下真实执行（未静默跳过）"


def test_module_isolation():
    """38 个纯算子/内核模块各自单独（或整族）放进空目录也能 import（零跨族依赖）。

    payload 与 schrodinger_wpdu_operators 分别按模块族拷贝；spin_chirality/operator.py 单文件独立。
    """
    import shutil

    pkg_dir = os.path.dirname(importlib.import_module(PKG).__file__)
    bad = []
    families = [
        WPDU_MODULES,
        (
            "payload.payload_core",
            "payload.payload_survival",
            "payload.viral_operator",
            "payload.viral_host_operator",
            "payload.viral_ecology",
            "payload.viral_lineage",
            "payload.viral_recombination",
            "payload.viral_spatial",
            "payload.viral_channels",
        ),
    ]
    tested_families: set[tuple[str, ...]] = set()
    for mod_path in STANDALONE:
        subpkg, stem = mod_path.split(".", 1)
        fam = next((f for f in families if mod_path in f), (mod_path,))
        if subpkg in ("spin_chirality", "schrodinger_wpdu_operators"):
            if fam in tested_families:
                continue
            tested_families.add(fam)
            with tempfile.TemporaryDirectory() as td:
                sc_dst = os.path.join(td, subpkg)
                os.makedirs(sc_dst, exist_ok=True)
                sc_src_dir = os.path.join(pkg_dir, subpkg)
                for extra in ("__init__.py", "__main__.py", "py.typed"):
                    p_extra = os.path.join(sc_src_dir, extra)
                    if os.path.exists(p_extra):
                        shutil.copy(p_extra, sc_dst)
                for m in fam:
                    src = os.path.join(pkg_dir, *m.split(".")) + ".py"
                    if os.path.exists(src):
                        shutil.copy(src, sc_dst)
                imp_stmt = "import " + ", ".join(fam)
                r = subprocess.run(
                    [sys.executable, "-B", "-c", imp_stmt],
                    cwd=td, capture_output=True, text=True, timeout=180,
                    env=_isolated_env(),
                )
                if r.returncode != 0:
                    tail = r.stderr.strip().splitlines()[-1] if r.stderr else "fail"
                    bad.append(f"{subpkg}: {tail}")
            continue
        with tempfile.TemporaryDirectory() as td:
            for m in fam:
                src = os.path.join(pkg_dir, *m.split(".")) + ".py"
                if os.path.exists(src):
                    shutil.copy(src, td)
            r = subprocess.run(
                [sys.executable, "-B", "-c", f"import {stem}"],
                cwd=td, capture_output=True, text=True, timeout=180,
                env=_isolated_env(),
            )
            if r.returncode != 0:
                tail = r.stderr.strip().splitlines()[-1] if r.stderr else "fail"
                bad.append(f"{mod_path}: {tail}")
    if bad:
        raise RuntimeError("; ".join(bad))
    return f"{len(STANDALONE)}/{len(STANDALONE)} 模块可独立 import"


# --------------------------------------------------------------------------- #
# 2. numpy kernels
# --------------------------------------------------------------------------- #
def test_numpy_rmsnorm():
    k = kernels()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 8, 64))
    gamma = rng.standard_normal(64)

    out, inv_rms = k.branch_rmsnorm_forward(x, gamma)
    ref = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6) * gamma
    err = float(np.max(np.abs(out - ref)))
    _require(err < 1e-12, f"forward mismatch {err}")

    dx, dgamma = k.branch_rmsnorm_backward(np.ones_like(out), x, gamma, inv_rms)
    _require(dx.shape == x.shape and dgamma.shape == gamma.shape, "rmsnorm grad shape mismatch")

    eps = 1e-6
    worst = 0.0
    for idx in [(0, 3, 5), (1, 7, 63), (0, 0, 0)]:
        xp, xm = x.copy(), x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        num = (k.branch_rmsnorm_forward(xp, gamma)[0].sum()
               - k.branch_rmsnorm_forward(xm, gamma)[0].sum()) / (2 * eps)
        worst = max(worst, abs(num - float(dx[idx])) / max(1.0, abs(num)))
    _require(worst < 1e-5, f"dx gradient off by {worst:.2e}")
    return f"fwd err={err:.1e}, grad rel-err={worst:.1e}"


def test_numpy_cross_modal_anchor_co_attention():
    """双向低秩跨模态锚点共注意力：零距离衰减 + 注意力归一化。"""
    k = kernels()
    rng = np.random.default_rng(1)
    B, L, D, R = 2, 12, 32, 4
    v = rng.standard_normal((B, L, D))
    t = rng.standard_normal((B, L, D))
    anchors = rng.standard_normal((R, D))

    c_align, cache = k.cross_modal_anchor_co_attention_forward(v, t, anchors)
    _require(c_align.shape == (B, L, D), f"c_align {c_align.shape}")

    # 独立参考：pool 到 R 个锚点，再广播回每个 token
    scale = 1.0 / math.sqrt(D)
    joint = 0.5 * (v + t)
    sp = np.einsum("rd,bld->brl", anchors, joint) * scale
    ap = np.exp(sp - sp.max(-1, keepdims=True))
    ap = ap / ap.sum(-1, keepdims=True)                       # [B, R, L]
    _require(np.allclose(ap.sum(axis=-1), 1.0, atol=1e-12), "pool attention must normalise over L")
    z = np.einsum("brl,bld->brd", ap, v)                      # [B, R, D]
    sb = np.einsum("bld,brd->blr", t, z) * scale
    ab = np.exp(sb - sb.max(-1, keepdims=True))
    ab = ab / ab.sum(-1, keepdims=True)                       # [B, L, R]
    _require(np.allclose(ab.sum(axis=-1), 1.0, atol=1e-12), "broadcast attention must normalise over R")
    ref = np.einsum("blr,brd->bld", ab, z)
    err = float(np.max(np.abs(c_align - ref)))
    _require(err < 1e-12, f"anchor co-attention mismatch {err}")

    # 零距离衰减：序列两端的 token 拿到的锚点上下文分布应无系统性衰减
    head = np.linalg.norm(c_align[:, :2], axis=-1).mean()
    tail = np.linalg.norm(c_align[:, -2:], axis=-1).mean()
    _require(0.5 < head / tail < 2.0, f"距离衰减异常 head/tail={head / tail:.3f}")
    return f"err={err:.1e}, 两端上下文比 head/tail={head / tail:.3f}"


def test_numpy_vl_bilinear_fusion():
    """Hadamard-Bilinear 跨模态门控合成：公式复算 + 边界 + 反向梯度。"""
    k = kernels()
    rng = np.random.default_rng(2)
    B, L, D, R = 2, 8, 32, 4
    v = rng.standard_normal((B, L, D))
    t = rng.standard_normal((B, L, D))
    anchors = rng.standard_normal((R, D))
    c_align, _ = k.cross_modal_anchor_co_attention_forward(v, t, anchors)
    av = rng.standard_normal(D) * 0.5
    at = rng.standard_normal(D) * 0.5
    bb = rng.standard_normal(D) * 0.5
    lam = 0.35

    out, cache = k.cross_modal_vl_bilinear_fusion_forward(v, t, c_align, av, at, bb, lam)
    _require(out.shape == (B, L, D) and bool(np.isfinite(out).all()), "bilinear fusion output invalid")

    # 公式复算
    g = 1.0 / (1.0 + np.exp(-np.clip(av * v + at * t, -500, 500)))
    y_interp = g * v + (1 - g) * t
    b_num = v * t + c_align
    inv_norm = 1.0 / np.sqrt(1.0 + lam * (v ** 2 + t ** 2))
    ref = y_interp + bb * b_num * inv_norm
    err = float(np.max(np.abs(out - ref)))
    _require(err < 1e-12, f"bilinear fusion mismatch {err}")

    # 边界 1：beta=0 → 纯门控插值
    out_b0, _ = k.cross_modal_vl_bilinear_fusion_forward(v, t, c_align, av, at, np.zeros(D), lam)
    _require(float(np.max(np.abs(out_b0 - y_interp))) < 1e-12, "beta=0 时应退化为门控插值")

    # 边界 2：alpha 拉到 ±500 → 门应几乎二值化（混合区 < 1%），且仍满足闭式解
    out_v, _ = k.cross_modal_vl_bilinear_fusion_forward(
        v, t, c_align, np.full(D, 500.0), np.full(D, -500.0), bb, lam)
    g_sat = 1.0 / (1.0 + np.exp(-np.clip(500.0 * v - 500.0 * t, -500, 500)))
    mixed = float(np.mean((g_sat > 0.01) & (g_sat < 0.99)))
    _require(mixed < 0.01, f"饱和门下仍有 {mixed:.1%} 的混合区")
    expected = g_sat * v + (1 - g_sat) * t + bb * b_num * inv_norm
    err_sat = float(np.max(np.abs(out_v - expected)))
    _require(err_sat < 1e-12, f"饱和门闭式解不符 {err_sat}")

    # 反向：梯度字典 + 对 v_vis 做有限差分抽查
    grads = k.cross_modal_vl_bilinear_fusion_backward(np.ones_like(out), cache)
    _require(isinstance(grads, dict) and bool(grads), "backward returned nothing")
    dv = None
    for key in ("d_vvis", "dv_vis", "grad_v_vis"):
        if key in grads:
            dv = grads[key]
            break
    if dv is None:
        raise AssertionError(f"backward 缺少 v_vis 梯度，键：{list(grads)}")
    _require(dv.shape == v.shape, f"dv shape mismatch {dv.shape} vs {v.shape}")
    eps = 1e-6
    i = (0, 3, 7)
    vp, vm = v.copy(), v.copy()
    vp[i] += eps
    vm[i] -= eps
    num = (k.cross_modal_vl_bilinear_fusion_forward(vp, t, c_align, av, at, bb, lam)[0].sum()
           - k.cross_modal_vl_bilinear_fusion_forward(vm, t, c_align, av, at, bb, lam)[0].sum()) / (2 * eps)
    rel = abs(num - float(dv[i])) / max(1.0, abs(num))
    _require(rel < 1e-4, f"dv_vis 梯度偏差 {rel:.2e}")
    return f"fwd err={err:.1e}, 边界退化 ok, dv_vis 相对偏差={rel:.1e}"


def test_numpy_attention_mask():
    from importlib import import_module
    k = kernels()
    mask, stats = k.build_mixture_of_attention_mask(
        seq_len=32, n_heads=6, window_size=4, num_sinks=2, dilation=2)
    mask = np.asarray(mask)
    # v8 起返回 [n_heads, L, L]（不再带前导 batch 维）
    _require(mask.shape == (6, 32, 32), f"mask shape {mask.shape}")
    _require(mask.dtype == bool, f"mask dtype {mask.dtype}")
    tril = np.tril(np.ones((32, 32), dtype=bool))
    for h in range(6):
        _require(bool(np.all(mask[h] <= tril)), f"head {h} violates causality")
    dens = mask.reshape(6, -1).mean(axis=1)
    full_causal = 32 * 33 / 2 / (32 * 32)
    _require(dens.max() > full_causal - 1e-6, f"没有 full-causal 头（最大 {dens.max():.3f}）")
    _require(dens.min() < 0.2, f"没有稀疏头（最小 {dens.min():.3f}）")
    _require(len(set(np.round(dens, 6))) >= 2, "逐头掩码没有区分度")
    _require("overall_moa_density" in stats, f"stats keys {list(stats)}")
    return (f"per-head densities {[round(float(d), 3) for d in dens]} "
            f"(full-causal={full_causal:.3f}), overall={stats['overall_moa_density']:.3f}")


def test_numpy_router():
    k = kernels()
    rng = np.random.default_rng(3)
    B, N, L, D, E = 2, 4, 8, 32, 16
    x = rng.standard_normal((B, L, D))
    proposals = rng.standard_normal((B, N, L, D))
    w_rq = rng.standard_normal((D, E)) * 0.1
    w_rk = rng.standard_normal((D, E)) * 0.1

    out, aux, f_i = k.sparse_topk_router_forward(x, proposals, w_rq, w_rk, top_k=2)
    _require(out.shape == (B, L, D) and bool(np.isfinite(out).all()), "router output invalid")
    _require(np.shape(f_i) == (N,), f"load stats {np.shape(f_i)}")
    _require(math.isfinite(aux), f"router aux not finite: {aux}")
    return f"aux={aux:.4f}, 负载统计 shape={np.shape(f_i)}"


# --------------------------------------------------------------------------- #
# 3. torch operators
# --------------------------------------------------------------------------- #
def test_torch_vl_fusion():
    import torch

    mo = importlib.import_module(f"{PKG}.moa_operators.moa_operators")
    torch.manual_seed(0)
    op = mo.CrossModalVisionLanguageFusionSubOp(d_model=64, num_anchors=8)
    x = torch.randn(2, 12, 64, requires_grad=True)
    out = op(x)
    _require(out.shape == x.shape, f"VL fusion out {tuple(out.shape)}")
    _require(bool(torch.isfinite(out).all()), "VL fusion output not finite")
    out.float().pow(2).mean().backward()
    gnorm = float(x.grad.norm())
    _require(math.isfinite(gnorm) and gnorm > 0.0, "no gradient reached the input")
    n = sum(p.numel() for p in op.parameters())
    return f"[B,L,D]={tuple(out.shape)}, {n / 1e3:.1f}K params, |grad|={gnorm:.4f}"


def test_torch_moa_stack():
    import torch

    mo = importlib.import_module(f"{PKG}.moa_operators.moa_operators")
    torch.manual_seed(1)
    cfg = mo.MoAOperatorConfig(d_model=64, n_heads=4, num_proposers=4,
                               top_k_proposers=2, d_ffn=128, num_cross_modal_anchors=8)
    x = torch.randn(2, 12, cfg.d_model)
    proposals = torch.randn(2, cfg.num_proposers, 12, cfg.d_model)

    prop = mo.HeterogeneousProposerOp(cfg)
    out = prop(x)
    _require(out.shape == (2, cfg.num_proposers, 12, cfg.d_model), f"proposer out {tuple(out.shape)}")
    out.float().pow(2).mean().backward()

    attn_out, density = mo.MixtureOfAttentionOp(cfg)(x)
    _require(attn_out.shape == x.shape and bool(torch.isfinite(attn_out).all()), "MoA attn output invalid")
    _require(0.0 <= float(density) <= 1.0, f"density {density} out of range")

    for mode in ("cross_attention", "sparse_router"):
        cfg_m = mo.MoAOperatorConfig(d_model=64, n_heads=4, num_proposers=4,
                                     top_k_proposers=2, d_ffn=128,
                                     num_cross_modal_anchors=8, aggregator_mode=mode)
        synth, aux, metrics = mo.CrossProposalAggregatorOp(cfg_m)(x, proposals)
        _require(synth.shape == x.shape, f"{mode} synth {tuple(synth.shape)}")
        _require(bool(torch.isfinite(synth).all()), f"{mode} synth not finite")
        _require(isinstance(metrics, dict) and bool(metrics), f"{mode} returned no metrics")
    return f"proposer [B,N,L,D] ok, MoA density={float(density):.3f}, 2 aggregator modes ok"


def test_new_domain_ops():
    """v6/v7 新增的领域算子：睡眠/潜意识、真空零点能、Tri-ISA CPU-GPU 自举。"""
    import torch

    sl = importlib.import_module(f"{PKG}.sleep_subconscious_neuro_operators.sleep_subconscious_neuro_operators")
    vz = importlib.import_module(f"{PKG}.vacuum_zpe_fluctuation_operators.vacuum_zpe_fluctuation_operators")
    cg = importlib.import_module(f"{PKG}.cpu_gpu_self_bootstrapping_operators.cpu_gpu_self_bootstrapping_operators")
    qz = importlib.import_module(f"{PKG}.quantum_resource_phasing_operators.quantum_resource_phasing_operators")
    torch.manual_seed(6)
    x = torch.randn(2, 10, 64)
    specs = [
        ("sleep", sl.SleepSubconsciousConfig, sl.SleepSubconsciousNeuroOp,
         dict(d_model=64, n_heads=4, num_dream_anchors=8)),
        ("vacuum_zpe", vz.VacuumZPEFluctuationConfig, vz.VacuumZPEFluctuationOp,
         dict(d_model=64, n_heads=4, num_vacuum_modes=8)),
        ("cpu_gpu_bootstrap", cg.CPUGPUSelfBootstrappingConfig,
         cg.CPUGPUSelfBootstrappingOp, dict(d_model=64, n_heads=4, num_isa_anchors=8)),
        ("quantum_resource_phasing", qz.QuantumResourcePhasingConfig,
         qz.QuantumResourcePhasingOp, dict(d_model=64, n_heads=4)),
    ]
    for name, cfg_cls, op_cls, kw in specs:
        op = op_cls(cfg_cls(**kw))
        xin = x.clone().requires_grad_(True)
        out, diag = op(xin)
        _require(out.shape == x.shape and bool(torch.isfinite(out).all()), f"{name} 输出异常")
        out.float().pow(2).mean().backward()
        _require(xin.grad is not None and bool(torch.isfinite(xin.grad).all()) and float(xin.grad.norm()) > 0.0, f"{name} 无梯度")
        _require(isinstance(diag, dict) and bool(diag), f"{name} 无诊断")
        n = sum(p.numel() for p in op.parameters())
        print(f"        · {name}: {n / 1e3:.1f}K params, diag keys={sorted(diag)[:4]}")
    return "sleep + vacuum_zpe + cpu_gpu_bootstrap + quantum_resource 前向/反向/诊断 ok"

def test_upstream_dissociative_suite():
    """跑包内自带的解离/创伤验证套件（7 变量 gradcheck + 极端冲击安全性）。"""
    import contextlib
    import io

    dt = importlib.import_module("tests.physics_checks.dissociative_trauma_neuro_operators")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dt.run_dissociative_trauma_verification_suite()
    out = buf.getvalue()
    n_pass = out.count("[PASS")
    _require("FAIL" not in out, "上游验证套件出现 FAIL")
    _require(n_pass >= 7, f"只看到 {n_pass} 个 PASS（预期 ≥7）")
    _require("Bounded" in out, "缺少极端冲击有界性检查")
    return f"上游套件 {n_pass} 项 PASS，冲击输出有界"


def test_domain_ops():
    import torch

    qt = importlib.import_module(f"{PKG}.quantum_tidal_operators.quantum_tidal_operators")
    nn_mod = importlib.import_module(f"{PKG}.neuro_nonlinear_operators.neuro_nonlinear_operators")
    torch.manual_seed(4)
    x = torch.randn(2, 10, 64)
    for name, op in [
        ("quantum_tidal", qt.QuantumTidalFluctuationOp(qt.QuantumTidalConfig(d_model=64, n_heads=4))),
        ("neuro", nn_mod.NonlinearDendriticNeuroOp(nn_mod.NeuroNonlinearConfig(d_model=64, n_heads=4))),
    ]:
        out, diag = op(x)
        _require(out.shape == x.shape, f"{name} out {tuple(out.shape)}")
        _require(bool(torch.isfinite(out).all()), f"{name} output not finite")
        _require(isinstance(diag, dict) and bool(diag), f"{name} returned no diagnostics")
    return "quantum_tidal + neuro forward ok, both return (out, diagnostics)"


def test_first_principles_domain_blocks():
    """全部 12 个第一性原理重构领域算子块（连续动力学 / 量子通道 / 隐式不动点 / 主动推理）前反向与诊断检查。"""
    import torch

    pkg = importlib.import_module(PKG)
    torch.manual_seed(12)
    B, L, D = 2, 12, 32

    # 1) Wake-Sleep CLS 持续学习算子（2D 特征输入）
    ws = pkg.WakeSleepConsolidationOp(
        pkg.WakeSleepCLSConfig(
            d_in=D, d_out=D, d_neo=64, d_dg=64, n_dream_anchors=8, n_ca3_slots=8
        )
    )
    x2 = torch.randn(4, D, requires_grad=True)
    w2 = torch.randn(4, D)
    y2 = ws(x2)
    _require(y2.shape == (4, D) and bool(torch.isfinite(y2).all()), "WakeSleepConsolidationOp 输出异常")
    (y2.float() * w2).mean().backward()
    _require(x2.grad is not None and float(x2.grad.norm()) > 0.0 and bool(torch.isfinite(x2.grad).all()), "WakeSleepConsolidationOp 梯度异常")

    # 2..12) 11 个序列 [B, L, D] -> ([B, L, D], diag) 第一性原理算子块
    x = torch.randn(B, L, D)
    w = torch.randn(B, L, D)
    specs = [
        ("DelayedCorticospinalODE", pkg.DelayedCorticospinalODEConfig(d_model=D), pkg.DelayedCorticospinalChaoticODEBlock),
        ("ChiralBoltzmann", pkg.ChiralBoltzmannConfig(d_model=D), pkg.ChiralBoltzmannBaryogenesisBlock),
        ("SplitStepSchrodinger", pkg.SplitStepSchrodingerConfig(d_model=D), pkg.SplitStepSchrodingerTidalBlock),
        ("SymplecticBrane", pkg.SymplecticRelativisticBraneConfig(d_model=D), pkg.SymplecticRelativisticBraneBlock),
        ("GaussianZPE", pkg.GaussianQuantumOpticsConfig(d_model=D), pkg.GaussianQuantumOpticsZPEBlock),
        ("LindbladBloch", pkg.LindbladBlochResourceConfig(d_model=D), pkg.LindbladBlochResourceBlock),
        ("SpinalCPG_ODE", pkg.SpinalCPGReflexODEConfig(d_model=D), pkg.SpinalCPGReflexODEBlock),
        ("CorticoBistable", pkg.CorticolimbicBistableMemoryConfig(d_model=D), pkg.CorticolimbicBistableMemoryBlock),
        ("ImplicitIFT", pkg.ImplicitFixedPointRooflineConfig(d_model=D), pkg.ImplicitFixedPointRooflineBlock),
        ("DendriticFHN", pkg.TwoCompartmentDendriticFHNConfig(d_model=D), pkg.TwoCompartmentDendriticFHNBlock),
        ("ActiveInfStar", pkg.ActiveInferenceMultiAgentConfig(d_model=D), pkg.ActiveInferenceMultiAgentBlock),
    ]
    for name, cfg, cls in specs:
        op = cls(cfg)
        xin = x.clone().requires_grad_(True)
        out, diag = op(xin)
        _require(out.shape == (B, L, D) and bool(torch.isfinite(out).all()), f"{name} 输出异常")
        _require(isinstance(diag, dict) and bool(diag), f"{name} 无诊断输出")
        (out.float() * w).mean().backward()
        _require(xin.grad is not None and float(xin.grad.norm()) > 0.0 and bool(torch.isfinite(xin.grad).all()), f"{name} 梯度异常")
    return "12/12 第一性原理领域算子块前向/反向/诊断 ok"


def test_upgraded_infrastructure_modules():
    """5 个升级后的基础设施可训练 nn.Module（物理波 / 高阶 PDE / 检查点伴随 / 序列并行 / 物理插件）前反向检查。"""
    import torch

    pkg = importlib.import_module(PKG)
    torch.manual_seed(16)
    B, L, D = 2, 12, 32
    x = torch.randn(B, L, D)
    w = torch.randn(B, L, D)
    modules = [
        ("UnifiedPhysicalWave", pkg.UnifiedPhysicalWaveDynamicsModule(pkg.PhysicalWaveDynamicsConfig(d_model=D))),
        ("UnifiedHighOrderPDE", pkg.UnifiedHighOrderPhysicsMegakernelModule(d_model=D)),
        ("CheckpointedVerlet", pkg.CheckpointedAdaptiveStormerVerletModule(d_model=D)),
        ("DistSeqParallel", pkg.DistributedSequenceParallelModule(d_model=D, num_ranks=2, num_groups=2)),
        ("HybridPhysicalMoABlock", pkg.HybridPhysicalMoABlock(d_model=D)),
    ]
    for name, op in modules:
        xin = x.clone().requires_grad_(True)
        res = op(xin)
        out = res[0] if isinstance(res, tuple) else res
        _require(out.shape == (B, L, D) and bool(torch.isfinite(out).all()), f"{name} 输出异常")
        (out.float() * w).mean().backward()
        _require(xin.grad is not None and float(xin.grad.norm()) > 0.0 and bool(torch.isfinite(xin.grad).all()), f"{name} 梯度异常")
    return "5/5 升级基础设施 nn.Module 前向/反向 ok"


# --------------------------------------------------------------------------- #
# 4. triton tile simulators
# --------------------------------------------------------------------------- #
def test_triton_simulators():
    tk = importlib.import_module(f"{PKG}.moa_triton_kernels.moa_triton_kernels")
    k = kernels()
    sim = tk.TritonTileSimulator()
    rng = np.random.default_rng(7)
    B, L, D, R, N = 2, 16, 32, 4, 4

    v = rng.standard_normal((B, L, D))
    t = rng.standard_normal((B, L, D))
    c, _ = k.cross_modal_anchor_co_attention_forward(v, t, rng.standard_normal((R, D)))
    av = rng.standard_normal(D) * 0.5
    at = rng.standard_normal(D) * 0.5
    bb = rng.standard_normal(D) * 0.5
    y_sim, rep_b = sim.simulate_fused_cross_modal_vl_bilinear(v, t, c, av, at, bb)
    y_ref, _ = k.cross_modal_vl_bilinear_fusion_forward(v, t, c, av, at, bb)
    err_b = float(np.max(np.abs(y_sim - y_ref)))
    _require(math.isfinite(err_b) and err_b < 1e-10, f"VL bilinear simulator mismatch {err_b}")

    proposals = rng.standard_normal((B, N, L, D))
    gamma = rng.standard_normal(D)
    scale = rng.standard_normal((N, D))
    logits = rng.standard_normal((B, L, N))
    out_sim, rep_m = sim.simulate_persistent_norm_sparse_topk_megakernel(
        proposals, gamma, scale, logits, top_k=2)
    _require(out_sim.shape == (B, L, D) and bool(np.isfinite(out_sim).all()), "megakernel simulator output invalid")

    idx = np.argpartition(logits, -2, axis=-1)[..., -2:]
    vals = np.take_along_axis(logits, idx, axis=-1)
    w = np.exp(vals - vals.max(axis=-1, keepdims=True))
    w = w / w.sum(axis=-1, keepdims=True)
    normed = proposals / np.sqrt(np.mean(proposals ** 2, -1, keepdims=True) + 1e-6)
    normed = normed * gamma[None, None, None, :] * scale[None, :, None, :]
    ref = np.zeros((B, L, D))
    for kk in range(2):
        sel = idx[:, :, kk]
        ref += w[:, :, kk:kk + 1] * np.take_along_axis(
            np.transpose(normed, (0, 2, 1, 3)), sel[:, :, None, None], axis=2)[:, :, 0]
    err_m = float(np.max(np.abs(out_sim - ref)))
    _require(math.isfinite(err_m) and err_m < 1e-10, f"megakernel simulator mismatch {err_m}")

    for tag, rep in [("vl_bilinear", rep_b), ("megakernel", rep_m)]:
        d = getattr(rep, "max_abs_diff_vs_ref", None)
        _require(d is not None and math.isfinite(float(d)) and float(d) < 1e-10, f"{tag} self-reported diff {d}")
    bw_b = getattr(rep_b, "bandwidth_reduction_pct", None)
    return (f"bilinear err={err_b:.1e}, megakernel err={err_m:.1e}, "
            f"自报带宽节省={bw_b:.1f}%" if bw_b is not None else f"errs {err_b:.1e}/{err_m:.1e}")


def main(argv: list[str] | None = None) -> int:
    RESULTS.clear()
    args = sys.argv[1:] if argv is None else list(argv)
    quick = "--quick" in args
    torch_ok = has_torch()
    print("Hybrid MoA Vision-Language Operator Suite — smoke test")
    print(f"package: {PKG} | numpy {np.__version__}"
          + (", torch available" if torch_ok else ", torch MISSING (torch checks skipped)"))
    print("-" * 74)

    check(f"package imports ({len(SUBMODULES)} modules + package exports)", test_imports)
    check("no silent skips in optional-dependency paths", test_no_silent_skips)
    check(f"module isolation: {len(SUBMODULES)} 个独立模块单独可 import", test_module_isolation)
    check("numpy branch RMSNorm fwd/bwd + FD gradient", test_numpy_rmsnorm)
    check("numpy cross-modal anchor co-attention (zero decay)", test_numpy_cross_modal_anchor_co_attention)
    check("numpy VL Hadamard-bilinear fusion + gradient", test_numpy_vl_bilinear_fusion)
    check("numpy per-head MoA attention mask", test_numpy_attention_mask)
    check("numpy sparse top-k router", test_numpy_router)

    if not quick and torch_ok:
        check("torch CrossModalVisionLanguageFusionSubOp fwd/bwd", test_torch_vl_fusion)
        check("torch MoA stack (proposer + attention + 2 aggregators)", test_torch_moa_stack)
        check("torch new domain operators (sleep, vacuum ZPE, CPU-GPU, quantum resource)", test_new_domain_ops)
        check("torch domain operators (quantum tidal, neuro)", test_domain_ops)
        check("torch first-principles domain blocks (all 12 reshaped operators)", test_first_principles_domain_blocks)
        check("torch upgraded infrastructure nn.Module layers (5/5)", test_upgraded_infrastructure_modules)
        check("upstream dissociative verification suite", test_upstream_dissociative_suite)
        check("triton tile simulators vs references", test_triton_simulators)
    elif not quick:
        print("  SKIP  torch / simulator sections (torch not installed)")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print("-" * 74)
    print(f"{passed}/{total} checks passed")
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAILED: {name} — {detail}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
