"""算子独立性审计。

第一维按 STANDALONE_OPERATOR_FILES 逐项核对跨族导入、临时目录导入及适用的
自检。记录源码摘要与相对路径，区分单文件和整族导入。--check-log 仅复核隔离记录。
第二、三维在同一份样本上测量 14 路表示和输入梯度的秩、余弦及方差膨胀因子。
第四维测量独立求值时参数加 5 后的输出差，非对角零由该求值方式保证。
第五维用合成目标做四折逐路删减，并对第 14 路做零权重负对照。
以上结果不能直接推断组合架构的耦合程度或真实任务中的必要性。
"""

from __future__ import annotations

import ast
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple
import numpy as np

_AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(os.path.dirname(_AUDIT_DIR))
_SUITE_DIR = os.path.join(_ROOT_DIR, "hybrid_moa_vl_operator_suite")

# Import operator kernels from the standalone operator package (no tests live in the package)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
from hybrid_moa_vl_operator_suite.moa_operators.moa_operators import NumpyMoAOperatorKernels
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators.vacuum_zpe_fluctuation_operators import VacuumZPEAnalyticalKernels
from hybrid_moa_vl_operator_suite.baryogenesis_parity_operators.baryogenesis_parity_operators import ParityBaryogenesisAnalyticalKernels
from hybrid_moa_vl_operator_suite.supermembrane_spacetime_operators.supermembrane_spacetime_operators import SupermembraneAnalyticalKernels
from hybrid_moa_vl_operator_suite.quantum_tidal_operators.quantum_tidal_operators import QuantumTidalAnalyticalKernels
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators.quantum_resource_phasing_operators import QuantumResourcePhasingAnalyticalKernels
from hybrid_moa_vl_operator_suite.spinal_cord_pathway_operators.spinal_cord_pathway_operators import SpinalCordAnalyticalKernels
from hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators.corticospinal_chaotic_operators import CorticospinalChaoticAnalyticalKernels
from hybrid_moa_vl_operator_suite.dissociative_trauma_neuro_operators.dissociative_trauma_neuro_operators import DissociativeTraumaAnalyticalKernels
from hybrid_moa_vl_operator_suite.neuro_nonlinear_operators.neuro_nonlinear_operators import NeuroNonlinearAnalyticalKernels
from hybrid_moa_vl_operator_suite.local_self_modifying_operators.local_self_modifying_operators import LocalSelfModifyingAnalyticalKernels
from hybrid_moa_vl_operator_suite.tulpa_neuro_operators.tulpa_neuro_operators import TulpaAnalyticalKernels
from hybrid_moa_vl_operator_suite.sleep_subconscious_neuro_operators.sleep_subconscious_neuro_operators import SleepSubconsciousAnalyticalKernels
from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators.cpu_gpu_self_bootstrapping_operators import CPUGPUSelfBootstrappingAnalyticalKernels


# 子包在临时目录中整族导入。每个文件执行独立的数值检查，不能以导入代替。
_WPDU_PROBES = {
    "schrodinger_wpdu_operators": (
        "import torch; z = torch.full((1, 2, 1), 1e-3, dtype=torch.complex128); "
        "_, m = op.wave_particle_duality_loss(z); "
        "np.testing.assert_allclose(m['V2_plus_D2'].item(), 1., atol=1e-12, rtol=0)"
    ),
    "hybrid_interleaved_operator": (
        "z = np.array([[2.], [-1.]], dtype=complex); "
        "y = op.causal_born_sparse_kv_np(z, z, z, z, top_k=1); "
        "np.testing.assert_allclose(y[-1], [2. / (2. + 1e-6)])"
    ),
    "compositional_synergy_operator": (
        "k = op.stiefel_kraus_operators_np(np.stack([np.eye(2), np.eye(2)])); "
        "np.testing.assert_allclose((k.conj().transpose(0, 2, 1) @ k).sum(0), np.eye(2), atol=1e-12)"
    ),
    "snn_lnn_hybrid_operator": (
        "y = op.liquid_exact_step_np(np.ones(2), 1., 0., 0., .5); "
        "np.testing.assert_allclose(y, np.full(2, np.exp(-.5)))"
    ),
    "riemannian_msa_diagnostics": (
        "g = op.pullback_metric_from_jacobian_np(1j * np.eye(2)); "
        "np.testing.assert_allclose(g, np.eye(2))"
    ),
    "cross_modal_semigroup": (
        "s = op.InfoState(np.array([1., 0.]), dt=.25); "
        "y = op.semigroup_dissipate_np(s, gamma=.5); "
        "np.testing.assert_allclose(y.state, [np.exp(-.125), 0.], rtol=1e-12, atol=1e-12)"
    ),
}
_WPDU_FILES = tuple(f"schrodinger_wpdu_operators/{name}.py" for name in _WPDU_PROBES)


STANDALONE_OPERATOR_FILES: Tuple[str, ...] = (
    "moa_operators/moa_operators.py",
    "moa_triton_kernels/moa_triton_kernels.py",
    "vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py",
    "baryogenesis_parity_operators/baryogenesis_parity_operators.py",
    "supermembrane_spacetime_operators/supermembrane_spacetime_operators.py",
    "quantum_tidal_operators/quantum_tidal_operators.py",
    "quantum_resource_phasing_operators/quantum_resource_phasing_operators.py",
    "spinal_cord_pathway_operators/spinal_cord_pathway_operators.py",
    "corticospinal_chaotic_operators/corticospinal_chaotic_operators.py",
    "dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py",
    "neuro_nonlinear_operators/neuro_nonlinear_operators.py",
    "local_self_modifying_operators/local_self_modifying_operators.py",
    "tulpa_neuro_operators/tulpa_neuro_operators.py",
    "sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py",
    "cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py",
    "physical_wave_dynamics_operators/physical_wave_dynamics_operators.py",
    "high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py",
    "adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py",
    "distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py",
    "deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py",
    "llm_hierarchy_operators/llm_hierarchy_operators.py",
    "spin_chirality/operator.py",
    "nbsc_omega_operator/nbsc_omega_operator.py",
    "payload/payload_core.py",
    "payload/payload_survival.py",
    "payload/viral_operator.py",
    "payload/viral_host_operator.py",
    "payload/viral_ecology.py",
    "payload/viral_lineage.py",
    "payload/viral_recombination.py",
    "payload/viral_spatial.py",
    "payload/viral_channels.py",
    *_WPDU_FILES,
)

# 模块族：payload（9 件套）与 schrodinger_wpdu_operators（6 件套）各自做成内聚子包，
# 族内通过相对/同族 import 互相引用（不是跨族耦合）。
# spin_chirality 的测试与格点模块已移出本体包至 tests/physics_checks/spin_chirality/，
# 因此 spin_chirality/operator.py 现在是纯粹的单文件独立算子。
MODULE_FAMILIES: Tuple[Tuple[str, ...], ...] = (
    _WPDU_FILES,
    (
        "payload/payload_core.py",
        "payload/payload_survival.py",
        "payload/viral_operator.py",
        "payload/viral_host_operator.py",
        "payload/viral_ecology.py",
        "payload/viral_lineage.py",
        "payload/viral_recombination.py",
        "payload/viral_spatial.py",
        "payload/viral_channels.py",
    ),
)


_CHECKS_DIR = os.path.join(_ROOT_DIR, "tests", "physics_checks")

_PAYLOAD_CLI_STEMS = {
    "payload_survival",
    "viral_channels",
    "viral_ecology",
    "viral_host_operator",
    "viral_lineage",
    "viral_recombination",
    "viral_spatial",
}


def _external_check_path(rel_path: str) -> str | None:
    """Return the relocated external check module path under tests/physics_checks/."""
    if rel_path in _WPDU_FILES:
        return None
    if rel_path == "spin_chirality/operator.py":
        return os.path.join(_CHECKS_DIR, "spin_chirality", "physics_audit.py")
    if "/" not in rel_path:
        return None
    subpkg, fname = rel_path.split("/", 1)
    stem = fname[:-3]
    if subpkg == "payload":
        if stem in _PAYLOAD_CLI_STEMS:
            return os.path.join(_CHECKS_DIR, "payload", f"{stem}.py")
        return None
    candidate = os.path.join(_CHECKS_DIR, f"{stem}.py")
    return candidate if os.path.exists(candidate) else None


def _has_cli_entry(rel_path: str) -> bool:
    """该文件是否有对应的外部自检脚本（已全部从算子本体剥离至 tests/physics_checks/）。"""
    return _external_check_path(rel_path) is not None


def _supports_check(rel_path: str) -> bool:
    """对应的外部自检脚本是否接受 --check 开关。"""
    chk_path = _external_check_path(rel_path)
    if chk_path is None:
        return False
    try:
        with open(chk_path, "r", encoding="utf-8") as _fh:
            return "--check" in _fh.read()
    except OSError:
        return False


def _family_of(rel_path: str) -> Tuple[str, ...]:
    """返回该文件所属模块族（自身），不属于任何族则只含自身。"""
    for fam in MODULE_FAMILIES:
        if rel_path in fam:
            return fam
    return (rel_path,)

DOMAIN_OPERATOR_NAMES: Tuple[str, ...] = (
    "01:VacuumZPE_Fluctuation",
    "02:Parity_Baryogenesis",
    "03:Supermembrane_11D",
    "04:QuantumTidal_WKB",
    "05:QuantumResource_Phasing",
    "06:SpinalCord_Pathway",
    "07:Corticospinal_Chaos",
    "08:Dissociative_Trauma",
    "09:CrossModal_VL_Fusion",
    "10:Cortical_Dendritic_NMDA",
    "11:Synaptic_DeltaOja",
    "12:Tulpa_Persona_Agency",
    "13:Sleep_Subconscious",
    "14:CPUGPU_TriISA_Bootstrap",
)


def evaluate_all_14_domain_operators_independently(
    x: np.ndarray,
    grad_out: np.ndarray,
    seed: int = 2026,
    perturb_domain_idx: int = -1,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Executes each of the 14 domain operators completely independently on the exact
    same input tensor `x [B, L, D]` and upstream gradient `grad_out [B, L, D]`,
    returning `(outputs_list, input_gradients_list)`.  Because outputs are not
    composed, off-diagonal parameter perturbations are zero by construction.
    """
    rng = np.random.default_rng(seed)
    B, L, D = x.shape
    Dh = D // 2
    G_loc = 4
    Dg_loc = D // G_loc
    R_loc = 2
    K_ext = 4
    P_tul = 3

    bump = lambda idx, val: (val + _PERTURBATION) if perturb_domain_idx == idx else val

    outputs: List[np.ndarray] = []
    grad_inputs: List[np.ndarray] = []

    # 1. Vacuum ZPE Fluctuation Operator
    q_z = x * 0.70
    p_z = np.roll(x, 1, axis=-1) * 0.65
    bg_z = np.roll(x, -1, axis=-1) * 0.50
    y1, c1 = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_forward(
        q_z, p_z, bg_z,
        np.full((D,), bump(0, 0.45)),
        np.full((D,), 0.35),
        np.full((D,), 0.60),
        np.full((D,), 0.70),
        np.full((D,), 0.65),
    )
    g1 = VacuumZPEAnalyticalKernels.fused_vacuum_zpe_casimir_schwinger_backward(grad_out, c1)
    dx1 = 0.70 * g1["d_q"] + 0.65 * np.roll(g1["d_p"], -1, axis=-1) + 0.50 * np.roll(g1["d_bgap"], 1, axis=-1)
    outputs.append(y1)
    grad_inputs.append(dx1)

    # 2. Parity Baryogenesis Asymmetry Operator
    xb = x * 0.80
    dwb = np.roll(x, 2, axis=-1) * 0.60 + 0.25
    y2, c2 = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_forward(
        xb, dwb,
        np.full((D,), bump(1, 0.28)),
        np.full((D,), 1.05),
        np.full((D,), 0.45),
        np.full((D,), 0.65),
        np.full((D,), 0.50),
    )
    g2 = ParityBaryogenesisAnalyticalKernels.fused_parity_cp_baryogenesis_backward(grad_out, c2)
    dx2 = 0.80 * g2["d_x"] + 0.60 * np.roll(g2["d_deltaweak"], -2, axis=-1)
    outputs.append(y2)
    grad_inputs.append(dx2)

    # 3. 11D Supermembrane Spacetime Operator
    y_ext_proj = rng.standard_normal((D, K_ext)) * 0.45
    ye_bulk = x[:, :, :, None] * y_ext_proj[None, None, :, :]
    fl_b = np.roll(x, 1, axis=-1) * 0.55
    y3, c3 = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_forward(
        x, ye_bulk, fl_b,
        np.ones((K_ext,)) / math.sqrt(K_ext),
        np.linspace(0.2, 1.0, K_ext),
        np.arange(1, K_ext + 1, dtype=np.float64) * 0.5,
        np.full((D,), bump(2, 0.60)),
    )
    g3 = SupermembraneAnalyticalKernels.fused_supermembrane_dbi_warped_backward(grad_out, c3)
    dx3 = (
        g3["d_xbase"]
        + np.sum(g3["d_yextra"] * y_ext_proj[None, None, :, :], axis=-1)
        + 0.55 * np.roll(g3["d_flux"], -1, axis=-1)
    )
    outputs.append(y3)
    grad_inputs.append(dx3)

    # 4. Quantum Tidal Gravitational & WKB Operator
    amp_q = x * 0.75
    phi_q = np.roll(x, 3, axis=-1) * 0.60
    sig_r = np.sqrt(np.square(x) + 0.05)
    sig_q = sig_r * 0.35
    dv_r = np.sqrt(np.square(x) + 0.09)
    dv_q = dv_r + bump(3, 0.20)
    omega_qtf = np.exp(-math.log(1000.0) * np.arange(D, dtype=np.float64) / D)
    hw_qtf = rng.standard_normal((3, D)) * 0.08
    hp_qtf = np.zeros((3, D))
    pr_q, pi_q, c4 = QuantumTidalAnalyticalKernels.fused_quantum_tidal_wave_forward(
        amp_q, phi_q, sig_q, dv_q, omega_qtf, hw_qtf, hp_qtf
    )
    y4 = 0.50 * (pr_q + pi_q)
    g4 = QuantumTidalAnalyticalKernels.fused_quantum_tidal_wave_backward(
        0.50 * grad_out, 0.50 * grad_out, c4
    )
    dx4 = (
        0.75 * g4["d_amp"]
        + 0.60 * np.roll(g4["d_phi0"], -3, axis=-1)
        + 0.35 * g4["d_sigma"] * (x / sig_r)
        + g4["d_deltav"] * (x / dv_r)
    )
    outputs.append(y4)
    grad_inputs.append(dx4)

    # 5. Quantum Resource Phasing (Coulomb Inverse-Sqrt + DQI Reliability + Block-Encoding Gate) Operator
    a_qrp = x * 0.65
    p_qrp = np.roll(x, -4, axis=-1) * 0.70 + bump(4, 0.30)
    s_qrp = np.roll(x, 4, axis=-1) * 0.55
    u_qrp = np.roll(x, -1, axis=-1) * 0.50
    v_qrp = np.roll(x, 3, axis=-1) * 0.45
    qrp_r, qrp_i, c5 = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_forward(
        a_qrp, p_qrp, s_qrp, u_qrp, v_qrp,
        distance_delta=1e-2, failure_epsilon_max=0.05, energy_eps=1e-3,
    )
    y5 = 0.60 * qrp_r + 0.40 * qrp_i
    g5 = QuantumResourcePhasingAnalyticalKernels.fused_resource_phasing_backward(
        0.60 * grad_out, 0.40 * grad_out, c5, failure_epsilon_max=0.05
    )
    dx5 = (
        0.65 * g5["d_distance_raw"]
        + 0.70 * np.roll(g5["d_phase0"], 4, axis=-1)
        + 0.55 * np.roll(g5["d_syndrome"], -4, axis=-1)
        + 0.50 * np.roll(g5["d_gap_raw"], 1, axis=-1)
        + 0.45 * np.roll(g5["d_norm_raw"], -3, axis=-1)
    )
    outputs.append(y5)
    grad_inputs.append(dx5)

    # 6. Spinal Cord Dorsal Horn, Renshaw & CPG Operator
    xa = x * 0.65
    xc = np.roll(x, 1, axis=-1) * 0.55
    xd = np.roll(x, -2, axis=-1) * 0.45
    y6, c6 = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_forward(
        xa, xc, xd,
        np.full((D,), bump(5, 0.60)),
        np.full((Dh,), 0.45),
        np.full((D,), 0.35),
        np.full((D,), 0.25),
        np.exp(-math.log(500.0) * np.arange(Dh, dtype=np.float64) / Dh),
    )
    g6 = SpinalCordAnalyticalKernels.fused_spinal_dorsal_reflex_renshaw_backward(grad_out, c6)
    dx6 = (
        0.65 * g6["d_xabeta"]
        + 0.55 * np.roll(g6["d_xcfiber"], -1, axis=-1)
        + 0.45 * np.roll(g6["d_xdesc"], 2, axis=-1)
    )
    outputs.append(y6)
    grad_inputs.append(dx6)

    # 7. Corticospinal Chaotic Pathway & Pyragas Control Operator
    uc = x * 0.80
    vc = np.roll(x, 2, axis=-1) * 0.65
    wc = np.roll(x, -1, axis=-1) * 0.70
    y7, c7 = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_forward(
        uc, vc, wc,
        np.full((D,), bump(6, 1.35)),
        np.full((D,), 0.50),
        np.full((D,), 0.25),
        np.full((D,), 0.30),
    )
    g7 = CorticospinalChaoticAnalyticalKernels.fused_corticospinal_chaotic_manifold_backward(grad_out, c7)
    dx7 = (
        0.80 * g7["d_ucort"]
        + 0.65 * np.roll(g7["d_vbulb"], -2, axis=-1)
        + 0.70 * np.roll(g7["d_wspin"], 1, axis=-1)
    )
    outputs.append(y7)
    grad_inputs.append(dx7)

    # 8. Dissociative Trauma & Corticolimbic Shutdown Operator
    xc_t = x * 0.80
    al_t = np.roll(x, -3, axis=-1) * 0.70
    bi_t = np.roll(x, 2, axis=-1) * 0.60
    y8, c8 = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_forward(
        xc_t, al_t, bi_t,
        np.full((D,), bump(7, 0.55)),
        np.full((D,), 1.80),
        np.full((D,), 0.65),
        np.full((D,), 0.35),
    )
    g8 = DissociativeTraumaAnalyticalKernels.fused_corticolimbic_dissociative_dpdr_backward(grad_out, c8)
    dx8 = (
        0.80 * g8["d_xsens"]
        + 0.70 * np.roll(g8["d_samyg"], 3, axis=-1)
        + 0.60 * np.roll(g8["d_cvmpfc"], -2, axis=-1)
    )
    outputs.append(y8)
    grad_inputs.append(dx8)

    # 9. Cross-Modal Vision-Language Spatial-Semantic Bilinear Fusion Operator
    vv = x * 0.75
    tt = np.roll(x, 4, axis=-1) * 0.70
    ca = np.roll(x, -2, axis=-1) * 0.55
    y9, c9 = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_forward(
        vv, tt, ca,
        np.full((D,), bump(8, 0.80)),
        np.full((D,), 0.80),
        np.full((D,), 0.65),
    )
    g9 = NumpyMoAOperatorKernels.cross_modal_vl_bilinear_fusion_backward(grad_out, c9)
    dx9 = (
        0.75 * g9["d_vvis"]
        + 0.70 * np.roll(g9["d_ttxt"], -4, axis=-1)
        + 0.55 * np.roll(g9["d_calign"], 2, axis=-1)
    )
    outputs.append(y9)
    grad_inputs.append(dx9)

    # 10. Cortical Dendritic NMDA-Shunting-FHN Operator
    vn = x * 0.85
    sn = np.roll(x, -1, axis=-1) * 0.65
    gr = np.sqrt(np.square(x) + 0.04)
    gn = gr * 0.40 + 0.10
    wn = np.roll(x, 2, axis=-1) * 0.35
    y10, c10 = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_forward(
        vn, sn, gn, wn,
        np.full((D,), bump(9, 0.80)),
        np.full((D,), 1.20),
    )
    g10 = NeuroNonlinearAnalyticalKernels.fused_dendritic_nmda_shunting_fhn_backward(grad_out, c10)
    dx10 = (
        0.85 * g10["d_v"]
        + 0.65 * np.roll(g10["d_s"], 1, axis=-1)
        + 0.40 * g10["d_gshunt"] * (x / gr)
        + 0.35 * np.roll(g10["d_wadapt"], -2, axis=-1)
    )
    outputs.append(y10)
    grad_inputs.append(dx10)

    # 11. Local Self-Modifying Synaptic Fast-Weight (Delta-Oja) Operator
    yb_l = x.reshape(B, L, G_loc, Dg_loc)
    u_fixed = rng.standard_normal((G_loc, Dg_loc, R_loc)) * (Dg_loc ** -0.5)
    ub_l = np.broadcast_to(u_fixed[None, None, ...], (B, L, G_loc, Dg_loc, R_loc)).copy()
    zp_l = np.einsum("blgdr,blgd->blgr", ub_l, yb_l) * (Dg_loc ** -0.5)
    y11_4d, c11 = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_forward(
        yb_l, ub_l, zp_l,
        np.full((G_loc, R_loc), bump(10, 0.80)),
        np.full((G_loc,), 0.15),
        np.full((G_loc, Dg_loc), 0.50),
    )
    y11 = y11_4d.reshape(B, L, D)
    g11 = LocalSelfModifyingAnalyticalKernels.fused_local_self_mod_backward(
        grad_out.reshape(B, L, G_loc, Dg_loc), c11
    )
    dx11 = (
        g11["d_ybase"]
        + np.einsum("blgdr,blgr->blgd", ub_l, g11["d_zproj"]) * (Dg_loc ** -0.5)
    ).reshape(B, L, D)
    outputs.append(y11)
    grad_inputs.append(dx11)

    # 12. Tulpa Autonomous Persona Attractor & Agency Operator
    t_proj = rng.standard_normal((D, P_tul)) * 0.55
    attr_a = rng.standard_normal((D, P_tul)) * 0.35
    t_str = x[:, :, :, None] * t_proj[None, None, :, :]
    y12, c12 = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_forward(
        x, t_str, attr_a,
        np.full((P_tul,), bump(11, 0.35)),
        np.full((P_tul,), 1.20),
        np.full((P_tul,), 0.50),
        np.ones((P_tul,)) / math.sqrt(P_tul),
    )
    g12 = TulpaAnalyticalKernels.fused_tulpa_corollary_agency_dialogue_backward(grad_out, c12)
    dx12 = g12["d_hhost"] + np.sum(g12["d_ttulpa"] * t_proj[None, None, :, :], axis=-1)
    outputs.append(y12)
    grad_inputs.append(dx12)

    # 13. Sleep Homeostasis, Glymphatic Washout & Subconscious Operator
    xw_s = x * 0.75
    mh_s = np.roll(x, -2, axis=-1) * 0.65
    zs_s = np.roll(x, 3, axis=-1) * 0.60
    y13, c13 = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_forward(
        xw_s, mh_s, zs_s,
        np.full((D,), bump(12, 0.55)),
        np.full((D,), 1.60),
        np.full((D,), 0.45),
        np.full((D,), 0.65),
        np.full((D,), 0.60),
    )
    g13 = SleepSubconsciousAnalyticalKernels.fused_sleep_shy_swr_pgo_backward(grad_out, c13)
    dx13 = (
        0.75 * g13["d_xwake"]
        + 0.65 * np.roll(g13["d_mhipp"], 2, axis=-1)
        + 0.60 * np.roll(g13["d_zsub"], -3, axis=-1)
    )
    outputs.append(y13)
    grad_inputs.append(dx13)

    # 14. Tri-ISA CPU (x86-64 / ARM64 / RISC-V) + SIMT GPU Self-Bootstrapping Operator
    x8_b = x * 0.70
    xa_b = np.roll(x, 1, axis=-1) * 0.65
    xv_b = np.roll(x, -2, axis=-1) * 0.60
    pg_b = np.roll(x, -3, axis=-1) * 0.75
    ci_b = np.roll(x, 5, axis=-1) * 0.60
    w_isa_b = np.array([
        np.full((D,), 0.25),
        np.full((D,), 0.05),
        np.full((D,), -0.15),
    ])
    y14, c14 = CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_forward(
        x8_b, xa_b, xv_b, pg_b, ci_b,
        np.full((D,), bump(13, 0.20)),
        np.full((D,), 1.50),
        np.full((D,), 1.35),
        w_isa_b,
        np.full((D,), 0.85),
        np.full((D,), 0.70),
        np.full((D,), 0.65),
    )
    g14 = CPUGPUSelfBootstrappingAnalyticalKernels.fused_cpu_gpu_bootstrap_backward(grad_out, c14)
    dx14 = (
        0.70 * g14["d_xx86"]
        + 0.65 * np.roll(g14["d_xarm"], -1, axis=-1)
        + 0.60 * np.roll(g14["d_xrv"], 2, axis=-1)
        + 0.75 * np.roll(g14["d_pgpu"], 3, axis=-1)
        + 0.60 * np.roll(g14["d_cir"], -5, axis=-1)
    )
    outputs.append(y14)
    grad_inputs.append(dx14)

    return outputs, grad_inputs


# Backward-compatible alias
evaluate_all_13_domain_operators_independently = evaluate_all_14_domain_operators_independently

_PERTURBATION = 5.0
_ISOLATION_METHODS = {
    "standalone-import", "standalone-import+self-test",
    "family-import", "family-import+self-test",
}

# 这些入口顺序打印一至多个 JSON 对象，进程正常退出不代表残差合格。
_SPIN_JSON_CHECKS = {
    "lattice1d": 6, "fock": 3, "schwinger": 2, "kogut_susskind": 1, "ks_ed": 1, "ks_basis": 1,
}


def _check_spin_output(stdout: str, expected: int = 1) -> None:
    """逐组验证残差，禁止空报告、漏组、跳过、非有限值和超差。"""
    decoder = json.JSONDecoder()
    remaining = stdout.strip()
    count = 0
    while remaining:
        group, end = decoder.raw_decode(remaining)
        remaining = remaining[end:].lstrip()
        count += 1
        if not isinstance(group, dict) or any(k.startswith("skipped") for k in group):
            raise ValueError(f"隔离自检第 {count} 组格式错误或存在跳过项")
        residuals = {k: v for k, v in group.items() if not k.endswith("_magnitude")}
        if not residuals:
            raise ValueError(f"隔离自检第 {count} 组缺少残差")
        for key, value in residuals.items():
            if type(value) not in (float, int) or not abs(value) < 1e-5:
                raise ValueError(f"隔离自检第 {count} 组的 {key} 未通过，残差为 {value!r}")
    if count != expected:
        raise ValueError(f"隔离自检应返回 {expected} 组，实际返回 {count} 组")


def _check_cli_output(stdout: str) -> None:
    """普通脚本使用显式通过标记，任何失败项都优先于此前的通过项。"""
    failure = re.search(
        r"(?im)^\s*(?:\[|\()?(?:FAIL(?:ED|URE)?|ERROR)\b|"
        r"\[(?:FAIL(?:ED|URE)?|ERROR)\b|\b0\s+passed\b|\b[1-9]\d*\s+failed\b|失败\s*[1-9]\d*\s*条",
        stdout,
    )
    passed = re.search(r"(?i)\[PASS(?:\s*<\s*[\d.e+-]+)?\]|\(PASS\)|\bALL\b.*\bPASSED\b", stdout)
    if failure or not passed:
        raise ValueError("自检含失败项或缺少明确的通过标记")
    # payload 模块还会输出统一汇总，必须逐条对得上。
    totals = re.findall(r"(?m)^判据 (\d+) 条，失败 (\d+) 条\s*$", stdout)
    if totals:
        count = len(re.findall(r"(?m)^\[PASS\] ", stdout))
        if count == 0 or totals != [(str(count), "0")]:
            raise ValueError("自检条数与逐项通过记录不一致")


def _requires_self_test(path: str) -> bool:
    """独立于日志逐路径确定计划。缺少 SciPy 时四维格点只能导入。"""
    if path in _WPDU_FILES:
        return True
    if not path.startswith("spin_chirality/"):
        return _has_cli_entry(path)
    stem = Path(path).stem
    if stem == "lattice4d":
        return find_spec("scipy") is not None
    return stem == "operator" or stem in _SPIN_JSON_CHECKS


def _suite_revision() -> str:
    """以相对路径和源码内容标识审计版本，包含当前工作区未提交的修改。"""
    root = Path(_SUITE_DIR)
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(source.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(source.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _isolated_env() -> Dict[str, str]:
    """Return a copy of the process environment without PYTHONPATH."""
    return {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}


def _review_revision(root: Path | None = None) -> str:
    """Hash review/audit scripts separately from operator sources."""
    digest = hashlib.sha256()
    if root is None:
        repo_root = Path(_ROOT_DIR)
        targets = (
            repo_root / "tests" / "audit",
            repo_root / "tests" / "production_audit",
            repo_root / "tests" / "physics_checks",
        )
        sources: List[Path] = []
        for target in targets:
            if target.exists():
                sources.extend(target.rglob("*.py"))
        for source in sorted(set(sources), key=lambda p: p.relative_to(repo_root).as_posix()):
            digest.update(source.relative_to(repo_root).as_posix().encode("utf-8") + b"\0")
            digest.update(source.read_bytes().replace(b"\r\n", b"\n") + b"\0")
        return digest.hexdigest()

    base = Path(root)
    for source in sorted(base.rglob("*.py"), key=lambda p: p.relative_to(base).as_posix()):
        digest.update(source.relative_to(base).as_posix().encode("utf-8") + b"\0")
        digest.update(source.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _cv_fold_indices(n_samples: int, n_folds: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return contiguous validation folds and their disjoint training complements."""
    if n_folds < 2 or n_samples < n_folds:
        raise ValueError("cross-validation needs at least two non-empty folds")
    folds = []
    for valid in np.array_split(np.arange(n_samples), n_folds):
        fit = np.setdiff1d(np.arange(n_samples), valid, assume_unique=True)
        folds.append((fit, valid))
    return folds


def _fold_local_design(
    x: np.ndarray,
    outputs: List[np.ndarray],
    fit: np.ndarray,
    valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build operator features using only training-fold normalization statistics."""
    x_samples = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    if x_samples.shape[0] != len(fit) + len(valid):
        raise ValueError("fold indices do not cover the sample axis")
    output_samples = [np.asarray(output, dtype=np.float64).reshape(x_samples.shape) for output in outputs]
    unit_x = x_samples / (np.linalg.norm(x_samples, axis=1, keepdims=True) + 1e-15)

    def residual(output: np.ndarray, indices: np.ndarray) -> np.ndarray:
        selected = output[indices]
        direction = unit_x[indices]
        return selected - np.sum(selected * direction, axis=1, keepdims=True) * direction

    fit_columns = []
    valid_columns = []
    for output in output_samples:
        fit_residual = residual(output, fit)
        center = float(fit_residual.mean())
        scale = float(np.linalg.norm(fit_residual - center)) + 1e-15
        fit_columns.append((fit_residual - center) / scale)
        valid_columns.append((residual(output, valid) - center) / scale)

    feature_scale = math.sqrt(len(fit) * x_samples.shape[1])
    fit_design = (np.stack(fit_columns, axis=-1) * feature_scale).reshape(
        len(fit), x_samples.shape[1], len(outputs)
    )
    valid_design = (np.stack(valid_columns, axis=-1) * feature_scale).reshape(
        len(valid), x_samples.shape[1], len(outputs)
    )
    return fit_design, valid_design


def _fold_local_score_data(
    x: np.ndarray,
    outputs: List[np.ndarray],
    weights: np.ndarray,
    noise: np.ndarray,
    fit: np.ndarray,
    valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return fold-local full-feature designs and their synthetic targets."""
    fit_design, valid_design = _fold_local_design(x, outputs, fit, valid)
    noise_array = np.asarray(noise, dtype=np.float64)
    sample_count = len(fit) + len(valid)
    if noise_array.size == sample_count * fit_design.shape[1]:
        noise_samples = noise_array.reshape(sample_count, fit_design.shape[1])
    elif noise_array.size == sample_count:
        noise_samples = noise_array.reshape(sample_count, 1)
    else:
        raise ValueError("noise sample axis does not match the fold indices")
    if noise_samples.shape[0] != len(fit) + len(valid):
        raise ValueError("noise sample axis does not match the fold indices")
    weight_array = np.asarray(weights, dtype=np.float64)
    fit_target = np.einsum("ndm,m->nd", fit_design, weight_array) + noise_samples[fit]
    valid_target = np.einsum("ndm,m->nd", valid_design, weight_array) + noise_samples[valid]
    return fit_design, fit_target, valid_design, valid_target


def _validate_isolation_log(lines, revision: str, expected: Tuple[str, ...]) -> bool:
    """核对全通过记录。路径顺序可变，重复、漏项、未知验证方式和跳过均不能通过。"""
    versions = []
    paths = []
    tested = set()
    for line in lines:
        line = line.strip()
        if line.startswith("[SOURCE SHA256] "):
            versions.append(line.removeprefix("[SOURCE SHA256] "))
        elif line.startswith("[ISOLATED "):
            path, _, method = line.removeprefix("[ISOLATED PASS] ").partition(" | ")
            if not line.startswith("[ISOLATED PASS] ") or method not in _ISOLATION_METHODS:
                raise ValueError(f"隔离检查未通过或记录格式错误 {line}")
            if method.startswith("family-import") != (len(_family_of(path)) > 1):
                raise ValueError(f"隔离方式与模块所属分组不匹配 {path}")
            paths.append(path)
            if method.endswith("+self-test"):
                tested.add(path)
    if not revision or versions != [revision]:
        raise ValueError("日志缺少唯一匹配的源码版本")
    if len(expected) != len(set(expected)) or sorted(paths) != sorted(expected):
        raise ValueError("隔离检查记录与清单不一致，检查重复路径、漏项或额外模块")
    for path in expected:
        if (path in tested) != _requires_self_test(path):
            raise ValueError(f"隔离自检标记与执行计划不一致 {path}")
    return True


def verify_isolation_archive(path: Path) -> bool:
    """只核对归档中的源码摘要、隔离路径、状态与方式，不重新运行算子。"""
    with Path(path).open(encoding="utf-8-sig") as stream:
        return _validate_isolation_log(stream, _suite_revision(), STANDALONE_OPERATOR_FILES)


def calibrate_residual_projection(module, sample):
    """用单独的无标签样本对齐残差分支与输入的均方根，只用于新模型初始化。"""
    import torch

    projection = module.out_proj
    if not isinstance(projection, torch.nn.Linear) or projection.bias is not None:
        raise ValueError("校准要求无偏置的线性残差投影")
    observed = []
    handle = projection.register_forward_hook(
        lambda _layer, _inputs, value: observed.append(value.detach().double().square().mean())
    )
    try:
        with torch.no_grad():
            module(sample)
    finally:
        handle.remove()
    if len(observed) != 1 or not torch.isfinite(observed[0]) or observed[0] <= 0:
        raise ValueError("未得到唯一非零残差投影")
    scale = (sample.detach().double().square().mean() / observed[0]).sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("校准样本须有有限且非零的能量")
    with torch.no_grad():
        projection.weight.mul_(scale)
    return float(scale)


def verify_first_principles_torch_blocks_independence(device="cpu", *, calibrate=False):
    """同一输入、同一损失方向，逐块实测表征、输入梯度和参数扰动响应。"""
    import torch
    import hybrid_moa_vl_operator_suite as ops

    def measure(rows, *common):
        flat = torch.stack(rows).detach().double().flatten(1)
        centered = flat - flat.mean(1, keepdim=True)
        if common:
            # 单独报告去除已知公共旁路后的相关性，原始指标始终保留。
            vectors = torch.stack([z.detach().double().reshape(-1) for z in common], dim=1)
            basis = torch.linalg.qr(vectors - vectors.mean(0), mode="reduced").Q
            centered = centered - (centered @ basis) @ basis.T
        normalized = torch.nn.functional.normalize(centered, dim=1)
        gram = normalized @ normalized.T
        rank = int(torch.linalg.matrix_rank(centered))
        if rank != len(rows):
            raise AssertionError(f"表征矩阵秩不足 {rank}/{len(rows)}")
        off = gram.triu(1).abs().amax()
        vif = torch.linalg.inv(gram).diag().amax()
        pair = divmod(int(gram.triu(1).abs().argmax()), len(rows))
        return {"rank": rank, "max_abs_cosine": float(off), "max_vif": float(vif),
                "closest_pair": [names[i] for i in pair]}

    device = torch.device(device)
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(2026)
        width = 32
        x = torch.randn(3, 9, width).to(device).requires_grad_()
        direction = torch.randn(x.shape).to(device)
        blocks = [
            ops.GaussianQuantumOpticsZPEBlock(ops.GaussianQuantumOpticsConfig(d_model=width)),
            ops.ChiralBoltzmannBaryogenesisBlock(ops.ChiralBoltzmannConfig(d_model=width)),
            ops.SymplecticRelativisticBraneBlock(ops.SymplecticRelativisticBraneConfig(d_model=width)),
            ops.SplitStepSchrodingerTidalBlock(ops.SplitStepSchrodingerConfig(d_model=width)),
            ops.LindbladBlochResourceBlock(ops.LindbladBlochResourceConfig(d_model=width)),
            ops.SpinalCPGReflexODEBlock(ops.SpinalCPGReflexODEConfig(d_model=width)),
            ops.DelayedCorticospinalChaoticODEBlock(ops.DelayedCorticospinalChaoticODEConfig(d_model=width)),
            ops.CorticolimbicBistableMemoryBlock(ops.CorticolimbicBistableMemoryConfig(d_model=width)),
            ops.TwoCompartmentDendriticFHNBlock(ops.TwoCompartmentDendriticFHNConfig(d_model=width)),
            ops.ActiveInferenceMultiAgentBlock(ops.ActiveInferenceMultiAgentConfig(d_model=width)),
            ops.ImplicitFixedPointRooflineBlock(ops.ImplicitFixedPointRooflineConfig(d_model=width)),
            ops.WakeSleepConsolidationOp(ops.WakeSleepCLSConfig(
                d_in=width, d_out=width, d_neo=32, d_dg=32, n_dream_anchors=4, n_ca3_slots=4)),
        ]
        names = [type(module).__name__ for module in blocks]
        scales = {}
        if calibrate:
            # 校准集独立于验证集，校准过程不读取验证余弦、梯度或 VIF。
            sample = torch.randn(8, 12, width, generator=torch.Generator().manual_seed(901)).to(device)
            for block in blocks:
                if isinstance(block, (ops.SpinalCPGReflexODEBlock, ops.ActiveInferenceMultiAgentBlock,
                                      ops.ChiralBoltzmannBaryogenesisBlock)):
                    scales[type(block).__name__] = calibrate_residual_projection(block.to(device).eval(), sample)


        def output(module):
            value = module(x.flatten(0, 1) if isinstance(module, ops.WakeSleepConsolidationOp) else x)
            value = value[0] if isinstance(value, tuple) else value
            return value.reshape_as(x)

        outputs, gradients = [], []
        for module in blocks:
            y = output(module.to(device).eval())
            outputs.append(y.detach())
            gradients.append(torch.autograd.grad(y, x, direction)[0])
        baseline = torch.stack(outputs)
        response = []
        with torch.no_grad():
            for module in blocks:
                params = [p for p in module.parameters() if p.requires_grad]
                saved = [p.clone() for p in params]
                try:
                    for param in params:
                        param.add_(torch.randn(param.shape).to(param), alpha=.01)
                    changed = torch.stack([output(other) for other in blocks])
                    response.append((changed - baseline).abs().flatten(1).amax(1))
                finally:
                    for param, original in zip(params, saved):
                        param.copy_(original)
        sensitivity = torch.stack(response, dim=1)
        # SpinalCPG 和 ActiveInference 等都包含相同的均方根归一化残差。
        # 该额外对照只定位公共项来源，不覆盖原始或仅扣除恒等映射的结果。
        rms = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        rms_grad = torch.autograd.grad(rms, x, direction)[0]
        stats = {"names": names, "calibration": scales, "forward": measure(outputs, x), "backward": measure(gradients, direction),
                 "residual_forward": measure(outputs, x, rms),
                 "residual_backward": measure(gradients, direction, rms_grad),
                 "raw_forward": measure(outputs), "raw_backward": measure(gradients),
                 "diagonal_min": float(sensitivity.diagonal().min()),
                 "off_diagonal_max": float(sensitivity.fill_diagonal_(0).max())}
        if not (stats["off_diagonal_max"] == 0 and stats["diagonal_min"] > 0):
            raise AssertionError(f"扰动响应不符合独立执行条件 {stats}")
        for key in ("forward", "backward", "raw_forward", "raw_backward", "residual_forward", "residual_backward"):
            row = stats[key]
            row["within_thresholds"] = row["max_abs_cosine"] < .85 and row["max_vif"] < 5.
        return stats


def run_five_dimensional_operator_independence_verification() -> None:
    if not __debug__:
        raise RuntimeError("该审计使用断言，请在未启用 -O 的解释器中运行")
    print("=" * 98)
    print(
        f"COMPREHENSIVE 5-DIMENSIONAL OPERATOR INDEPENDENCE VERIFICATION SUITE "
        f"({len(STANDALONE_OPERATOR_FILES)} FILES / 14 OPS)"
    )
    print("=" * 98)

    # ==========================================================================
    # DIMENSION I: Physical File & Runtime Isolation Independence
    # ==========================================================================
    print("\n[Dimension I] 跨族导入检查及单文件或整族隔离验证")
    print("-" * 98)
    revision = _suite_revision()
    records = [f"[SOURCE SHA256] {revision}"]
    print(records[0], flush=True)
    _stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    local_stems = {os.path.basename(f)[:-3] for f in STANDALONE_OPERATOR_FILES} - set(_stdlib_names)

    for rel_path in STANDALONE_OPERATOR_FILES:
        method = "family-import" if len(_family_of(rel_path)) > 1 else "standalone-import"
        fpath = os.path.join(_SUITE_DIR, rel_path)
        fname = os.path.basename(rel_path)
        with open(fpath, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fname)
        sibling_imports: List[str] = []
        _fam_stems = {os.path.basename(f)[:-3] for f in _family_of(rel_path)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _top = alias.name.split(".")[0]
                    # 族内互相引用是上游设计，不算「兄弟依赖」
                    if _top in local_stems and _top not in _fam_stems:
                        sibling_imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in local_stems:
                    if node.module.split(".")[0] not in _fam_stems:
                        sibling_imports.append(node.module)
        assert not sibling_imports, f"{rel_path} has sibling imports: {sibling_imports}"

        with tempfile.TemporaryDirectory() as iso_dir:
            stem = fname[:-3]
            if rel_path in _WPDU_FILES:
                package = "schrodinger_wpdu_operators"
                group = Path(iso_dir) / package
                group.mkdir()
                shutil.copy2(Path(_SUITE_DIR) / package / "__init__.py", group)
                for member in _WPDU_FILES:
                    shutil.copy2(Path(_SUITE_DIR) / member, group)
                probe = (
                    f"import numpy as np; import {package}.{stem} as op; "
                    + _WPDU_PROBES[stem] + "; print('[PASS]')"
                )
                result = subprocess.run(
                    [sys.executable, "-B", "-c", probe], cwd=iso_dir,
                    capture_output=True, text=True, timeout=180,
                    env=_isolated_env(),
                )
                if result.returncode:
                    raise ValueError(f"隔离自检失败 {rel_path} {result.stderr[-1000:]}")
                _check_cli_output(result.stdout)
                method += "+self-test"
            elif rel_path == "spin_chirality/operator.py":
                sc_dst = os.path.join(iso_dir, "spin_chirality")
                os.makedirs(sc_dst, exist_ok=True)
                sc_src_dir = os.path.join(_SUITE_DIR, "spin_chirality")
                for _extra in ("__init__.py", "py.typed", "operator.py"):
                    _p_extra = os.path.join(sc_src_dir, _extra)
                    if os.path.exists(_p_extra):
                        shutil.copy2(_p_extra, os.path.join(sc_dst, _extra))
                # 先在纯空隔离目录验证单文件可独立导入（无任何测试或兄弟文件），
                # 再从外部 tests/physics_checks/spin_chirality/physics_audit.py 对隔离副本执行自检。
                method += "+self-test"
                _probe = (
                    f"import os, sys; sys.path.insert(0, {iso_dir!r}); "
                    "import spin_chirality as iso_pkg, spin_chirality.operator as op; "
                    f"iso_root = os.path.abspath({iso_dir!r}); "
                    "assert os.path.abspath(iso_pkg.__file__).startswith(iso_root), iso_pkg.__file__; "
                    "assert os.path.abspath(op.__file__).startswith(iso_root), op.__file__; "
                    f"sys.path.insert(1, {_ROOT_DIR!r}); "
                    "import tests.physics_checks.spin_chirality.physics_audit as pa; "
                    "pa._bind_operator(op, iso_pkg); "
                    "assert pa.operator is op and pa._spin_pkg is iso_pkg; "
                    "assert pa.su2_exp is op.su2_exp; "
                    "assert pa.spin_chirality_numpy_forward is op.spin_chirality_numpy_forward; "
                    "r21 = pa._check_self_contained(); "
                    "r43 = pa._check_axis_smoothness(); "
                    "r44 = pa._check_strang_time_dependent(); "
                    "r45 = pa._check_real_wrapper_procrustes(); "
                    "groups = (r21, r43, r44, r45); "
                    "assert all(any(not k.endswith('_magnitude') and not k.startswith('skipped') "
                    "for k in d) and pa._audit_worst(d) < 1e-5 for d in groups), groups; "
                    "print('[PASS]')"
                )
                r_imp = subprocess.run(
                    [sys.executable, "-B", "-c", _probe],
                    cwd=iso_dir,
                    capture_output=True,
                    text=True,
                    env=_isolated_env(),
                )
                assert r_imp.returncode == 0, f"隔离检查失败 {rel_path} {r_imp.stderr}"
                _check_cli_output(r_imp.stdout)
            else:
                dst = os.path.join(iso_dir, fname)
                # 模块族（如 payload 共用 payload_core 底座）需要整族一起拷贝，
                # 否则同族文件在空目录里找不到彼此。
                for _fam_rel in _family_of(rel_path):
                    _fam_src = os.path.join(_SUITE_DIR, _fam_rel)
                    if os.path.exists(_fam_src):
                        shutil.copy2(_fam_src, os.path.join(iso_dir, os.path.basename(_fam_rel)))

                r_imp = subprocess.run(
                    [sys.executable, "-B", "-c", f"import {stem}"],
                    cwd=iso_dir,
                    capture_output=True,
                    text=True,
                    env=_isolated_env(),
                )
                assert r_imp.returncode == 0, f"Isolated import failed for {rel_path}: {r_imp.stderr}"

                if _has_cli_entry(rel_path):
                    method += "+self-test"
                    subpkg_name = rel_path.split("/", 1)[0]
                    if subpkg_name == "payload":
                        chk_mod = f"tests.physics_checks.payload.{stem}"
                        _probe = (
                            f"import sys; sys.path.insert(0, {iso_dir!r}); "
                            f"import {stem} as iso_op, payload_core as iso_core; "
                            f"sys.path.insert(1, {_ROOT_DIR!r}); "
                            f"import {chk_mod} as chk; "
                            "chk._bind_operator(iso_op, iso_core); "
                            f"sys.argv = [{chk_mod!r}, '--check']; "
                            "chk.main()"
                        )
                    else:
                        chk_mod = f"tests.physics_checks.{stem}"
                        _probe = (
                            f"import sys; sys.path.insert(0, {iso_dir!r}); "
                            f"import {stem} as iso_op; "
                            f"sys.path.insert(1, {_ROOT_DIR!r}); "
                            f"import {chk_mod} as chk; "
                            "chk._bind_operator(iso_op); "
                            "fn = getattr(chk, 'main', None); "
                            "res = fn([]) if fn is not None else "
                            "next(getattr(chk, n) for n in dir(chk) if n.startswith('run_') and 'verif' in n)(); "
                            "raise SystemExit(res if isinstance(res, int) else 0)"
                        )
                    r_run = subprocess.run(
                        [sys.executable, "-B", "-c", _probe],
                        cwd=iso_dir,
                        capture_output=True,
                        text=True,
                        env=_isolated_env(),
                    )
                    if r_run.returncode != 0:
                        raise ValueError(f"{rel_path} 自检退出码 {r_run.returncode} {r_run.stderr[-1000:]}")
                    try:
                        _check_cli_output(r_run.stdout)
                    except ValueError as exc:
                        raise ValueError(f"{rel_path} {exc}\n{r_run.stdout[-1000:]}") from exc

        records.append(f"[ISOLATED PASS] {rel_path} | {method}")
        print(records[-1], flush=True)

    _validate_isolation_log(records, _suite_revision(), STANDALONE_OPERATOR_FILES)

    # ==========================================================================
    # DIMENSION II: Forward Representation Linear Independence & VIF Orthogonality
    # ==========================================================================
    print("\n[Dimension II] Forward Representation Linear Independence, Cosine & VIF Audit (14 Ops)")
    print("-" * 98)
    rng = np.random.default_rng(2026)
    B, L, D = 8, 24, 32
    x_probe = rng.standard_normal((B, L, D)).astype(np.float64) * 0.7
    grad_probe = rng.standard_normal((B, L, D)).astype(np.float64)

    outputs, grad_inputs = evaluate_all_14_domain_operators_independently(x_probe, grad_probe)
    M = len(outputs)  # 14 domain operators

    x_flat = x_probe.reshape(-1)
    x_u = x_flat / (np.linalg.norm(x_flat) + 1e-15)
    F_nl_list = []
    for y in outputs:
        yf = y.reshape(-1)
        yf_nl = yf - np.dot(yf, x_u) * x_u
        yf_nl = yf_nl - np.mean(yf_nl)
        F_nl_list.append(yf_nl / (np.linalg.norm(yf_nl) + 1e-15))
    F_unit = np.stack(F_nl_list, axis=1)  # [N_elem, 14]

    cos_mat = np.abs(F_unit.T @ F_unit)
    off_diag_mask = ~np.eye(M, dtype=bool)
    mean_off_diag_cos = float(np.mean(cos_mat[off_diag_mask]))

    corr_mat = F_unit.T @ F_unit
    inv_corr = np.linalg.inv(corr_mat)
    vifs = np.diag(inv_corr)
    rep_rank = int(np.linalg.matrix_rank(F_unit, tol=1e-5))

    for i, name in enumerate(DOMAIN_OPERATOR_NAMES):
        max_pair_cos = float(np.max(np.delete(cos_mat[i], i)))
        assert vifs[i] < 2.0 and max_pair_cos < 0.60
        print(
            f"   Op [{name:27s}] | Max Pairwise |Cos|: {max_pair_cos:.4f} "
            f"| VIF: {vifs[i]:5.2f}  [余弦与方差膨胀因子均在阈值内]"
        )

    assert rep_rank == M
    print(
        f"   --> Joint Nonlinear Subspace Rank: {rep_rank} / {M} (Full Rank) "
        f"| Mean Off-Diag |Cos|: {mean_off_diag_cos:.4f} | Max VIF: {float(np.max(vifs)):.2f}  [PASS]"
    )

    # ==========================================================================
    # DIMENSION III: Analytical Backward Input-Gradient Subspace Independence
    # ==========================================================================
    print("\n[Dimension III] Analytical Input-Gradient Subspace Linear Independence Audit (dL_i/dX)")
    print("-" * 98)
    g_flat = grad_probe.reshape(-1)
    g_u = g_flat / (np.linalg.norm(g_flat) + 1e-15)
    G_nl_list = []
    for g_in in grad_inputs:
        gf = g_in.reshape(-1)
        gf_nl = gf - np.dot(gf, g_u) * g_u
        gf_nl = gf_nl - np.mean(gf_nl)
        G_nl_list.append(gf_nl / (np.linalg.norm(gf_nl) + 1e-15))
    G_unit = np.stack(G_nl_list, axis=1)  # [N_elem, 14]

    grad_cos_mat = np.abs(G_unit.T @ G_unit)
    mean_grad_cos = float(np.mean(grad_cos_mat[off_diag_mask]))
    max_grad_cos = float(np.max(grad_cos_mat[off_diag_mask]))
    grad_rank = int(np.linalg.matrix_rank(G_unit, tol=1e-5))
    grad_vifs = np.diag(np.linalg.inv(G_unit.T @ G_unit))

    assert grad_rank == M and max_grad_cos < 0.80 and float(np.max(grad_vifs)) < 5.0
    print(f"   输入梯度矩阵的秩 = {grad_rank} / {M}")
    print(f"   梯度绝对余弦均值 = {mean_grad_cos:.4f}，非对角最大值 = {max_grad_cos:.4f} < 0.80")
    print(f"   最大梯度方差膨胀因子 = {float(np.max(grad_vifs)):.2f} < 5.0")

    # ==========================================================================
    # DIMENSION IV: Parallel-harness parameter encapsulation.  This is not a
    # composed-architecture cross-sensitivity proof.
    # ==========================================================================
    print("\n[Dimension IV] 14x14 Parallel-Harness Parameter Encapsulation (Off-Diagonal Zero By Construction)")
    print("-" * 98)
    cross_talk_mat = np.zeros((M, M), dtype=np.float64)
    for j in range(M):
        outs_pert, _ = evaluate_all_14_domain_operators_independently(
            x_probe, grad_probe, seed=2026, perturb_domain_idx=j
        )
        for i in range(M):
            cross_talk_mat[i, j] = float(np.max(np.abs(outputs[i] - outs_pert[i])))

    diag_response = np.diag(cross_talk_mat)
    max_off_diag_leakage = float(np.max(cross_talk_mat[off_diag_mask]))
    min_response = float(np.min(diag_response))

    print(f"   参数扰动 {_PERTURBATION:+g} 后，各路最大绝对输出差的最小值 = {min_response:.4e}")
    print(f"   独立求值时非对角最大绝对输出差 = {max_off_diag_leakage:.2e}")
    assert np.isfinite(cross_talk_mat).all() and min_response > 1e-3 and max_off_diag_leakage == 0.0

    # ==========================================================================
    # DIMENSION V: 合成目标的四折特征恢复试验
    # ==========================================================================
    print("\n[Dimension V] 合成目标的四折特征恢复试验（逐路删除）")
    print("-" * 98)
    N_cv = B * L
    true_w = np.ones((M,), dtype=np.float64) / math.sqrt(M)
    noise = rng.standard_normal((N_cv, D)) * 0.02
    folds = _cv_fold_indices(N_cv, 4)

    def cv_r2(columns: List[int], weights: np.ndarray) -> float:
        r2s: List[float] = []
        for fit, valid in folds:
            fit_design, fit_target, valid_design, valid_target = _fold_local_score_data(
                x_probe, outputs, weights, noise, fit, valid
            )
            X_tr = fit_design[:, :, columns].reshape(-1, len(columns))
            Y_tr = fit_target.reshape(-1, 1)
            X_va = valid_design[:, :, columns].reshape(-1, len(columns))
            Y_va = valid_target.reshape(-1, 1)
            w_hat = np.linalg.solve(X_tr.T @ X_tr + 1e-4 * np.eye(X_tr.shape[-1]), X_tr.T @ Y_tr)
            pred = X_va @ w_hat
            r2s.append(1.0 - float(np.sum((Y_va - pred) ** 2) / np.sum((Y_va - np.mean(Y_va)) ** 2)))
        return float(np.mean(r2s))

    r2_full = cv_r2(list(range(M)), true_w)
    print(f"   合成目标的完整模型四折 R2 = {r2_full:.8f}")
    for i, name in enumerate(DOMAIN_OPERATOR_NAMES):
        keep_cols = [k for k in range(M) if k != i]
        r2_looo = cv_r2(keep_cols, true_w)
        delta_r2 = r2_full - r2_looo
        print(
            f"   删除 [{name:27s}] | R2={r2_looo:.8f} "
            f"| Delta R2 = {delta_r2:+.8f}"
        )
        assert delta_r2 > 0.020

    # 仅改变合成标签第 14 路的权重，保留原始噪声、特征、其余权重和分折。
    control_w = true_w.copy()
    control_w[-1] = 0.0
    control_full = cv_r2(list(range(M)), control_w)
    control_reduced = cv_r2(list(range(M - 1)), control_w)
    control_drop = control_full - control_reduced
    print(f"   负对照（第 14 路权重为零）R2={control_full:.8f} | 删除后 R2={control_reduced:.8f} "
          f"| Delta R2 = {control_drop:+.8e}")
    assert abs(control_drop) < 1e-3

    print("=" * 98)
    if _suite_revision() != revision:
        raise RuntimeError("运行期间源码发生变化，需重新审计")
    print("五维审计判据通过。合成目标的分数仅适用于本次特征恢复试验。")
    print("=" * 98)



__all__ = [
    _k
    for _k, _v in list(globals().items())
    if not _k.startswith("_")
    and (
        getattr(_v, "__module__", None) == __name__
        or "triton" in str(type(_v)).lower()
    )
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--torch-blocks", action="store_true", help="单独检查 12 个真实张量模块")
    modes.add_argument("--check-log", type=Path, help="仅核对隔离归档与当前源码和清单的一致性")
    parser.add_argument("--calibrate", action="store_true", help="以独立样本校准三个归一化残差块的初始投影")
    parser.add_argument("--strict-correlation", action="store_true", help="按仅去除恒等分量的余弦和 VIF 验收")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="张量模块审计设备")
    args = parser.parse_args()
    if (args.strict_correlation or args.calibrate) and not args.torch_blocks:
        parser.error("校准和相关性验收需配合 --torch-blocks")
    if args.torch_blocks:
        import json
        result = verify_first_principles_torch_blocks_independence(device=args.device, calibrate=args.calibrate)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        if args.strict_correlation and not all(result[key]["within_thresholds"] for key in ("forward", "backward")):
            raise SystemExit("张量块相关性未通过，要求最大绝对余弦 < 0.85 且最大 VIF < 5")
    elif args.check_log is None:
        run_five_dimensional_operator_independence_verification()
    else:
        try:
            verify_isolation_archive(args.check_log)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"隔离记录与当前源码一致，共 {len(STANDALONE_OPERATOR_FILES)} 项")

# Explicit Dim II-V coverage boundary registry (audit item #20):
# Dim I covers all 38+ isolated modules; Dim II-V analytical orthogonality currently
# benchmarks the 14 legacy analytical operators while tracking newer operator families below.
DIM_2_TO_5_UNCOVERED_FAMILIES = (
    "schrodinger_wpdu_operators",
    "nbsc_omega_operator",
    "spin_chirality",
    "payload",
)
