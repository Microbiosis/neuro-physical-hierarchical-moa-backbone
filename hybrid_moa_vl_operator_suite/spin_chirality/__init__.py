# -*- coding: utf-8 -*-
"""spin_chirality —— 物理忠实的旋量手性算子（纯算子本体）。

仅包含旋量手性算子实现（`operator.py`）：可微算子（PyTorch + 可选 Triton 融合序列核）、
NumPy 参考实现、实数等变包装与 Procrustes 反演、SU(2)/四元数/Dirac/规范链接与 ABJ 记账原语。

P1–P45 物理自检与 14 个格点/QFT 扩展验证模块已剥离至
`tests/physics_checks/spin_chirality/`。
"""

from __future__ import annotations

from .operator import (
    RealSpinChiralityOperator,
    SpinChiralityConfig,
    SpinChiralityOperator,
    anomaly_axial_charge_step,
    apply_su2_spinor,
    dirac_hamiltonian,
    ff_from_eb,
    fit_chiral_procrustes,
    fit_su2_procrustes,
    gauge_link,
    gauge_links,
    larmor_unitary,
    propagator_numpy,
    propagator_sequence_numpy,
    quat_apply,
    quat_conj,
    quat_mul,
    real_spin_chirality_numpy_forward,
    sequence_numpy_forward,
    sequence_scan_numpy,
    spin_chirality_numpy_forward,
    spin_expectation_numpy,
    su2,
    su2_exp,
    su2_generator,
    su2_quat,
)

__version__ = "0.2.0"

__all__ = [
    "SpinChiralityConfig",
    "SpinChiralityOperator",
    "RealSpinChiralityOperator",
    "spin_chirality_numpy_forward",
    "real_spin_chirality_numpy_forward",
    "fit_chiral_procrustes",
    "fit_su2_procrustes",
    "su2",
    "su2_exp",
    "su2_generator",
    "su2_quat",
    "apply_su2_spinor",
    "quat_apply",
    "quat_conj",
    "quat_mul",
    "propagator_numpy",
    "propagator_sequence_numpy",
    "sequence_numpy_forward",
    "sequence_scan_numpy",
    "ff_from_eb",
    "gauge_link",
    "gauge_links",
    "anomaly_axial_charge_step",
    "dirac_hamiltonian",
    "larmor_unitary",
    "spin_expectation_numpy",
    "__version__",
]
