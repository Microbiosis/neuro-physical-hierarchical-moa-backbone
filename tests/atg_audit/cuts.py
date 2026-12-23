"""对实际前向做序列中点切分。局部数值秩只描述采样点，不等于高阶张量的 ATG 值。"""

from __future__ import annotations

import numpy as np
import torch

import hybrid_moa_vl_operator_suite as ops
from tests.audit.operator_independence_verification import (
    evaluate_all_14_domain_operators_independently,
)


# 顺序与原五维审计的 14 个出口一致。
ANALYTIC = (
    "vacuum", "parity", "brane", "tidal", "resource", "spinal", "delay",
    "memory", "fusion", "dendrite", "local", "agents", "sleep", "fixed_point",
)

# 相同文件里的旧类、新块和逐位置解析核是不同的函数。
DOMAIN = (
    ("VacuumZPEFluctuation", "VacuumZPEFluctuationOp", "GaussianQuantumOptics", "GaussianQuantumOpticsZPEBlock"),
    ("ParityBaryogenesis", "ParityBaryogenesisAsymmetryOp", "ChiralBoltzmann", "ChiralBoltzmannBaryogenesisBlock"),
    ("SupermembraneSpacetime", "SupermembraneSpacetimeOp", "SymplecticRelativisticBrane", "SymplecticRelativisticBraneBlock"),
    ("QuantumTidal", "QuantumTidalFluctuationOp", "SplitStepSchrodinger", "SplitStepSchrodingerTidalBlock"),
    ("QuantumResourcePhasing", "QuantumResourcePhasingOp", "LindbladBlochResource", "LindbladBlochResourceBlock"),
    ("SpinalCordPathway", "SpinalCordPathwayOp", "SpinalCPGReflexODE", "SpinalCPGReflexODEBlock"),
    ("CorticospinalChaotic", "CorticospinalChaoticPathwayOp", "DelayedCorticospinalODE", "DelayedCorticospinalChaoticODEBlock"),
    ("DissociativeTrauma", "DissociativeTraumaNeuroOp", "CorticolimbicBistableMemory", "CorticolimbicBistableMemoryBlock"),
    ("NeuroNonlinear", "NonlinearDendriticNeuroOp", "TwoCompartmentDendriticFHN", "TwoCompartmentDendriticFHNBlock"),
    ("TulpaNeuro", "TulpaNeuroCognitiveOp", "ActiveInferenceMultiAgent", "ActiveInferenceMultiAgentBlock"),
    ("SleepSubconscious", "SleepSubconsciousNeuroOp", None, None),
    ("CPUGPUSelfBootstrapping", "CPUGPUSelfBootstrappingOp", "ImplicitFixedPointRoofline", "ImplicitFixedPointRooflineBlock"),
)


def analytic_cuts(seed: int, length: int, width: int) -> dict:
    """改变一侧，另一侧的输出、反向作用应与逐位置因子分解相容。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1, length, width))
    k = length // 2
    g = rng.normal(size=x.shape)
    g[:, :k] = 0
    ys, gs = evaluate_all_14_domain_operators_independently(x, g, seed)
    changed = x.copy()
    changed[:, :k] *= -1
    other, _ = evaluate_all_14_domain_operators_independently(changed, g, seed)
    perm = rng.permutation(length)
    shuffled, _ = evaluate_all_14_domain_operators_independently(x[:, perm], g[:, perm], seed)
    # 两组独立的单位点扰动。保留整个输出通道向量，避免标量投影偶然抵消。
    da, db = (np.eye(length)[:, :, None] * rng.normal(size=x.shape) for _ in range(2))
    both = (x + da[:, None] + db[None, :]).reshape(length**2, length, width)
    batch = np.concatenate((x, x + da, x + db, both))
    table, _ = evaluate_all_14_domain_operators_independently(batch, np.zeros_like(batch), seed)
    i, j, t = np.indices((length, length, length))
    diagonal = (i == j) & (j == t)
    rows = {}
    for name, y, grad, alt, sh, z in zip(ANALYTIC, ys, gs, other, shuffled, table, strict=True):
        z0, za, zb, zab = np.split(z, (1, 1 + length, 1 + 2 * length))
        mixed = (zab.reshape(length, length, length, width) - zb[None]) - (za - z0)[:, None]
        rows[name] = {
            "diagonal_min_norm": float(np.linalg.norm(mixed[diagonal], axis=-1).min()),
            "off_diagonal_max": float(np.abs(mixed[~diagonal]).max()),
            "prefix_to_suffix": float(np.max(np.abs(y[:, k:] - alt[:, k:]))),
            "suffix_grad_to_prefix": float(np.max(np.abs(grad[:, :k]))),
            "permute_error": float(np.max(np.abs(sh - y[:, perm]))),
            "within_change": float(np.max(np.abs(y[:, :k] - alt[:, :k]))),
        }
    return {"output_rank": int(np.linalg.matrix_rank(np.stack(ys).reshape(len(ys), -1))),
            "rows": rows}


def modules(d: int):
    for old_config, old, new_config, new in DOMAIN:
        yield getattr(ops, old)(getattr(ops, old_config + "Config")(d_model=d))
        if new is not None:
            yield getattr(ops, new)(getattr(ops, new_config + "Config")(d_model=d))
    yield ops.LocalNonlinearSelfModifyingOp(ops.LocalSelfModConfig(
        d_model=d, num_local_groups=4, local_rank=2))
    yield ops.MixtureOfAttentionOp(ops.MoAOperatorConfig(d_model=d, n_heads=4, sliding_window_size=3))
    yield ops.CrossModalVisionLanguageFusionSubOp(d, num_anchors=4, causal=True)
    yield ops.LLMHierarchyBlock(ops.LLMHierarchyConfig(
        dim=d, n_heads=4, n_kv_heads=2, ffn_dim=2 * d, n_layers=1, use_triton=False))
    yield ops.UnifiedPhysicalWaveDynamicsModule(ops.PhysicalWaveDynamicsConfig(d_model=d))
    for op in (
        ops.SchwingerZPEWavePacketModule, ops.SymplecticDampedHarmonicModule,
        ops.ReactionDiffusionField2DModule, ops.DBIGaugeMembraneDampingModule,
        ops.UnifiedHighOrderPhysicsMegakernelModule, ops.StormerVerletSymplecticModule,
        ops.CrankNicolsonIMEX2DModule, ops.RungeKuttaMidpointZPEWaveModule,
        ops.DBIRelativisticVerletGaugeModule, ops.CheckpointedAdaptiveStormerVerletModule,
        ops.AdaptiveCrankNicolsonIMEX2DModule, ops.AdaptiveEmbeddedRK21ZPEWaveModule,
        ops.AdaptiveDBIGaugeMembraneModule, ops.DistributedSequenceParallelModule,
        ops.HybridPhysicalMoABlock,
    ):
        yield op(d_model=d)
    yield ops.WakeSleepConsolidationOp(ops.WakeSleepCLSConfig(
        d_in=d, d_out=d, d_neo=32, d_dg=32, n_dream_anchors=4, n_ca3_slots=4))


def spectrum(a: np.ndarray) -> dict:
    """两个阈值及可保留 99% 平方范数的最小截断秩，另报绝对响应量。"""
    s = np.linalg.svd(a, compute_uv=False)
    energy = np.cumsum(s**2)
    return {
        "r6": int(np.sum(s > max(1e-12, s[0] * 1e-6))),
        "r9": int(np.sum(s > max(1e-12, s[0] * 1e-9))),
        "r99": 0 if energy[-1] == 0 else int(np.searchsorted(energy, .99 * energy[-1]) + 1),
        "norm": float(np.linalg.norm(s)),
    }


def scan(module, x: torch.Tensor) -> dict:
    """用完整雅可比矩阵检查两种时间方向，用有限变化排查截断梯度。"""
    def output(t):
        out = module(t)
        return out[0] if isinstance(out, tuple) else out

    _, length, d = x.shape
    k = length // 2
    h = k * d
    with torch.no_grad():
        y = output(x)
        if y.shape != x.shape:
            raise ValueError(f"出口形状不匹配 {y.shape} 和 {x.shape}")
        a = x.clone()
        a[:, :k] *= -1
        b = x.clone()
        b[:, k:] *= -1
        fwd = (output(a)[:, k:] - y[:, k:]).abs().max().item()
        rev = (output(b)[:, :k] - y[:, :k]).abs().max().item()
    j = torch.autograd.functional.jacobian(output, x).reshape(x.numel(), x.numel()).numpy()
    return {"past": spectrum(j[h:, :h]), "future": spectrum(j[:h, h:]),
            "flip_past": fwd, "flip_future": rev}


def sequence_cuts(seed: int, length: int = 8, width: int = 8) -> dict:
    torch.manual_seed(seed)
    x = torch.randn((1, length, width), dtype=torch.float64)
    rows = {}
    for m in modules(width):
        rows[type(m).__name__] = scan(m.double().eval(), x)
    return {"seed": seed, "shape": list(x.shape), "analytic": analytic_cuts(seed, length, width),
            "modules": rows}
