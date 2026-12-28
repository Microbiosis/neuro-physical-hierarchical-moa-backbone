# Neuro-Physical Hierarchical MoA Backbone

**Hybrid MoA Vision-Language & Tri-ISA Self-Bootstrapping Operator Suite** 提供 **38 个**纯算子与基础设施模块，覆盖物理、神经动力学、计算机体系结构、数值计算与分布式训练。

- **本体与测试彻底分离**：`hybrid_moa_vl_operator_suite/` 仅包含纯算子实现（**25 个纯算子子包、64 个 `.py`、52,567 行、166 个 `@triton.jit` 定义**），包内**零**内置自检函数、基准脚本、`__main__` 入口或审计模块。全部单元测试、ATG 回归、P1–P45 物理自检（含 14 个格点/QFT 扩展模块）、22 个单算子验证/基准套件、7 个 `payload` CLI 校验与五维独立性审计均独立存放在 `tests/` 下。
- **跨族零耦合与无编排层**：23 个模块支持单文件隔离导入（含 `spin_chirality/operator.py`），15 个模块随 `payload/`（9）或 `schrodinger_wpdu_operators/`（6）整族导入；无强制统一编排层。
- **对外契约统一、内部数学保持差异化**：对外统一形状/dtype/有限值校验、上下文快照与审计清单，内部严格保留各算子各自方程与状态语义。
- **零可选依赖可导入**：全部 38 个模块均可在无 `torch` / `triton` / `scipy` 环境下干净导入（启用 PyTorch 时导出 **455** 个公开符号，屏蔽可选依赖时导出 **401** 个；`torch` 缺失时，实例化模块会明确抛出 `ImportError`）。

核心领域模块提供四层结构（`dataclass` 配置、确定性 NumPy 解析核、`torch.nn.Module` 算子与融合 `autograd.Function` / `@triton.jit` 实现），包含 **12 个第一性原理非 Transformer 物理/神经动力学块**与 **5 个升级可训练 PDE/分布式基础设施 `nn.Module` 层**。完整文档见[算子清单](docs/OPERATOR_MAP.md)、[ATG 审计报告](docs/ATG_AUDIT.md)、[验证矩阵](docs/VERIFICATION_MATRIX.md)、[算子问题与复验记录](docs/OPERATOR_ISSUES.md)、[生产审查报告](docs/PRODUCTION_REVIEW.md)与[WPDU 完备性审查](docs/WPDU_COMPLETENESS.md)。

---

## 目录结构

```text
.
├── LICENSE / NOTICE                          Apache-2.0 与来源说明
├── README.md                                 本文件
├── smoke_test.py                             净室冒烟测试（16/16）
├── hybrid_moa_vl_operator_suite/             纯算子包（25 个子包，64 个 .py，52,567 行）
│   ├── __init__.py                           递归子包动态初始化（零硬编码表 → 455 导出）
│   ├── README.md                             算子包层级与模块映射文档
│   ├── cpu_gpu_self_bootstrapping_operators/ Tri-ISA 自举 + 隐式不动点 IFT/Roofline（2,923 行）
│   ├── quantum_resource_phasing_operators/   量子资源相位 + Lindblad-Bloch CPTP（1,602 行）
│   ├── sleep_subconscious_neuro_operators/   睡眠/潜意识 + Wake-Sleep CLS（2,065 行）
│   ├── moa_operators/                        系统级 MoA + 块稀疏 FlashAttention + VL 融合（2,081 行）
│   ├── moa_triton_kernels/                   Triton 融合核 + 逐 tile SRAM 模拟器（683 行）
│   ├── vacuum_zpe_fluctuation_operators/     真空零点能 + 高斯量子光学 Sp(2,R)（2,075 行）
│   ├── llm_hierarchy_operators/              LLM 六算子 × 六空间 + 13 个 Triton 核（2,333 行）
│   ├── spin_chirality/                       自旋手性纯算子本体（operator.py 1,479 行 + __init__.py + py.typed）
│   ├── payload/                              载荷算子族（9 个纯实现模块，基于 payload_core）
│   ├── schrodinger_wpdu_operators/           薛定谔波粒对偶算子族（6 个纯实现模块）
│   └── ... 其余 15 个单算子子包（共 25 个纯算子子包）
├── tests/                                    全部测试、物理校验与独立性审计
│   ├── __init__.py                           包标记（避免被环境中 site-packages/tests 遮蔽）
│   ├── audit/                                五维独立性审计（operator_independence_verification.py）
│   ├── atg_audit/                            ATG 算术张量几何审计工具与 61 项回归测试
│   ├── physics_checks/                       从算子本体剥离的全部验证/基准/CLI 套件
│   │   ├── spin_chirality/                   P1–P45 physics_audit.py、__main__.py 与 14 个格点/QFT 模块
│   │   ├── payload/                          _check_utils.py 与 7 个 --check CLI 脚本
│   │   └── <operator_stem>.py                22 个单算子验证、审计与基准套件
│   ├── plugin_acceptance/                    双进程 Gloo ZeRO-3、序列并行与 NBSC-Ω 验收
│   ├── production_audit/                     生产审查复验脚本与清单校验
│   └── test_*.py / check_*.py / exp_*.py     pytest 回归、表复算、覆盖校验与消融实验
├── formal/                                   Lean 4 形式化审计与校验脚本（verify_operator_goals.py 等）
├── docs/                                     文档、审计报告、隔离日志与 docs/assets/ 架构蓝图
├── viz/                                      GPU 启动检查与可视化辅助脚本
└── archive/                                  历史参考脚本
```

---

## 安装与依赖

| 层级 | 依赖 |
|---|---|
| NumPy 解析核与 tile 模拟器 | 仅需 `numpy` |
| PyTorch 算子层（CPU / CUDA） | `torch`（CPU 即可运行） |
| Triton 融合内核 | `triton` + CUDA GPU（可选；CPU 验证由模拟器覆盖） |
| 3+1D 格点指标检查（`tests/physics_checks/spin_chirality/lattice4d.py`） | `scipy`（可选） |

---

## 快速开始

### 1. 导入纯算子包（严格子包路径，无旧扁平别名）

```python
import torch
from hybrid_moa_vl_operator_suite import (
    MoAOperatorConfig,
    NumpyMoAOperatorKernels,
    SleepSubconsciousConfig,
    SleepSubconsciousNeuroOp,
    VacuumZPEFluctuationConfig,
    VacuumZPEFluctuationOp,
    ViralHostOperator,
)
from hybrid_moa_vl_operator_suite.moa_operators import (
    CrossModalVisionLanguageFusionSubOp,
    HeterogeneousProposerOp,
)
from hybrid_moa_vl_operator_suite.payload.payload_core import Edge
from hybrid_moa_vl_operator_suite.spin_chirality import (
    RealSpinChiralityOperator,
    SpinChiralityOperator,
)

# 跨模态图文融合：x [B, L, D] -> fused [B, L, D]
fusion = CrossModalVisionLanguageFusionSubOp(d_model=256, num_anchors=16)
y = fusion(torch.randn(2, 64, 256))

# 系统级 MoA：异构 proposer -> [B, N, L, D]
cfg = MoAOperatorConfig(d_model=256, num_proposers=8, top_k_proposers=3)
proposals = HeterogeneousProposerOp(cfg)(torch.randn(2, 64, 256))

# 纯 NumPy 参考路径（无需 torch）
k = NumpyMoAOperatorKernels()
c_align, cache = k.cross_modal_anchor_co_attention_forward(v_vis, t_txt, anchors)
out, cache = k.cross_modal_vl_bilinear_fusion_forward(
    v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin, lam_norm=0.35
)
```

> 所有模块均使用 `if __package__:` 选择导入模式（不使用 `try/except ImportError` 吞掉符号缺失），缺失符号时会直接抛出真实模块与符号名。

### 2. 运行测试、物理自检与独立性审计

```bash
# 净室冒烟测试（16/16；--quick 仅测导入与 NumPy 核）
python -B smoke_test.py
python -B smoke_test.py --quick

# 运行剥离后的单算子验证/基准套件（示例）
python -B tests/physics_checks/moa_operators.py
python -B tests/physics_checks/llm_hierarchy_operators.py --quick
python -B tests/physics_checks/quantum_resource_phasing_operators.py
python -B tests/physics_checks/payload/viral_host_operator.py --check

# 运行 spin_chirality P1–P45 完整物理自检（严格模式禁止跳过）
python -B -m tests.physics_checks.spin_chirality --require-full

# 运行五维独立性审计 / 仅复核当前源码隔离日志
python -B tests/audit/operator_independence_verification.py
python -B tests/audit/operator_independence_verification.py --check-log docs/operator_independence_2026-12-23.log

# 专项回归与补充校验
python -B -m pytest -p no:cacheprovider -q tests/atg_audit/test_atg_regressions.py
python -B -m pytest -p no:cacheprovider -q tests/test_operator_audit.py tests/test_operator_gradients.py tests/test_quantum_resource_phasing_verification.py
python -B -m pytest -p no:cacheprovider -q tests/test_spin_chirality_cli.py
python -B tests/check_operator_coverage.py --archive docs/operator_independence_2026-12-23.log
python -B tests/check_wpdu_completeness.py --device cpu
python -B tests/production_audit/inventory.py --minimal
```

---

## 全部 38 个纯算子模块

| 模块路径 | 核心内容与第一性原理块 | 行数 |
|---|---|---:|
| `cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py` | Tri-ISA CPU + SIMT GPU 自举 + **`ImplicitFixedPointRooflineBlock`**（SRAM Newton-Raphson 隐式不动点 + $O(1)$ 精确 IFT 伴随 + 实时 Roofline 调度） | 2,923 |
| `quantum_resource_phasing_operators/quantum_resource_phasing_operators.py` | 量子资源相位 + **`LindbladBlochResourceBlock`**（精确 Strang 分裂 CPTP GKSL 通道：$SU(2)$ Rodrigues + GADC + PDC） | 1,602 |
| `sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py` | Borbély/SHY/类淋巴/SWR-PGO + **`WakeSleepConsolidationOp`**（CA3 快记忆 + 生成式梦境回放 CLS 持续学习；含 `dream_gen.forward()`） | 2,065 |
| `moa_operators/moa_operators.py` | 系统级 MoA：异构 proposer / **块稀疏 FlashAttention Triton 核** / 聚合 + 跨模态图文融合；支持可选 `max_cache_len` 硬上限 | 2,081 |
| `corticospinal_chaotic_operators/corticospinal_chaotic_operators.py` | 皮质-脊髓混沌通路 + **`DelayedCorticospinalChaoticODEBlock`**（连续环缓冲分数时滞 Pyragas DDE + 3D 历史窗口续算与隔室形状校验） | 2,362 |
| `spinal_cord_pathway_operators/spinal_cord_pathway_operators.py` | 脊髓节段通路 + **`SpinalCPGReflexODEBlock`**（5 态 Matsuoka 半中枢 CPG + Ia 交互抑制 + Renshaw + 背角 PAD ETD2-RK ODE） | 1,734 |
| `vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py` | 真空零点能下限/Casimir/Schwinger + **`GaussianQuantumOpticsZPEBlock`**（$Sp(2,\mathbb{R})$ 辛压缩协方差演化与不确定性下界） | 2,075 |
| `baryogenesis_parity_operators/baryogenesis_parity_operators.py` | 宇称不守恒/CKM + **`ChiralBoltzmannBaryogenesisBlock`**（Sakharov 三条件手性 Boltzmann 输运 + 7 元组离散步钟续算） | 2,168 |
| `supermembrane_spacetime_operators/supermembrane_spacetime_operators.py` | 11 维超膜 DBI/RSKK + **`SymplecticRelativisticBraneBlock`**（相对论 DBI 膜辛 Störmer-Verlet 场演化） | 1,844 |
| `quantum_tidal_operators/quantum_tidal_operators.py` | WKB 隧穿/Schwarzschild 潮汐 + **`SplitStepSchrodingerTidalBlock`**（1+1D 含时 Schrödinger 二阶 Strang 幺正分裂步谱演化） | 1,825 |
| `neuro_nonlinear_operators/neuro_nonlinear_operators.py` | 树突 NMDA/FHN + **`TwoCompartmentDendriticFHNBlock`**（L 稳定 Verwer ROS2-W 双隔室树突 + NMDA $\text{Mg}^{2+}$ 解阻 + 分流抑制 + SRAM STP） | 1,638 |
| `local_self_modifying_operators/local_self_modifying_operators.py` | Delta-Oja 在线可塑性 + persistent SRAM 单次 launch 前反向（$\lambda_{\text{oja}}\ge 0$ 投影保护，已消除 4D 物化 OOM） | 1,928 |
| `tulpa_neuro_operators/tulpa_neuro_operators.py` | 多子人格吸引子/TPJ + **`ActiveInferenceMultiAgentBlock`**（4 智能体二次变分自由能星型图 Crank-Nicolson Schur 补 + 贝叶斯 TPJ 归因） | 1,449 |
| `dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py` | Stage-I 前门控/DPDR + **`CorticolimbicBistableMemoryBlock`**（Wilson-Cowan 双稳态 $(A,C,S)$ ETD2-RK + 4 隔室状态依赖记忆） | 1,495 |
| `moa_triton_kernels/moa_triton_kernels.py` | Triton 融合内核 + 逐 tile SRAM 模拟器（`tl.atomic_add` 并发安全、`tie_mode="symmetric"\|"first"` 与真实 HBM 读计数） | 683 |
| `physical_wave_dynamics_operators/physical_wave_dynamics_operators.py` | Schwinger ZPE / 阻尼辛谐振 / 2D 反应扩散 / DBI 膜 + 5 个可微 `nn.Module` 与 12 个全接线核（支持显式 `grid_shape`） | 2,798 |
| `high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py` | Störmer-Verlet / CN-IMEX / RK2 / DBI 膜 + 5 个可微 `nn.Module`、12 个全接线核与 Roofline 分析器（支持显式 `grid_shape`、偶维守卫） | 3,036 |
| `adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py` | $O(\sqrt{L}\cdot D)$ 分段检查点伴随 + 自适应步长 + 4 个可微 `nn.Module` 与 12 个全接线核（支持显式 `grid_shape`、偶维守卫） | 2,907 |
| `deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py` | 4 物理阶段 DeepSpeed/Megatron 即插即用层（原生 GPU Triton 前反向 + 真实 $1/N$ ZeRO-3 分片释放与 SP P2P） | 2,365 |
| `distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py` | Ring/Ulysses 序列并行伴随交接 + **`DistributedSequenceParallelModule`**（真实 `torch.distributed` 进程组 + 8 个全接线核；单样本切口宽度 $O(D + D^2/G)$） | 2,017 |
| `llm_hierarchy_operators/llm_hierarchy_operators.py` | 完整 LLM 计算层次六算子 × 六空间、零拷贝 5D GQA、静态 KV-Cache $O(1)$ 解码、掩码校验与带掩码批量 `generate()`、13 个 `@triton.jit` 核 | 2,333 |
| `spin_chirality/operator.py` | 4 分量 Dirac 旋量单粒子传播子：真 SU(2) 手性规范（`"protocol"` / `"generator"` + 二阶 Strang 分裂）、零轴光滑指数 `su2_exp`、时变序列传播、`RealSpinChiralityOperator` 与 Procrustes 反演（纯算子本体） | 1,479 |
| `nbsc_omega_operator/nbsc_omega_operator.py` | 脉冲神经元 + 脊髓牵张反射 + 肌骨力学 + STDP（42 神经元 / 202 边 / 858 参数；17/17 状态字段形状校验） | 472 |
| `payload/viral_operator.py` | 载荷算子核心：宿主是模型实例、病原是能改写其输入/参数的载荷；`ViralHostOperator` + `Edge`（13 状态 / 23 默认边） | 380 |
| `payload/payload_core.py` | 载荷算子共用底座：饱和、7 种图（随机图保连通）、二分阈值、Shannon（判据打印已移至 `tests/physics_checks/payload/_check_utils.py`） | 195 |
| `payload/viral_host_operator.py` | 宿主层：13 状态 / 23 边（CLI 判据入口在 `tests/physics_checks/payload/viral_host_operator.py`） | 167 |
| `payload/viral_ecology.py` | 生态层：多株竞争 + 平台 + 桥（CLI 判据入口在 `tests/physics_checks/payload/viral_ecology.py`） | 187 |
| `payload/viral_lineage.py` | 谱系层：可突变基因组 + 选择（CLI 判据入口在 `tests/physics_checks/payload/viral_lineage.py`） | 215 |
| `payload/viral_recombination.py` | 重组层：位点交换（CLI 判据入口在 `tests/physics_checks/payload/viral_recombination.py`） | 208 |
| `payload/viral_spatial.py` | 空间层：拓扑 → 阈值（动态 `hosts`、邻接/模式校验；CLI 入口在 `tests/physics_checks/payload/`） | 205 |
| `payload/viral_channels.py` | 投递链路：扇出/口径 → 临界成功率（CLI 判据入口在 `tests/physics_checks/payload/viral_channels.py`） | 68 |
| `payload/payload_survival.py` | 载荷存活率：切块→检索→截断（边界校验；CLI 判据入口在 `tests/physics_checks/payload/`） | 173 |
| `schrodinger_wpdu_operators/schrodinger_wpdu_operators.py` | 薛定谔波粒对偶。波函数演化、精确非零通道归一化与图文重建（图像高宽须为分块边长整数倍） | 1,184 |
| `schrodinger_wpdu_operators/hybrid_interleaved_operator.py` | 混合交插。按块因果（块内双向）按前缀能量选候选，门控读出按块约束能量 | 546 |
| `schrodinger_wpdu_operators/compositional_synergy_operator.py` | 四阶段协同。幺正演化、3 通道块对角双随机混合、四种耗散模式与逐位置读出（默认偏置 `butterfly_logits=ln(3)`） | 1,225 |
| `schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py` | 脉冲与液态网络。硬门静默样本跳过稠密投影，每个时间前缀能量不超过对应输入 | 665 |
| `schrodinger_wpdu_operators/riemannian_msa_diagnostics.py` | 拉回度量诊断。实输入复输出计入实部与虚部，`common_subspace_spectral_ratio_np` 在联合核 `im(G1+G2)` 上精确白化 | 663 |
| `schrodinger_wpdu_operators/cross_modal_semigroup.py` | 跨模态 `U → D → Φ` 半群闭包与对齐度量；支持 `mix_mode="discrete"\|"continuous"`、`event_probs` 范围校验与 FP32+ 矩阵指数 | 538 |

---

## 关键实现说明

本仓库只交付 **38 个彼此独立的算子与基础设施模块**，没有统一编排层，也不存在“7 阶段 / 13 域 / 4 地层”的系统级流水线。下面仅说明当前源码中实际存在的关键机制：

- **跨模态锚点共注意力与 Hadamard-Bilinear 融合**（`moa_operators/moa_operators.py` 中 `cross_modal_anchor_co_attention_forward` 与 `cross_modal_vl_bilinear_fusion_forward`）：通过 `R_anchor` 个共享潜锚点执行双向低秩共注意力（复杂度 $O(L \cdot R_{\text{anchor}} \cdot D)$），再做门控合成（`g_logit` 在 NumPy 核内裁剪至 `[-500, 500]`）：

  ```text
  joint_kv[l] = 0.5 · (v[l] + t[l])
  z_anchor[r] = Σ_l softmax_l(anchor[r] · joint_kv[l] / √D) · v[l]
  c_align[l]  = Σ_r softmax_r(t[l] · z_anchor[r] / √D) · z_anchor[r]
  G_cm        = sigmoid(α_vis·V + α_txt·T)
  Out         = G_cm·V + (1 - G_cm)·T + β_bilin·(V⊙T + C_align) / sqrt(1 + λ·(V²+T²))
  ```

- **单算子关闭门 `g_shut` / `g_shut_tensor`**：仅存在于各自单算子内部，不承担跨算子编排：
  - `dissociative_trauma_neuro_operators.py`：旧类 `DissociativeTraumaNeuroOp` 及其 NumPy/Triton 核计算 `g_shut = sigmoid(-kappa * e_excess)` 并输出 `diagnostics["g_shut_tensor"]`；新块 `CorticolimbicBistableMemoryBlock` 中定义为 `g_shut_tensor = 1.0 - c`。
  - `physical_wave_dynamics_operators.py`：`stages["g_shut_tensor"]` 仅作诊断或显式辅助损失挂接点。
- **动态包初始化器**（`hybrid_moa_vl_operator_suite/__init__.py`）：通过 `pkgutil.iter_modules` 自动发现 25 个子包中的 38 个纯算子模块，解析 `__all__` 与嵌套 `*Kernels`/`*Simulator`/`*Engine` 类并暴露 PEP 562 `__getattr__`，不修改 `sys.path`，无硬编码导出表或旧扁平别名。
- **Triton 核双名兼容**：`moa_triton_kernels.py` 的 Triton 路径与无 Triton stub 路径均绑定 `persistent_norm_sparse_topk_agg_kernel = persistent_moa_norm_sparse_topk_megakernel`（同一对象）。
- **WPDU 算子族**（见[模块清单](docs/OPERATOR_MAP.md#wpdu)与[完备性审查](docs/WPDU_COMPLETENESS.md#repair)）：混合交插按块因果（`is_block_causal = True`，块内允许双向）；四阶段协同默认 `dissipation_mode="mcwf"`（按 Born 权重抽样单轨迹），确定性开放通道可选 `"kraus"` / `"lindblad"`（另有 `"stinespring"`）；`"kraus"` / `"lindblad"` 下 CPTP 保迹作用于平均纯态密度矩阵 $\rho_{\text{out}}$，而 `"kraus"` 波函数支路 `psi_open` 仅乘主 Kraus 算符 $K_0$；跨模态半群默认 `mix_mode="discrete"`，与连续演化 `U(dt)`（`mix_mode="continuous"`）严格区分。

---

## 验证与审计汇总

### 当前 38 模块纯算子版本（2026-12-23，剥离 + ATG 修复后）

实测环境：`numpy 2.5.1`、`torch 2.14.1+cu132`、`triton 3.9.0`、Windows PowerShell 5.1、NVIDIA GeForce RTX 5070 Laptop GPU。隔离日志见 [docs/operator_independence_2026-12-23.log](docs/operator_independence_2026-12-23.log)（`[SOURCE SHA256] e6494420308e3c1b9b87a02e231568341f9f90c0db890a57716a7b32ef08f1c0`）。

| 检查项 | 结果 |
|---|---|
| `python -B smoke_test.py` | **`16/16 checks passed`**（`38/38` 模块、`455` 导出、`38/38` 隔离导入、`12/12` 第一性原理块、`5/5` 基础设施层、P17/P21/P22/P27/P34/P41/P43–P45 零静默跳过、旧路径 `audit` / `spin_chirality.ks_omega` / `spin_chirality.ks_photon_mass` 已不可导） |
| `tests/production_audit/inventory.py --minimal`（屏蔽 torch/triton/scipy） | **`38/38` 模块可导入，`401` 导出** |
| 五维独立性审计（`tests/audit/operator_independence_verification.py`） | **`38/38` 隔离通过**（23 单文件 + 15 整族；36 个执行外部自检，2 个库模块 `payload_core.py`/`viral_operator.py` 仅导入） |
| 隔离日志复核（`--check-log docs/operator_independence_2026-12-23.log`） | **`隔离记录与当前源码一致，共 38 项`** |
| `tests/check_operator_coverage.py --archive docs/operator_independence_2026-12-23.log` | **`4 组检查中有 0 组未满足补充目标`** |
| `tests/physics_checks/payload/*.py --check`（全部 7 个脚本） | **`7/7` 通过**（判据 4/4/5/9/6/3/3 条，失败 0 条） |
| `tests/check_wpdu_completeness.py --device cpu` | **`13/13` 通过** |
| `tests/test_operator_audit.py` | **`8 passed, 36 subtests passed`** |
| `tests/test_quantum_resource_phasing_verification.py`、`tests/test_operator_gradients.py`、`tests/atg_audit/test_atg_regressions.py` | 随联合 `pytest` 运行全部通过（仅修复前 `test_operator_audit.py` 1 处边界后复验通过） |
| `python -B -m tests.physics_checks.spin_chirality --require-full`（`spin_chirality` 剥离后） | **`45/45` 全部执行（跳过 0 项），最大残差 `9.58e-07`** |

五维审计实测数值（后四维评估 14 路解析算子）：

| 维度 | 结果 |
|---|---|
| 一 · 隔离导入 | **38/38** 通过（零跨族依赖；`spin_chirality/operator.py` 已实现单文件独立隔离 + 外部 P21/P43/P44/P45 校验） |
| 二 · 前向表示 | 14 路子空间秩 **`14/14`**，非对角绝对余弦均值 **`0.0762`**，最大 VIF **`1.74`** |
| 三 · 输入梯度 | 秩 **`14/14`**，非对角绝对余弦均值 **`0.0851`**（最大值 `0.5803 < 0.80`），最大 VIF **`1.91`** |
| 四 · 固定扰动 | 参数加 `5` 后各路最大绝对输出差最小值 **`8.1562e-02`**，独立求值非对角为 `0.00e+00` |
| 五 · 合成目标 | 四折完整模型 $R^2 = \mathbf{0.99971697}$（训练折内拟合归一化统计），逐路删除 $\Delta R^2 \in [+0.02956585, +0.04939040]$；负对照（第 14 路权重置零）$\Delta R^2 = \mathbf{-5.62152288\times 10^{-8}}$ |

### 历史基线与 GPU / 形式化基准

以下为前期验收记录（具体复现环境与适用范围见[验证矩阵](docs/VERIFICATION_MATRIX.md)、[生产审查报告](docs/PRODUCTION_REVIEW.md)与[ATG 审计报告](docs/ATG_AUDIT.md)）：

- **12/12 第一性原理领域块**（RTX 5070 Laptop GPU，`bf16`，`B=4, L=512, D=128`）：持久化 SRAM Triton 核相对 eager 加速 **397×–3,689×**，`L=4096 bf16` 吞吐 **0.99M–2.24M tok/s**，外部基准 MSE 降低 **5.0×–52.1×**。
- **DeltaOja v6 → v9 / v12（T4 独立子进程，`B=4, L=128, D=256, G=16`）**：前向 `56.5 → 1.66 ms`（**≈34×**），前反向 `235.5 → 8.9 ms`（**≈26×**），输出差 `1.431e-06`。
- **11 块堆叠端到端训练**（`896,905` 参数，`bf16` AMP + AdamW，`B=4, L=128, D=128`）：40 步 loss `0.8489 → 0.2581`，显存 `82,726,912 B`（`+0 B` 泄漏）。
- **分布式与独立模型验收**：双进程 Gloo ZeRO-3 分片（[tests/plugin_acceptance/README.md](tests/plugin_acceptance/README.md)）参数 `60 → 32`/进程、连续两轮更新误差 `1.735e-18`；NBSC-Ω（`tests/plugin_acceptance/test_nbsc_omega.py`）**8/8 PASS**。
- **2026-12-28 存量问题收尾全量回归（38 模块）**：`pytest` **`355 passed, 244 subtests passed`**（分两次跑完：`333 passed, 208 subtests passed` + B9/`operator_audit` `22 passed, 36 subtests passed`）；`smoke_test.py` **`16/16`**；`spin_chirality --require-full` **`45/45`**（最大残差 `9.58e-07`）；`check_operator_coverage.py --full-spin` **`4 组 0 反例`**；`check_wpdu_archive.py` 拒绝 **`37/37`**；`viz/check_gpu_launch.py` **`14/14`**；`test_nbsc_omega.py` **`8/8`**。
- **ATG 全量基线（2026-12-23 剥离前 52 模块）**：`pytest -p no:cacheprovider -q tests` **`214 passed, 244 subtests passed in 335.09s`**。
- **Lean 4 形式化验证**：`formal/verify_operator_goals.py`（95 条定理 + 6 组实测断言）与 `formal/verify_wpdu.py`（16 份 Lean 源文件、175 个声明 + 7 条补充定理，仅依赖 `Classical.choice, Quot.sound, propext`）。
- **当前隔离归档**：[operator_independence_2026-12-28.log](docs/operator_independence_2026-12-28.log) 对应当前 38 模块源码与隔离计划；`docs/operator_independence_2026-12-13.log` / `2026-12-18.log` / `2026-12-20.log` / `2026-12-21.log`、`docs/operator_independence_audit.log` 与 `docs/operator_independence_kernel_stdout.log` 保留作历史参考。

---

## 文档导航

| 文档 | 内容 |
|---|---|
| [hybrid_moa_vl_operator_suite/README.md](hybrid_moa_vl_operator_suite/README.md) | 算子包层级、38 模块映射表、Delta-Oja SRAM 核与五维审计摘要 |
| [docs/OPERATOR_MAP.md](docs/OPERATOR_MAP.md) | 按 token 间信息通路分类的全部 38 模块清单与行数 |
| [docs/ATG_AUDIT.md](docs/ATG_AUDIT.md) | 算术张量几何（ATG）审计、端口切分分析与 A1–A16 修复记录 |
| [docs/VERIFICATION_MATRIX.md](docs/VERIFICATION_MATRIX.md) | 逐算子验证矩阵、实测数值与解析模型区分 |
| [docs/OPERATOR_ISSUES.md](docs/OPERATOR_ISSUES.md) | 历史算子问题、修复与 Lean 验收条目 |
| [docs/OPERATOR_REMEDIATION_PLAN.md](docs/OPERATOR_REMEDIATION_PLAN.md) | 120 项存量问题的分批修复顺序、验收标准与发布条件 |
| [docs/OPERATOR_CONTRACTS.md](docs/OPERATOR_CONTRACTS.md) | 分片、封装、RoPE、停止门、自举、世界模型与组合通道的行为契约 |
| [docs/OPERATOR_VERIFICATION_GAPS.md](docs/OPERATOR_VERIFICATION_GAPS.md) | 半精度回退条件、方向导数上界与严格自检反例 |
| [docs/PRODUCTION_REVIEW.md](docs/PRODUCTION_REVIEW.md) | R01–R13 生产审查报告与修复边界 |
| [docs/WPDU_COMPLETENESS.md](docs/WPDU_COMPLETENESS.md) | 薛定谔波粒对偶算子族完备性审查与 13 项修复 |
| [docs/TAXONOMY_AUDIT.md](docs/TAXONOMY_AUDIT.md) | 外部架构分类叙述与代码的逐条核对 |
| [docs/FORMAL_AUDIT.md](docs/FORMAL_AUDIT.md) | 形式化审计说明 |
| [docs/payload/README.md](docs/payload/README.md) | 载荷算子族设计、证据与边界文档 |
| [docs/assets/](docs/assets/) | 历史遗留蓝图 PNG（对应已于 2026-11-10 删除的旧编排层，不反映当前纯算子库结构） |

---

## 说明与许可证

- 本仓库保存算子库的**原始版本**；[hetero-moe](https://github.com/Microbiosis/hetero-moe)（`research/aligner/v62_dimension_projection_space/`）中的适配副本在其自身仓库维护。
- 许可证：[Apache License 2.0](LICENSE) — Copyright 2026 Microbiosis。详细来源说明见 [NOTICE](NOTICE)（Apache-2.0 §3 授予专利许可含防御性终止条款，§6 不授予商标权）。
