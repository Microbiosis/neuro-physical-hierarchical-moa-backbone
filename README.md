# Neuro-Physical Hierarchical MoA Backbone

**Hybrid MoA Vision-Language & Tri-ISA Self-Bootstrapping Operator Suite** 提供 **52 个**神经算子与基础设施模块，覆盖物理、神经动力学、计算机体系结构、数值计算与分布式训练。22 个模块可单文件导入，另外 30 个模块随 `spin_chirality/`（15）、`payload/`（9）或 `schrodinger_wpdu_operators/`（6）整族导入。项目交付算子库，不包含统一编排层；**对外统一形状/dtype/有限值校验、上下文快照与审计清单，内部严格保留各算子的差异化结构与各自数学定律**。

Core domain modules ship four layers (dataclass config, deterministic NumPy analytical
kernels, `torch.nn.Module` operators, and fused `autograd.Function` / `@triton.jit`
implementations), plus **12 first-principles non-Transformer physical/neurodynamic blocks**
with persistent-SRAM Triton kernels and **5 upgraded trainable PDE/distributed
infrastructure `nn.Module` layers**. Every single one of the 52 modules is importable even
without torch installed (fallback stubs raise a clear `ImportError` only when instantiated).

算子包包含 52 个实现模块、1 个五维审计脚本、27 个 `__init__.py` 和 1 个 `__main__.py`，合计 **81 个 Python 文件、71,588 行**。本次启用 PyTorch 的环境导出 **531 个符号**。源码中 **168 个 `@triton.jit` 定义**包括 116 个有显式启动点的内核、50 个仅被直接调用的辅助函数和 2 个未见调用的定义。详见[算子清单](docs/OPERATOR_MAP.md)、[验证矩阵](docs/VERIFICATION_MATRIX.md)、[算子问题与复验记录](docs/OPERATOR_ISSUES.md)和[生产审查报告](docs/PRODUCTION_REVIEW.md)（R01–R13 已于 2026-12-21 完成修复与边界加固）。

---

## Layout

```
.
├── LICENSE / NOTICE                          Apache-2.0 + provenance
├── smoke_test.py                             clean-room verification (16/16)
├── README.md                                 本文件
├── docs/assets/                              两张架构演化蓝图 PNG
└── hybrid_moa_vl_operator_suite/             算子包（Python package）
    ├── __init__.py                           递归子包动态初始化（零硬编码表）→ 531 个公开导出
    ├── README.md                             包内说明（子目录版本文档）
    ├── audit/
    │   └── operator_independence_verification.py   五维独立性审计（1,003 行）
    ├── quantum_resource_phasing_operators/
    │   └── quantum_resource_phasing_operators.py   量子资源相位 + Lindblad-Bloch CPTP 通道（2,302 行）
    ├── cpu_gpu_self_bootstrapping_operators/
    │   └── cpu_gpu_self_bootstrapping_operators.py Tri-ISA 自举 + 隐式不动点 IFT/Roofline（3,347 行）
    ├── moa_operators/
    │   └── moa_operators.py                        系统级 MoA + 块稀疏 FlashAttention + 图文融合（2,414 行）
    ├── sleep_subconscious_neuro_operators/
    │   └── sleep_subconscious_neuro_operators.py   睡眠/潜意识 + Wake-Sleep CLS 持续学习（2,325 行）
    ├── moa_triton_kernels/
    │   └── moa_triton_kernels.py                   Triton 内核 + tile 模拟器（800 行）
    ├── vacuum_zpe_fluctuation_operators/
    │   └── vacuum_zpe_fluctuation_operators.py     真空零点能 + 高斯量子光学 Sp(2,R) 压缩态（2,729 行）
    ├── spin_chirality/                             自旋手性拓扑算子族（P1–P45，15 个模块 + __init__.py + __main__.py）
    ├── payload/                                    病毒宿主载荷算子族（9 个模块，基于 payload_core）
    ├── schrodinger_wpdu_operators/                 薛定谔波粒对偶算子族（6 个模块，含 cross_modal_semigroup）
    └── … 其余 16 个单算子子包（共 26 个子包：25 个算子子包 + audit/）
```

Two import styles are supported (strict subpackage layout, no legacy flat aliases):

```python
# 1) 作为包导入（推荐）
from hybrid_moa_vl_operator_suite import MoAOperatorConfig, NumpyMoAOperatorKernels, ViralHostOperator
from hybrid_moa_vl_operator_suite.moa_operators import CrossModalVisionLanguageFusionSubOp
from hybrid_moa_vl_operator_suite.payload import ViralHostOperator
from hybrid_moa_vl_operator_suite.payload.payload_core import Edge
from hybrid_moa_vl_operator_suite.spin_chirality import SpinChiralityOperator, RealSpinChiralityOperator

# 2) 直接运行单个模块或子包的验证套件
#    python3 hybrid_moa_vl_operator_suite/moa_operators/moa_operators.py
#    python3 -m hybrid_moa_vl_operator_suite.spin_chirality
```

Import mode is selected with `if __package__:` (not `try/except ImportError`), so a
missing-symbol `ImportError` surfaces with the real module and symbol name instead of
being masked by the fallback branch.

52 个实现模块按单文件或整族验证。载荷、自旋手性及薛定谔波粒对偶三个子包分别包含
9、15 和 6 个实现模块。审计中每个模块有独立记录，后四维仅评估原有 14 路解析算子。

## Modules

| Module | Domain | Lines |
|---|---|---|
| `cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py` | Tri-ISA CPU + SIMT GPU 自举 + **`ImplicitFixedPointRooflineBlock`**（SRAM Newton-Raphson 隐式不动点 + $O(1)$ 精确 IFT 伴随 + 实时 Roofline 调度） | 3,347 |
| `quantum_resource_phasing_operators/quantum_resource_phasing_operators.py` | 量子资源相位（Stage I.C）+ **`LindbladBlochResourceBlock`**（精确 Strang 分裂 CPTP GKSL 通道：$SU(2)$ Rodrigues + GADC + PDC） | 2,302 |
| `audit/operator_independence_verification.py` | 五维审计覆盖 52 个模块的隔离导入，以及 14 路算子的前向表示、输入梯度、固定扰动和合成目标恢复 | 1,003 |
| `sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py` | Borbély/SHY/类淋巴/SWR-PGO + **`WakeSleepConsolidationOp`**（CA3 快记忆 + 生成式梦境回放 CLS 持续学习；旧 `RMSNorm` 保留 FP64） | 2,325 |
| `moa_operators/moa_operators.py` | 系统级 MoA：异构 proposer / **块稀疏 FlashAttention Triton 核** / 聚合 + 跨模态图文融合；支持可选 `max_cache_len` 硬上限（默认保留全历史以兼容全局/Sink 头） | 2,414 |
| `corticospinal_chaotic_operators/corticospinal_chaotic_operators.py` | 皮质-脊髓混沌通路 + **`DelayedCorticospinalChaoticODEBlock`**（连续环缓冲分数时滞 Pyragas DDE + 3D 历史窗口续算与隔室形状校验） | 2,579 |
| `spinal_cord_pathway_operators/spinal_cord_pathway_operators.py` | 脊髓节段通路 + **`SpinalCPGReflexODEBlock`**（5 态 Matsuoka 半中枢 CPG + Ia 交互抑制 + Renshaw + 背角 PAD ETD2-RK ODE） | 2,213 |
| `vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py` | 真空零点能下限/Casimir/Schwinger + **`GaussianQuantumOpticsZPEBlock`**（$Sp(2,\mathbb{R})$ 辛压缩协方差演化与不确定性下界；`RMSNorm` 保留 FP64） | 2,729 |
| `baryogenesis_parity_operators/baryogenesis_parity_operators.py` | 宇称不守恒/CKM + **`ChiralBoltzmannBaryogenesisBlock`**（Sakharov 三条件手性 Boltzmann 输运 + 7 元组离散步钟续算） | 2,385 |
| `supermembrane_spacetime_operators/supermembrane_spacetime_operators.py` | 11 维超膜 DBI/RSKK + **`SymplecticRelativisticBraneBlock`**（相对论 DBI 膜辛 Störmer-Verlet 场演化；`RMSNorm` 保留 FP64） | 2,474 |
| `quantum_tidal_operators/quantum_tidal_operators.py` | WKB 隧穿/Schwarzschild 潮汐 + **`SplitStepSchrodingerTidalBlock`**（1+1D 含时 Schrödinger 二阶 Strang 幺正分裂步谱演化；`RMSNorm` 保留 FP64） | 2,414 |
| `neuro_nonlinear_operators/neuro_nonlinear_operators.py` | 树突 NMDA/FHN + **`TwoCompartmentDendriticFHNBlock`**（L 稳定 Verwer ROS2-W 双隔室树突 + NMDA $\text{Mg}^{2+}$ 解阻 + 分流抑制 + SRAM STP） | 2,106 |
| `local_self_modifying_operators/local_self_modifying_operators.py` | Delta-Oja 在线可塑性 + persistent SRAM 单次 launch 前反向（已消除线性层 4D 物化 OOM） | 2,246 |
| `tulpa_neuro_operators/tulpa_neuro_operators.py` | 多子人格吸引子/TPJ + **`ActiveInferenceMultiAgentBlock`**（4 智能体二次变分自由能星型图 Crank-Nicolson Schur 补 + 贝叶斯 TPJ 归因） | 1,972 |
| `dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py` | Stage-I 前门控/DPDR + **`CorticolimbicBistableMemoryBlock`**（Wilson-Cowan 双稳态 $(A,C,S)$ ETD2-RK + 4 隔室状态依赖记忆） | 1,994 |
| `moa_triton_kernels/moa_triton_kernels.py` | Triton 融合内核 + 逐 tile SRAM 模拟器 | 800 |
| `physical_wave_dynamics_operators/physical_wave_dynamics_operators.py` | Schwinger ZPE / 阻尼辛谐振 / 2D 反应扩散 / DBI 膜 + 5 个可微 `nn.Module` 与 12 个全接线核（NumPy 缓存快照与 `forward_with_context`；`g_shut_tensor` 注明仅作诊断） | 3,062 |
| `high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py` | Störmer-Verlet / CN-IMEX / RK2 / DBI 膜 + 5 个可微 `nn.Module`、12 个全接线核与 Roofline 分析器（NumPy 缓存快照与 `forward_with_context`） | 3,238 |
| `adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py` | $O(\sqrt{L}\cdot D)$ 分段检查点伴随 + 自适应步长 + 4 个可微 `nn.Module` 与 12 个全接线核（NumPy 缓存快照与 `forward_with_context`） | 3,106 |
| `deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py` | 4 物理阶段 DeepSpeed/Megatron 即插即用层（原生 GPU Triton 前反向 + 真实 $1/N$ ZeRO-3 显存释放、只读前向保护梯度分片及分布式 `active_counts` 归约 + SP P2P） | 2,542 |
| `distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py` | Ring/Ulysses 序列并行伴随交接 + **`DistributedSequenceParallelModule`**（真实 `torch.distributed` 进程组 + 8 个全接线核；NumPy 缓存快照与 `forward_with_context`） | 2,187 |
| `llm_hierarchy_operators/llm_hierarchy_operators.py` | 完整 LLM 计算层次六算子 × 六空间、零拷贝 5D GQA、静态 KV-Cache $O(1)$ 解码、掩码校验与带掩码批量 `generate()`、全真 `bool` 掩码保留 FlashAttention、14 个 `@triton.jit` 核 | 3,285 |
| `spin_chirality/operator.py` | 4 分量 Dirac 旋量单粒子传播子：真 SU(2) 手性规范（`"protocol"` / `"generator"` + 二阶 Strang 分裂）、零轴光滑指数 `su2_exp`、时变序列传播 `forward_sequence`、实数等变包装 `RealSpinChiralityOperator` 与闭式 `fit_chiral_procrustes` / `fit_su2_procrustes`；P1–P45 物理自检（最大残差 ≤ 9.58e-07） | 3,886 |
| `spin_chirality/lattice4d.py` | 3+1 维格点指标（P17）：FLSG 单瞬子背景的 Wilson–Dirac 指标（FFT–Schur 惯性法，8N⁴ 维稀疏算符而核心维与 N 无关）；需 scipy | 409 |
| `spin_chirality/lattice1d.py` | 1+1 维格点 Dirac 色散/费米子倍增、Jackiw–Rebbi 畴壁零模、Peierls 规范场、海手征荷与 Landau–Zener 对产生（P22/P23/P25/P26/P28/P30） | 402 |
| `spin_chirality/fock.py` | 二次量子化 Fock 空间（反对易 / Pauli / Slater，P27） | 138 |
| `spin_chirality/schwinger.py` | 1+1D Schwinger 规范场反作用与等离子体频率（P31/P32） | 191 |
| `spin_chirality/kogut_susskind.py` | 高斯定律与弦张力禁闭 $\sigma=g^2/2$（P33） | 80 |
| `spin_chirality/ks_ed.py` | Kogut–Susskind 精确对角化与高斯定律投影（P34） | 137 |
| `spin_chirality/ks_basis.py` | `(mask, E)` 平移协变基、纯置换平移算符 $T$ 与动量扇区 Fourier 分解（P41） | 346 |
| `spin_chirality/ks_lanczos.py` | 矩阵自由 Lanczos 与质量隙连续极限（P35） | 449 |
| `spin_chirality/ks_mps.py` | MPS/DMRG 两格点扫描、正交激发态与电场关联（P36） | 947 |
| `spin_chirality/ks_photon.py` | 扭曲边界磁通 $\phi$ 下光子/弦态分辨与连通电场关联（P37） | 399 |
| `spin_chirality/ks_photon_weight.py` | 电场矩阵元、谱权重、动量分解与求和规则（P38） | 901 |
| `spin_chirality/ks_photon_mass.py` | 电场零模份额 $\kappa(n)$ 定位光子与 $m_\gamma$ 双外推（P39） | 776 |
| `spin_chirality/ks_dispersion.py` | 光子色散截距拟合与三种 $x\to 0$ 外推闭合判据（P40） | 825 |
| `spin_chirality/ks_omega.py` | `(mask, E)` 动量扇区光子色散 $\omega(k)$ 与二维有限尺寸联合外推（P42） | 602 |
| `nbsc_omega_operator/nbsc_omega_operator.py` | 脉冲神经元 + 脊髓牵张反射 + 肌骨力学 + STDP（42 神经元 / 202 边 / 858 参数，独立模型，已补全 `HAS_TORCH` 无 torch 可导入保护） | 531 |
| `payload/viral_operator.py` | 载荷算子核心：宿主是模型实例、病原是能改写其输入/参数的载荷；`ViralHostOperator` + `Edge`（13 状态 / 23 条默认边，含 `clearance`） | 328 |
| `payload/payload_core.py` | 载荷算子共用底座：饱和、7 种图、二分阈值、Shannon、判据打印 | 166 |
| `payload/viral_host_operator.py` | 宿主层：13 状态 / 23 边，9 条判据（无工具必死、有工具放大、清空上下文后由权重复活） | 217 |
| `payload/viral_ecology.py` | 生态层：多株竞争 + 平台 + 桥，5 条判据 | 221 |
| `payload/viral_lineage.py` | 谱系层：可突变基因组 + 选择，6 条判据 | 244 |
| `payload/viral_recombination.py` | 重组层：位点交换，3 条判据 | 233 |
| `payload/viral_spatial.py` | 空间层：拓扑 → 阈值，3 条判据 | 251 |
| `payload/viral_channels.py` | 投递链路：扇出/口径 → 临界成功率，4 条判据 | 116 |
| `payload/payload_survival.py` | 载荷存活率：切块→检索→截断，4 条判据 | 204 |
| `schrodinger_wpdu_operators/schrodinger_wpdu_operators.py` | 薛定谔波粒对偶。波函数演化、精确非零通道归一化与图文重建。图像高宽必须为分块边长的整数倍 | 1,178 |
| `schrodinger_wpdu_operators/hybrid_interleaved_operator.py` | 混合交插。按因果前缀能量选候选，同分优先较早位置。门控读出以独立块为单位约束能量 | 538 |
| `schrodinger_wpdu_operators/compositional_synergy_operator.py` | 四阶段协同。幺正演化、双随机混合、四种耗散模式和逐位置读出。随机轨迹的分支选择不参与求导 | 1,182 |
| `schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py` | 脉冲与液态网络。硬门静默样本跳过稠密投影，输出每个时间前缀的能量不超过对应输入 | 664 |
| `schrodinger_wpdu_operators/riemannian_msa_diagnostics.py` | 拉回度量诊断。对实输入的复输出同时计入实部和虚部，广义特征值仅依赖 NumPy | 651 |
| `schrodinger_wpdu_operators/cross_modal_semigroup.py` | 跨模态 `U → D → Φ` 半群闭包与对齐度量；强制配对形状、FP32+ 矩阵指数、保留权重符号对齐、独立单边秩/方差与有限非负校验（含 `CrossModalSemigroupClosure.lean`） | 526 |

## What this edition contains

- **7 阶段 / 13 域 / 14 算子 / 4 地层**（`STAGE_DOMAIN_NAMES` 共 14 条）：

  Stratum I — 时空发生基底

  ```
  Stage 0.A  VacuumZPE 真空零点能基底（前时空 QFT）
  Stage 0.B  ParityBaryogenesis 物质起源
  Stage I.A  Supermembrane 11D DBI / RSKK
  Stage I.B  QuantumTidal WKB
  Stage I.C  QuantumResourcePhasing DQI 块门控 / 1/R(ε) 可靠性
  ```

  Stratum II — 皮质下 / 新皮层

  ```
  Stage II.A SpinalCord 背角门控 / Renshaw
  Stage II.B CorticospinalChaotic Pyragas
  Stage II.C DissociativeTrauma 异态负荷门（正交防御旁路）
  Stage III  Col0 跨模态 VL 联想 / Col1 锥体树突 NMDA-FHN / Col2 突触快权重 DeltaOja
  ```

  Stratum III — 硅基自举

  ```
  Stage IV   Tri-ISA CPU + SIMT GPU 自举（x86-64 / ARM64 / RISC-V 仲裁 + warp 调度）
  ```

  Stratum IV — 代理与睡眠

  ```
  Stage V     Tulpa 代理（前额叶-TPJ 对话）
  Stage VI    睡眠稳态 / 类淋巴清洗 / 潜意识巩固（SHY、SWR、PGO）
  ```

  `num_proposers` 指 Stage III 的 3 个新皮层柱（`top_k_proposers` = 2）；
  阶段间混合系数是**可学习参数** `stage{0a,0b,1a,1b,1c,4,5,6}_*_gate`，不是硬编码常数。
- **Expert 0 = 跨模态图文融合** `CrossModalVisionLanguageFusionSubOp`
  （双向 2D 空间邻域卷积 + `R_anchor` 共享潜锚点共注意力 + Hadamard-Bilinear 门控合成）。
- **零距离衰减**：任意图像 patch 与任意文本 token 通过 `R_anchor` 个共享锚点直接交互，
  复杂度 `O(L·R_anchor·D)`，没有指数衰减项。
- **无 torch 也可 import**：每个模块在 `not HAS_TORCH` 时定义 stub 类，实例化时才抛
  `ImportError` 并提示改用 `AnalyticalKernels`；numpy 路径完全不依赖 torch。
- **DeltaOja 的 launch-bound 修复（v8 → v9）**：v8 接上了前向分派
  （`PersistentDeltaOjaSRAMFunction` → `persistent_delta_oja_sram_fused_fwd_kernel`，
  grid = B×G，W∈R^{32×32}=4KB 全程钉在片上 SRAM，1 次 launch 取代 128×G 次），
  但**反向仍在 `torch.enable_grad()` 里重跑串行循环**（占 99% 时间），且 v8 的
  `e_loc = z_sq_sum / R_RANK` 让 1 元素张量被当成指针传给 `tl.atomic_add` → **T4 上编译失败**。
  v9 三处一起修：`e_loc` 标量化、新增 `persistent_delta_oja_sram_fused_bwd_kernel`
  （反向时间单次 launch、零 atomic，前向额外存 W_t 轨迹）、以及所有领域模块
  `torch.empty_like(..., memory_format=torch.contiguous_format)`（非连续输出缓冲区修正）。
- **DeltaOja v6 → v9 T4 实测**（Kaggle GPU kernel `redmingwei/hetero-moe-deltaoja-fix`，
  同一权重同一输入，B=4 / L=128 / D=256 / G=16）：

  | | v6 串行（4 次） | v9 / v12 persistent SRAM（8 次） | 加速 |
  |---|---|---|---|
  | 前向 | 55.79 – 60.59 ms（中位 ≈ 56.5） | **1.40 – 1.77 ms（中位 ≈ 1.66）** | **≈ 34×** |
  | 前向 + 反向 | 232.80 – 245.29 ms（中位 ≈ 235.5） | **7.84 – 9.31 ms（中位 ≈ 8.9）** | **≈ 26×** |
  | 与 v6 串行实现的输出差 | — | **1.431e-06**（浮点级） | — |

  v8 曾有三条缺陷（`e_loc` 类型错致 T4 编译失败 / 反向仍串行占 99% / 输出差 6.596e+00），
  v9 起全部修复：前反向各一次 persistent launch（反向时间、零 atomic）、`e_loc` 标量化、
  所有领域模块 `torch.empty_like(..., memory_format=torch.contiguous_format)`。

  测量方法：每个版本在**独立子进程**中测量，顺序正反各跑一遍（v9 与 v12 的算法代码逐字节
  相同，只有 `__all__` 差异，因此两版数字必须一致——实测一致）。同进程连测多个版本会被
  Triton JIT 与 CUDA 分配器状态污染，曾据此得出「v9 端到端只快 1.98×」与「v12 端到端快
  34.7×」两个互相矛盾的错误结论——独立进程复测后两者同为 ≈ 26×（v9 与 v12 算法代码逐字节
  相同，本就该一致）。另有 2 次读数落在 65–71 ms，是每个版本首次触发的偶发抖动，未计入中位数。
- **Triton 内核双名并存**：`persistent_moa_norm_sparse_topk_megakernel` 与
  `persistent_norm_sparse_topk_agg_kernel` 在任何环境下都是同一个对象，两个名字都导出。

### 非创伤解耦与互补门控（v5 引入，v6 扩展到全阶段）

```
# 1) 严格因果解耦  d(Stage 0/III/IV/V) / d(Trauma) == 0
h_clean    = x + σ(gate)·spinal + σ(gate)·chaotic_bridge(x)   # 零创伤污染
trauma_out = CorticolimbicRegulator(s1_in)                    # 正交评估

# 2) 互补的同稳态-稳态负荷分区（G_shut = σ(-κ·E_excess)）
Y = h_clean + G_shut·MegaSyn(h_clean) + (1 - G_shut)·0.50·trauma_out
```

- 常态输入（`G_shut → 1`）：意志/Tulpa/睡眠合成域主导，创伤通路静默
- 极端冲击（`G_shut → 0`）：认知与意志阶段被屏蔽，紧急 DPDR 防御接管
- 反向传播同步改写：创伤通路只收 `(1 - G_shut)` 与边界门导数的梯度，
   Stage 0/III/IV/V 与干净感觉运动流对创伤参数**零梯度**
- v6 新增真空零点能与睡眠两个阶段后，解耦审计随之覆盖 Stage 0.A / 0.B / III / IV / V

### 融合算子的数学形式

```
# 1) 双向低秩跨模态锚点共注意力（零距离衰减）
z_anchor[r]   = Σ_l softmax_l(anchor[r]·(v+t)/√D) · v[l]        # 汇成 R 个锚点
c_align[l]    = Σ_r softmax_r(t[l]·z_anchor[r]) · z_anchor[r]   # 广播回每个 token

# 2) Hadamard-Bilinear 跨模态门控合成
G_cm     = sigmoid(α_vis·V + α_txt·T)
Y_interp = G_cm·V + (1-G_cm)·T
Out      = Y_interp + β_bilin·(V⊙T + C_align) / sqrt(1 + λ·(V²+T²))
```

### 薛定谔波粒对偶算子

参考路径与训练模块的对应关系见[模块清单](docs/OPERATOR_MAP.md#wpdu)。
[WPDU 完备性审查与复验](docs/WPDU_COMPLETENESS.md#repair)记录了 13 项修复、Lean 证明范围和 CPU、CUDA 验收命令。
`schrodinger_wpdu_operators` 现包含 6 个模块（新增 `cross_modal_semigroup.py`）：混合交插按块满足因果性（块内允许双向作用）；四阶段协同默认按 Born 权重抽取一条轨迹，确定性分支使用 `dissipation_mode="kraus"`；CPTP 保迹只作用于完整密度矩阵 $\rho$（主特征向量读出能量 $\lambda_{\max} \le \operatorname{tr}(\rho)$），离散双随机混合 `D` 与连续时间演化 `U(dt)` 严格区分。真实消融脚本见 [exp_cross_modal_semigroup_ablation.py](tests/exp_cross_modal_semigroup_ablation.py)（区分 `unmixed` 双塔与 `paired_fused` 联合融合）。

## Dependencies

| Layer | Requirement |
|---|---|
| NumPy analytical kernels, tile simulator | `numpy` only |
| torch operators | `torch` (CPU is enough) |
| Triton kernels | `triton` + CUDA GPU (optional — the simulator covers CPU verification) |

## Quick start

```python
import torch
from hybrid_moa_vl_operator_suite.moa_operators import (
    CrossModalVisionLanguageFusionSubOp, MoAOperatorConfig, HeterogeneousProposerOp)

# 跨模态图文融合：x [B, L, D] -> fused [B, L, D]
fusion = CrossModalVisionLanguageFusionSubOp(d_model=256, num_anchors=16)
y = fusion(torch.randn(2, 64, 256))

# 系统级 MoA：异构 proposer -> [B, N, L, D] -> top-k 聚合
cfg = MoAOperatorConfig(d_model=256, num_proposers=8, top_k_proposers=3)
proposals = HeterogeneousProposerOp(cfg)(torch.randn(2, 64, 256))

# 新增的两个领域算子
from hybrid_moa_vl_operator_suite import SleepSubconsciousConfig, SleepSubconsciousNeuroOp
from hybrid_moa_vl_operator_suite import VacuumZPEFluctuationConfig, VacuumZPEFluctuationOp
```

NumPy-only reference path:

```python
from hybrid_moa_vl_operator_suite import NumpyMoAOperatorKernels

k = NumpyMoAOperatorKernels()
c_align, cache = k.cross_modal_anchor_co_attention_forward(v_vis, t_txt, anchors)  # 零距离衰减
out, cache = k.cross_modal_vl_bilinear_fusion_forward(
    v_vis, t_txt, c_align, alpha_vis, alpha_txt, beta_bilin, lam_norm=0.35)
```

## Package initializer

`__init__.py` is no longer a hand-written export table. It now:

1. recursively discovers every subpackage (22 single-operator folders, `spin_chirality/`,
   `payload/`, `schrodinger_wpdu_operators/`, and `audit/`) and leaf module via `pkgutil.iter_modules` (ordering
   standalone operator/kernel modules before `audit.*`, and exposing canonical subpackage
   paths with **no** legacy flat module aliases);
2. scans each leaf submodule's `__all__` (each module generates its own `__all__`) and
   resolves every symbol through `getattr` with graceful handling when optional dependencies
   (`torch` / `triton` / `scipy`) are absent and fallback into nested `*Kernels` /
   `*Simulator` / `*Engine` classes;
3. exposes a PEP 562 module-level `__getattr__` for on-demand cross-submodule lookup.

Effect: renaming or moving a symbol in one operator module no longer breaks
`import hybrid_moa_vl_operator_suite` — the three earlier import failures
(v2: 20 missing class names; v8/v9: 2 missing module-level functions) become
impossible by construction. Measured: **531 exports across 26 subpackages, package imports cleanly with no `sys.path` mutation.**

## Verification

`smoke_test.py` is the clean-room test: fresh interpreter, CPU only, no Triton.
It executes isolated-subprocess imports across all 52 operator modules plus numerical/torch,
all 12 first-principles domain blocks, all 5 upgraded infrastructure `nn.Module` layers,
and strict-subpackage-path checks.

```bash
python smoke_test.py            # everything available (16/16 checks)
python smoke_test.py --quick    # imports + numpy kernels only (8/8 checks)
```

Result: **16/16 checks passed** (re-verified on numpy 2.5.1 + torch 2.14.1+cu132 + triton 3.9.0; GPU benchmarks verified on NVIDIA RTX 5070 Laptop GPU).

| Check | Result |
|---|---|
| package imports (52 modules, 531 exports) | 52/52 |
| no silent skips in optional-dependency paths (`spin_chirality` P17/P21/P22/P27/P34/P41/P43–P45) | 全部真实执行（无静默跳过） |
| module isolation: 52 modules import in isolated directories | 52/52 |
| branch RMSNorm fwd/bwd + finite-difference gradient | fwd 1.8e-15, grad 2.7e-09 |
| cross-modal anchor co-attention (zero decay, both attentions normalised) | 0.0e+00, head/tail = 1.003 |
| VL Hadamard-bilinear fusion: closed form, β=0 degeneration, gate saturation, backward gradient | fwd 8.9e-16, grad 7.7e-11 |
| per-head MoA attention mask (causal, heterogeneous densities) | ok |
| sparse top-k router | aux 0.0222 |
| torch `CrossModalVisionLanguageFusionSubOp` fwd/bwd | 15.0K params, grad reaches input |
| torch MoA stack (proposer + attention + 2 aggregator modes) | density 0.843 |
| torch legacy domain operators (sleep, vacuum ZPE, Tri-ISA CPU-GPU, quantum resource) | 13.2K / 13.2K / 21.6K / 45.4K params；前反向与诊断 ok |
| torch legacy domain operators (quantum tidal, neuro) | both return (out, diagnostics) |
| **torch first-principles domain blocks (all 12 reshaped operators)** | **12/12**（Wake-Sleep CLS / DDE / Boltzmann / Schrödinger / Symplectic Brane / Gaussian ZPE / Lindblad-Bloch / Spinal CPG / Corticolimbic Bistable / Implicit IFT / Dendritic FHN / Active Inference Star）前向/反向/诊断 ok |
| **torch upgraded infrastructure `nn.Module` layers (5/5)** | **5/5**（UnifiedPhysicalWave / UnifiedHighOrderPDE / CheckpointedVerlet / DistSeqParallel / HybridPhysicalMoABlock）前反向 ok |
| upstream dissociative verification suite | 16 PASS, shock output bounded |
| Triton tile simulators vs analytical references | 2.2e-16 / 8.9e-16 |

Additional acceptance & GPU benchmarks (RTX 5070 Laptop GPU, `torch 2.14.1+cu132`, `triton 3.9.0`; full matrix in `docs/VERIFICATION_MATRIX.md`):

- **12/12 first-principles domain blocks**: persistent-SRAM Triton kernels, **397× – 3,689×** speedup vs eager at `B=4, L=512, D=128 bf16`, **0.99M – 2.24M tok/s** at `L=4096 bf16`, and **5.0× – 52.1×** lower MSE vs legacy operators on external physical/neurodynamic ground-truth benchmarks.
- **11-block stacked end-to-end training** (`896,905` params, `bf16` AMP + AdamW, `B=4, L=128, D=128`): 40 steps loss `0.8489 → 0.2581`, VRAM `82,726,912 B → 82,726,912 B` (**`+0 B` leak**).
- [双进程 Gloo 分片训练验收](tests/plugin_acceptance/README.md)通过。每进程参数从 60 个元素降至 32 个，梯度求和后逐片误差为 0，与全量参照模型连续两轮更新的最大参数差为 `1.735e-18`。
- **NBSC-Ω acceptance** (`tests/plugin_acceptance/test_nbsc_omega.py`): **8/8 PASS** + verified clean import without `torch`.
- **R01–R13 production review & boundary checks** (2026-12-21): `pytest -p no:cacheprovider -q tests` **155 passed, 244 subtests passed**（收紧 4 处边界校验前全量）；收紧后 `test_round2_fixes.py` **23/23**、`test_cross_modal_semigroup.py` **8/8**、`worker_zero3_local.py` 双进程 Gloo 退出码 `0`、`check_wpdu_archive.py` 拒绝 **37/37** 错误归档。
- **Formal Lean 4 verification**: `verify_operator_goals.py` **95 条定理 + 6 组实测断言**；`verify_wpdu.py`（Mathlib 环境）**16 份 Lean 源文件、175 个声明 + 7 条补充定理**，仅依赖 `Classical.choice, Quot.sound, propext`。

Upstream benchmarks shipped with the package (`python3 <subpkg>/<module>.py` inside the package):

- `FusedCrossModalVLBilinear`: diff **0.00e+00**, launches 12 → 1, **HBM traffic −80.5%**
- `PersistentNormSparseTopKMegakernel` (top-2/4): diff 2.66e-15, launches 17 → 1, **HBM −90.7%**
- Image-text alignment R²: unaligned additive baseline **+0.7047** → VL fusion branch **+0.9990**
- LOSO over all 12 stage names: every stage active; Stage V (sleep) is the largest single
  contributor at **38.29%** relative output impact, effective rank **102.31 / 128**
- Full 6-stage input gradcheck and Stage-III router gradcheck < 1e-8
- Eager vs fused Triton megakernel path < 1e-14
- Dissociative trauma gradcheck: 7 variables, relative L2 error 6.7e-11 – 7.5e-10;
  extreme +50.0 shock output bounded at 1.32 (< 5.0), PAG shutdown gate 7.1e-218
- **Tri-ISA CPU-GPU self-bootstrapping** (`cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py`):
  I-cache gradcheck 8.7e-10; quad-backend equivalence (numpy / AST / native `.so` /
  Triton tile) **4.44e-16**; 4-sub-architecture subspace rank **4/4 full**;
  per-ISA gates x86-64 G=0.4427 / R_tso=0.7279, ARM64 P_sve=0.4980 / B_ldar=0.8827,
  RISC-V L_vsetvli=0.3744, GPU SIMT M_warp=0.8601 / W_roof=0.3228;
  HBM traffic 1792 KB → 194.2 KB (**−89.2%**, 9.23× bandwidth)
- LOSO over all 13 stage names: every stage active; Stage VI (sleep) remains the largest
  single contributor at **46.92%**, new Stage IV (Tri-ISA bootstrap) **1.31%**,
  effective rank **102.29 / 128**

### 五维审计与复验

[本次五维审计日志](docs/operator_independence_2026-12-21.log)包含源码摘要（`76c31738…`，归档 SHA256 `37fc14c7…`）、模块路径、验证方式和 14 路数值结果。完整的验收条件与复现步骤见[算子条目文档](docs/OPERATOR_ISSUES.md)和[生产审查报告](docs/PRODUCTION_REVIEW.md)。

| 维度 | 本次结果 |
|---|---|
| 一 · 隔离导入 | 52/52 通过。22 个单文件和 30 个整族导入，共 43 个执行自检，其余 9 个仅导入 |
| 二 · 前向表示 | 14 路子空间秩为 14，非对角绝对余弦均值 0.0762，最大方差膨胀因子 1.74 |
| 三 · 输入梯度 | 秩为 14，最大方差膨胀因子 1.91 |
| 四 · 固定扰动 | 参数加 5 后，各路最大绝对输出差的最小值为 `8.1562e-02`。非对角为 0 源于独立求值，不能推断组合架构的导数 |
| 五 · 合成目标 | 四折完整模型 R² 为 0.9997。生成目标时去掉第 14 路的权重，删去这一路的 ΔR² 从 +0.04190906 变为 −8.61551986e-08。结论限于该特征恢复试验 |

```powershell
python -B hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py
python -B formal/verify_operator_goals.py --gates --coverage --half --scores --spin --archive docs/operator_independence_2026-12-21.log
```

早期 [15 条隔离记录](docs/operator_independence_audit.log) 与 [13 条标准输出记录](docs/operator_independence_kernel_stdout.log) 保留作历史参考。两份旧记录不覆盖当前清单。此前的[云端审计入口](https://www.kaggle.com/code/redmingwei/hetero-moe-operator-independence)使用固定提交，可能需要访问权限。

## Notes

- This repository holds the **original version** of the operator library. Adapted copies
  used inside [hetero-moe](https://github.com/Microbiosis/hetero-moe)
  (`research/aligner/v62_dimension_projection_space/`) are modified for that project
  and are maintained there.
- `hybrid_moa_vl_operator_suite/` organizes all **52** implementation modules + **1** audit module + **27** `__init__.py` initializers + **1** `__main__.py` entry (**81** `.py` files, **71,588** lines) into **26** subpackages (22 single-operator folders, `payload/`, `spin_chirality/`, `schrodinger_wpdu_operators/`, and `audit/`) with strict subpackage import paths (no legacy flat module aliases). The two architecture blueprint PNGs (`unified_6stage_11domain_architecture_blueprint.png` and `unified_7stage_12domain_architecture_blueprint.png`) reside under `docs/assets/`.
- `docs/payload/` matches upstream `e:\病毒算子`, and the modules inside
  `hybrid_moa_vl_operator_suite/` apply dual-mode (`if __package__:`) imports, explicit
  collision-free `__all__`, and kwargs parameterization without mutating `sys.path` or
  module globals. The files added for repository infrastructure are `smoke_test.py`,
  `README.md`, `NOTICE`, `.gitignore` and the files under `docs/`.
- `docs/VERIFICATION_MATRIX.md` is the per-operator verification matrix: what each
  operator's self-test covers, the measured numbers, and which figures are
  analytic models rather than measurements.
- [算子问题清单与复验记录](docs/OPERATOR_ISSUES.md) 记录 13 项问题、修复、实测结果及对应的 Lean 形式化目标。
- [算子验证缺口与补充复验](docs/OPERATOR_VERIFICATION_GAPS.md) 列出半精度回退条件、方向导数上界、自检反例和修复后的复验方法。
- `docs/OPERATOR_MAP.md` classifies all operators by their token-mixing mechanism
  (the criterion for whether an operator is still a Transformer variant).
- `docs/TAXONOMY_AUDIT.md` audits an external taxonomy write-up of this architecture
  claim by claim against the code (which claims hold, which are overstated, and what
  the write-up missed).
- Import-mode history, for the record: v2 of the archive imported 20 symbol names that
  did not exist, and v3 imported a Triton kernel name that only exists when Triton is
  absent; both were fixed upstream in the current archive (`if __package__:` dual-mode
  imports, and the megakernel exposed under both names in every environment).

## License

[Apache License 2.0](LICENSE) — Copyright 2026 Microbiosis.

Provenance: written to specifications provided by the copyright holder, with
implementation assistance from Google Gemini. Per-module license headers were
deliberately not inserted so the operator files stay byte-identical to the shipped
archive; the repository-level `LICENSE` applies to every file here. Apache-2.0 §3
grants patent rights with defensive termination; §6 grants no trademark rights.
