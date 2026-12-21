# 算子清单与区分

本包共 **52 个算子/内核模块**（外加 1 个五维审计文件、27 个 `__init__.py` 与 1 个 `__main__.py`，组织为 26 个子包，合计 81 个 `.py`，**71,588 行**），包导出 **531 个符号**，内含 **168 个 `@triton.jit` 定义**。各条目的实际变更与验收方式见[算子问题清单](OPERATOR_ISSUES.md)。

编排层 `unified_hybrid_moa_architecture.py` 已于 2026-11-10 删除，**各算子/族按独立子目录组织，跨族零依赖**，可单模块（或 `payload/`、`spin_chirality/` 整族）拷出独立运行，也可通过包顶层或规范子包路径自行组合。

下表按 **token 间信息通路**（即算子在序列维度上如何混合信息）分类，这是判断「是否仍是 Transformer」的唯一判据。

> **第一性原理重构说明**：以下 A1（7 个）、A2（3 个）、D（2 个）全部 12 个领域模块均在**100% 保留原有旧类向后兼容**的同时，新增了**真正的非 Transformer 第一性原理算子块**（连续 ODE/DDE/PDE 扫描、CPTP Lindblad 通道、收缩映射隐式不动点 IFT、4 智能体变分自由能星型图 Crank-Nicolson、以及 Wake-Sleep CLS 持续学习），配备持久化片上 SRAM Triton 前反向核。部分参数梯度仍由原子加法归约，确定性以逐项复验结果为准。

---

## A1  旧版全 L×L 注意力 + 机制偏置 ／ 新版第一性原理连续动力学（7 个）

旧类为 `softmax(q·k^T/√d + bias)·v`；**新增的第一性原理块完全无 softmax / 无 $L\times L$ 注意力，结构上不再是 Transformer**。

| 文件 | 行数 | 旧类机制 → 新第一性原理块 |
|---|---|---|
| `baryogenesis_parity_operators/baryogenesis_parity_operators.py` | 2,385 | 宇称破缺 / Sphaleron → **`ChiralBoltzmannBaryogenesisBlock`**（Sakharov 手性 Boltzmann 输运；含 7 元组流式步数续算） |
| `supermembrane_spacetime_operators/supermembrane_spacetime_operators.py` | 2,474 | 11D 超膜 DBI / RSKK → **`SymplecticRelativisticBraneBlock`**（相对论 DBI 膜辛 Störmer-Verlet） |
| `quantum_tidal_operators/quantum_tidal_operators.py` | 2,414 | WKB 隧穿 / 潮汐张量 → **`SplitStepSchrodingerTidalBlock`**（1+1D 含时 Schrödinger 二阶 Strang 幺正分裂步） |
| `quantum_resource_phasing_operators/quantum_resource_phasing_operators.py` | 2,302 | DQI 块门控 / 1/R(ε) → **`LindbladBlochResourceBlock`**（CPTP GKSL 通道：$SU(2)$ Rodrigues + GADC + PDC） |
| `spinal_cord_pathway_operators/spinal_cord_pathway_operators.py` | 2,213 | 背角门控 / Renshaw → **`SpinalCPGReflexODEBlock`**（5 态 Matsuoka 半中枢 CPG + Ia + Renshaw + PAD ETD2-RK） |
| `corticospinal_chaotic_operators/corticospinal_chaotic_operators.py` | 2,579 | Pyragas 时滞 / 混沌轴 → **`DelayedCorticospinalChaoticODEBlock`**（连续环缓冲分数时滞 Pyragas DDE；含 3D 历史窗口续算） |
| `dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py` | 1,994 | Lanius 双模 / DPDR → **`CorticolimbicBistableMemoryBlock`**（Wilson-Cowan 双稳态 $(A,C,S)$ + 4 隔室记忆） |

## A2  旧版潜锚点注意力（R≪L）／ 新版第一性原理动力学与隐式不动点（3 个）

旧类复杂度 $O(L\cdot R\cdot D)$；**新增的第一性原理块采用辛协方差演化、隐式牛顿不动点 IFT 与生成式回放持续学习，不再依赖潜锚点注意力**。

| 文件 | 行数 | 旧类机制 → 新第一性原理块 |
|---|---|---|
| `vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py` | 2,729 | 真空 ZPE / Casimir / Schwinger → **`GaussianQuantumOpticsZPEBlock`**（$Sp(2,\mathbb{R})$ 辛压缩协方差演化） |
| `sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py` | 2,325 | SHY / 类淋巴 / SWR / PGO → **`WakeSleepConsolidationOp`**（CA3 快记忆 + 生成梦境回放 CLS 持续学习） |
| `cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py` | 3,347 | Tri-ISA CPU + SIMT GPU → **`ImplicitFixedPointRooflineBlock`**（SRAM 2D Newton 不动点 + $O(1)$ IFT + 实时 Roofline） |

## B   递推状态 / 不动点（1 个）

`q(t) = T(q(t-1), x(t))`，无 softmax、无 q·k^T。**结构上不是 Transformer。**

| 文件 | 行数 | 机制 |
|---|---|---|
| `nbsc_omega_operator/nbsc_omega_operator.py` | 531 | 42 神经元脉冲 + 202 延迟边 + 肌骨闭环（已补全 `HAS_TORCH` 无 torch 可导入保护） |

## P   载荷算子族（宿主是模型，不是细胞）（9 个）

**方向变更**：原先的细胞级病毒算子（DNA 状态机 / HIV-1）已被取代，收在上游 `legacy/bio/`。
新框架把宿主看作**一个算子/模型实例**，病原是**能改写它输入或参数的载荷**：非负密度、
每步一次不动点、带计量（放大）与门控的边 —— 同一套骨架，五层 + 三段投递链路。

| 文件 | 行数 | 层 | 机制 |
|---|---|---|---|

**这一族集中置于 `payload/` 子包并共用 `payload_core` 底座**，族内采用 `if __package__:` 双模式导入（包形态走相对导入，单独整族运行走顶层导入）；严格采用规范子包路径（`hybrid_moa_vl_operator_suite.payload.*`），不保留顶层扁平别名；`__init__.py` 不向 `sys.path` 注入包目录，仅对缺失可选第三方依赖（`torch` / `triton` / `scipy`）跳过可选模块，并过滤 `main` 与同族重名动词避免包顶层命名空间碰撞；可变参数（`MODE` / `TRANSMISSION` / `GUARD_STRENGTH`）支持显式函数传参而非修改模块全局变量。
「兄弟依赖」检查不计族内互相引用；隔离测试整族拷贝。
设计文档见 `docs/payload/`（README / DESIGN / EVIDENCE / LIMITS）。


| `payload/viral_operator.py` | 328 | 核心 | 载荷算子核心：宿主是模型实例、病原是能改写其输入/参数的载荷；`ViralHostOperator` + `Edge` |
| `payload/payload_core.py` | 166 | 共用底座 | 载荷算子共用底座：饱和、7 种图、二分阈值、Shannon、判据打印 |
| `payload/viral_host_operator.py` | 217 | 宿主 | 宿主层：13 状态 / 23 边（含 `clearance`），9 条判据（无工具必死、有工具放大、清空上下文后由权重复活） |
| `payload/viral_ecology.py` | 221 | 生态 | 生态层：多株竞争 + 平台 + 桥，5 条判据 |
| `payload/viral_lineage.py` | 244 | 谱系 | 谱系层：可突变基因组 + 选择，6 条判据 |
| `payload/viral_recombination.py` | 233 | 重组 | 重组层：位点交换，3 条判据 |
| `payload/viral_spatial.py` | 251 | 空间 | 空间层：拓扑 → 阈值，3 条判据 |
| `payload/viral_channels.py` | 116 | 投递链路 | 投递链路：扇出/口径 → 临界成功率，4 条判据 |
| `payload/payload_survival.py` | 204 | 存活率 | 载荷存活率：切块→检索→截断，4 条判据 |

## C   快权重 Delta 规则（1 个）

`W(t) = γ·W(t-1) + η·outer(err, k)`，属 DeltaNet / TTT 谱系；γ、η 由输入生成（有选择性），但仍是串行 for 循环，未做 chunked 并行。

| 文件 | 行数 | 机制 |
|---|---|---|
| `local_self_modifying_operators/local_self_modifying_operators.py` | 2,246 | 有理 Hebbian + Delta-Oja 快权重（双支路，已消除线性层 4D 物化 OOM） |

## D   旧版逐 token 非线性 ／ 新版时序跨位置动力学（2 个）

旧类只处理单个 token；**新增的第一性原理块通过双隔室 FHN+STP 与星型图变分自由能流实现显式时序跨位置状态演化**。

| 文件 | 行数 | 旧类机制 → 新第一性原理块 |
|---|---|---|
| `neuro_nonlinear_operators/neuro_nonlinear_operators.py` | 2,106 | 树突 NMDA/shunting/FHN → **`TwoCompartmentDendriticFHNBlock`**（Verwer ROS2-W 双隔室电缆 + NMDA $\text{Mg}^{2+}$ + SRAM STP） |
| `tulpa_neuro_operators/tulpa_neuro_operators.py` | 1,972 | 多吸引子/TPJ 归因 → **`ActiveInferenceMultiAgentBlock`**（4 智能体二次变分自由能星型图 Crank-Nicolson Schur 补 + TPJ 贝叶斯归因） |

## E   纯卷积 / 块稀疏 MoA（1 个）

`moa_operators` 同时含**块稀疏 FlashAttention Triton 核**（跳过非激活块 HBM 读取，实测 777×–863× 提速）与 Conv1d 跨模态融合支路。

| 文件 | 行数 | 机制 |
|---|---|---|
| `moa_operators/moa_operators.py` | 2,414 | 跨模态 VL 融合 + 块稀疏 FlashAttention + MoE 路由（支持可选 `max_cache_len` 硬上限） |

## Triton 内核实现与模拟器（1 个）

`moa_triton_kernels/moa_triton_kernels.py` —— `moa_operators` 的 Triton 内核实现（4 个 `@triton.jit` 核 + 2 个 launcher）外加**逐 tile SRAM 模拟器** `TritonTileSimulator` 与带宽分析 `KernelOptimizationReport`。

它是**验证工具**，不是运行时依赖：与 `moa_operators` 互不 import，两者各自保持零兄弟依赖。

| 文件 | 行数 | 机制 |
|---|---|---|
| `moa_triton_kernels/moa_triton_kernels.py` | 800 | 跨模态 VL 双线性 fwd/bwd + 持久化 sparse-topk fwd/bwd megakernel；逐 tile 模拟器 |
## 基础设施（不参与独立性分析）（5 个）

全部 5 个模块均已升级为**可微 `nn.Module` + `torch.autograd.Function` + 前反向持久化 Triton 核**（全部 52 个 `@triton.jit` 核 100% 实装接线）。

| 文件 | 行数 | 机制 |
|---|---|---|
| `physical_wave_dynamics_operators/physical_wave_dynamics_operators.py` | 3,062 | Schwinger 波包 / 辛谐振 / 反应扩散 / DBI 膜（5 个 `nn.Module`，12 核全接线；NumPy 缓存快照与 `forward_with_context`） |
| `high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py` | 3,238 | Störmer-Verlet / CN-IMEX / RK2 / DBI（5 个 `nn.Module`，12 核全接线 + Roofline；NumPy 缓存快照与 `forward_with_context`） |
| `adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py` | 3,106 | $O(\sqrt{L}\cdot D)$ 分段检查点伴随（4 个 `nn.Module`，12 核全接线；NumPy 缓存快照与 `forward_with_context`） |
| `distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py` | 2,187 | Ring/Ulysses 序列并行伴随交接（`DistributedSequenceParallelModule` + 真实 `torch.distributed`，8 核全接线；NumPy 缓存快照与 `forward_with_context`） |
| `deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py` | 2,542 | 真实 $1/N$ ZeRO-3 分片 + SP P2P + 原生 GPU Triton 前反向（8 核全接线） |

## 扩展模型（不参与独立性分析）（16 个）

把既有架构（LLM 层次、相对论手性及格点规范理论）封装成算子与配套格点/谱验证层（`spin_chirality/` 共 15 个模块，涵盖 P1–P45 物理自检）。

| 文件 | 行数 | 机制 |
|---|---|---|
| `llm_hierarchy_operators/llm_hierarchy_operators.py` | 3,285 | 完整 LLM 计算层次六算子 × 六空间、零拷贝 5D GQA、静态 KV-Cache $O(1)$ 解码、掩码校验与带掩码批量 `generate()`、全真 bool 掩码保留 FlashAttention、14 个 `@triton.jit` 核 |
| `spin_chirality/operator.py` | 3,886 | 4 分量 Dirac 旋量单粒子传播子：真 SU(2) 手性规范（`"protocol"` / `"generator"` + 二阶 Strang 分裂）、零轴光滑指数 `su2_exp`、时变序列传播 `forward_sequence`、实数等变包装 `RealSpinChiralityOperator` 与闭式 `fit_chiral_procrustes` / `fit_su2_procrustes`；P1–P45 物理自检（最大残差 ≤ 9.58e-07）|
| `spin_chirality/lattice4d.py` | 409 | 3+1 维格点指标（P17）：FLSG 单瞬子背景的 Wilson–Dirac 指标（FFT–Schur 惯性法）；需 scipy |
| `spin_chirality/lattice1d.py` | 402 | 1+1D 色散/费米子倍增、Jackiw–Rebbi 畴壁零模、Peierls 规范场、海手征荷与 Landau–Zener 对产生（P22/P23/P25/P26/P28/P30） |
| `spin_chirality/fock.py` | 138 | 二次量子化 Fock 空间（反对易 / Pauli / Slater，P27） |
| `spin_chirality/schwinger.py` | 191 | 1+1D Schwinger 规范场反作用与等离子体频率（P31/P32） |
| `spin_chirality/kogut_susskind.py` | 80 | 高斯定律与弦张力禁闭 $\sigma=g^2/2$（P33） |
| `spin_chirality/ks_ed.py` | 137 | Kogut–Susskind 精确对角化与高斯定律投影（P34） |
| `spin_chirality/ks_basis.py` | 346 | `(mask, E)` 平移协变基、纯置换平移算符 $T$ 与动量扇区 Fourier 分解（P41） |
| `spin_chirality/ks_lanczos.py` | 449 | 矩阵自由 Lanczos 与质量隙连续极限（P35） |
| `spin_chirality/ks_mps.py` | 947 | MPS/DMRG 两格点扫描、正交激发态与电场关联（P36） |
| `spin_chirality/ks_photon.py` | 399 | 扭曲边界磁通 $\phi$ 下光子/弦态分辨与连通电场关联（P37） |
| `spin_chirality/ks_photon_weight.py` | 901 | 电场矩阵元、谱权重、动量分解与求和规则（P38） |
| `spin_chirality/ks_photon_mass.py` | 776 | 电场零模份额 $\kappa(n)$ 定位光子与 $m_\gamma$ 双外推（P39） |
| `spin_chirality/ks_dispersion.py` | 825 | 光子色散截距拟合与三种 $x\to 0$ 外推闭合判据（P40） |
| `spin_chirality/ks_omega.py` | 602 | `(mask, E)` 动量扇区光子色散 $\omega(k)$ 与二维有限尺寸联合外推（P42） |

---

<a id="wpdu"></a>
## 薛定谔波粒对偶算子族（6 个模块）

这六个模块按子包隔离，每个模块都有单独的数值自检。下表列出主要入口。

| 文件 | 行数 | 参考计算 | 训练或诊断入口 | 适用范围 |
|---|---:|---|---|---|
| `schrodinger_wpdu_operators/schrodinger_wpdu_operators.py` | 1,178 | `wave_particle_duality_loss` | `SchrodingerWPDUBlock` | 波函数演化、精确非零通道归一化与图文重建。图像高宽必须为分块边长的整数倍 |
| `schrodinger_wpdu_operators/hybrid_interleaved_operator.py` | 538 | `hybrid_interleaved_forward_np` | `HybridInterleavedBlock` | 按因果前缀能量选候选，同分优先较早位置。门控读出以独立块为单位约束能量 |
| `schrodinger_wpdu_operators/compositional_synergy_operator.py` | 1,182 | `compositional_synergy_step_np` | `CompositionalSynergyBlock` | 幺正演化、双随机混合、四种耗散模式和逐位置读出。随机轨迹的分支选择不参与求导 |
| `schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py` | 664 | `snn_lnn_hybrid_rollout_np` | `SNNLNNHybridBlock` | 硬门静默样本跳过稠密投影，输出每个时间前缀的能量不超过对应输入 |
| `schrodinger_wpdu_operators/riemannian_msa_diagnostics.py` | 651 | `pullback_metric_np` | `PullbackMSADiagnostic` | 对实输入的复输出同时计入实部和虚部，广义特征值仅依赖 NumPy |
| `schrodinger_wpdu_operators/cross_modal_semigroup.py` | 526 | `semigroup_step_np` | `CrossModalSemigroupLayer` | 跨模态 `U → D → Φ` 半群闭包与对齐度量；强制配对形状、FP32+ 矩阵指数、保留权重符号对齐、独立单边秩/方差与有限非负校验 |

## 三个正交分类维度

### 1. 是否可微 / 是否可训练

| 类别 | 模块 |
|---|---|
| 双精度/多精度 Triton + Eager 前反向全对拍（含 P1–P6 物理不变量与外部基准） | 全部 **12 个重构领域模块**（sleep / corticospinal / baryogenesis / quantum_tidal / supermembrane / vacuum_zpe / quantum_resource / spinal / dissociative_trauma / cpu_gpu_bootstrap / neuro_nonlinear / tulpa）+ `local_self_modifying` + `moa_operators` + 全部 **5 个基础设施模块** |
| 纯 PyTorch 自动微分（无手写反向） | **nbsc_omega_operator**（5 组参数全走 autograd） |
| 双后端三路对齐 | **llm_hierarchy** / **spin_chirality**（NumPy / Torch / Triton） |

### 2. Triton 定义与调用位置

按 Python 抽象语法树逐模块统计，整个算子包共有 168 个 `@triton.jit` 定义。其中 116 个在所属模块内有 `kernel[grid](...)` 形式的启动点，50 个仅有直接调用，另有 2 个未见调用。该统计只说明源码中存在对应调用，不能替代硬件运行验证。

| 定义数 | 模块（定义数 / 有调用的定义数） |
|---|---|
| 14 | `llm_hierarchy`（14/13 接线；保留旧向后兼容 `_flash_bwd_kernel`，运行时走零原子分裂反向 `_flash_bwd_dq`/`_flash_bwd_dkv`） |
| 13 | `quantum_resource`（13/13，含直接调用辅助函数 `_qrp_sinc`） |
| 12 | `physical_wave_dynamics`（12/12）、`high_order_pde_ode`（12/12）、`adaptive_checkpointed_adjoint`（12/12） |
| 9 | `spinal_cord`（9/9）、`dissociative_trauma`（9/9）、`tulpa`（9/9） |
| 8 | `cpu_gpu_bootstrap`（8/8）、`neuro_nonlinear`（8/8）、`distributed_sequence_parallel`（8/8）、`deepspeed_megatron_plugin`（8/8） |
| 6 | `quantum_tidal`（6/6）、`supermembrane`（6/6） |
| 5 | `moa_operators`（5/5）、`spin_chirality/operator`（5/4，未见调用 `_seq_fwd_kernel`） |
| 4 | `baryogenesis`（4/4）、`corticospinal`（4/4）、`sleep_subconscious`（4/4）、`vacuum_zpe`（4/4）、`local_self_modifying`（4/4）、`moa_triton_kernels`（4/4） |
| 0 | `nbsc_omega_operator` / `payload` 家族 9 件 / `spin_chirality` 其余 14 格点模块 / `audit` |

### 3. 机制属于哪个学科

| 学科 | 模块 |
|---|---|
| 量子场论 / 粒子物理 | vacuum_zpe、baryogenesis、supermembrane、quantum_tidal、quantum_resource、spin_chirality |
| 神经生理 | spinal、corticospinal、neuro_nonlinear、local_self_modifying、sleep、nbsc_omega |
| 精神医学 | dissociative_trauma、tulpa |
| 计算机体系结构 | cpu_gpu_bootstrap |
| 跨模态学习 / LLM | moa_operators、llm_hierarchy |
| 数值分析 | high_order_pde、adaptive_checkpointed |
| 分布式系统 | distributed_sequence_parallel、deepspeed_plugin |
| 载荷 / 对抗性输入（模型安全） | payload 家族 9 件 |

---

## 一句话总结

- **A1 7 个 + A2 3 个 + D 2 个（共 12 个领域模块）**：保留原有旧类 100% 向后兼容，同时每个模块均新增**真正非 Transformer 的第一性原理动力学/量子通道/隐式不动点/主动推理算子块**与零原子持久化 SRAM Triton 前反向核。
- **B 1 个 + C 1 个**：结构上非 Transformer（NBSC-Ω 脉冲肌骨闭环 + Delta-Oja 快权重）。
- **P 载荷算子族 9 个**：宿主是模型、病原是载荷，五层 + 三段投递链路（宿主层 13 状态 / 23 条默认边）；**不参与 token 混合**，是独立的方向变更（细胞级那条线已收进上游 `legacy/bio/`）。
- **E 1 个 + Triton 验证器 1 个**：`moa_operators`（块稀疏 FlashAttention + 跨模态 VL 融合）与 `moa_triton_kernels`。
- **基础设施 5 个 + 扩展模型 16 个**：5 个基础设施模块全部具备可微 `nn.Module` 与实装 Triton 核；16 个扩展模型覆盖完整 LLM 层次与自旋手性 P1–P45 格点规范验证层。

> 审计口径：`audit/operator_independence_verification.py` 的 **Dimension I 文件隔离覆盖全部 52 个算子/内核模块**（审计脚本自身不在其列表内，且 `spin_chirality/` 15 个模块、`payload/` 9 个模块和 `schrodinger_wpdu_operators/` 6 个模块各自按整族拷贝），**第二至第五维在 14 路算子上测量表示、梯度、固定扰动和合成目标恢复**（扩展模型与基础设施不参与，因为它们没有统一的参数化接口）。
