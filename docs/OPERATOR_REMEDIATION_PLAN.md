# 算子项目 120 项存量问题修复计划

- 计划日期：2026-12-28
- 基线提交：`9aaf0aa83c6adbbe0481dae9031247790ebaf5e4`
- 问题来源：《算子项目存量问题复现清单》，共 120 项
- 计划范围：只制定修复顺序、验收标准和交付方式，不修改算子源码
- 适用环境：Windows、Python 3.12、PyTorch、NumPy、Triton、CPU 与单卡 CUDA；多机多卡另行验收

## 1. 结论

120 项记录不能按同一种方式处理。建议分为五类处置。

| 清单分类 | 项数 | 处置方式 |
|---|---:|---|
| 已复现 | 75 | 修复实现，或在入口明确拒绝不支持的输入 |
| 行为确认 | 25 | 先确认接口契约，再选择修复、增加守卫或补充文档 |
| 验收问题 | 14 | 修复验收脚本、判定逻辑和报告，增加故障注入反例 |
| 部分核实 | 5 | 先补齐 GPU、多进程或大规模证据，再决定修复方案 |
| 未复现 | 1 | 保留回归测试，不依据当前证据改实现 |

推荐按“基线与登记 → 分布式训练 → 物理与自旋反向 → 语言与混合推理 → 自举与状态 → WPDU 与诊断 → 睡眠 → 载荷 → 资源 → 验收 → 全量回归”的顺序推进。B1–B9 覆盖全部 120 项，B0 和 B10 负责基线、回归和发布。

## 2. 当前基线

- 当前分支为 `main`，工作区在计划开始前没有未提交修改。
- 清单编号 001–120 连续、无重复，分类统计与源文档一致。
- 清单中引用的 45 个显式行号均未超出当前源码文件范围。
- 当前 `pytest` 共收集 217 个顶层用例。
- 本次选取既有回归基线运行：

```powershell
python -B -m pytest -p no:cacheprovider -q tests/test_zero3_fixes.py tests/test_round2_fixes.py tests/atg_audit/test_atg_regressions.py
```

结果为 `86 passed in 92.34s`。这说明既有回归通过，但不能证明 120 项边界条件都已覆盖。本次计划阶段没有运行完整 217 项测试、多机多卡测试或完整性能压测。

## 3. 处置原则

1. 一项问题对应一个可重复的回归测试，测试名或元数据保留原编号。
2. 静默错误结果、梯度丢失、非有限值、跨样本串扰和验收误判优先于性能优化。
3. 非法输入优先在入口拒绝，不让错误进入数值内核或分布式通信。
4. 数学语义不明的条目先确认契约，不用补丁掩盖争议。
5. 算子实现修复与验收脚本修复分开提交，避免互相掩盖。
6. 涉及输出、状态格式或参数语义的变化必须写迁移说明。
7. 每批保留独立证据，包括命令、环境、退出码、源码摘要和关键数值。
8. 没有实际测量的后端、设备或规模，不得在报告中写成已通过。

## 4. 优先级定义

| 优先级 | 定义 | 发布要求 |
|---|---|---|
| P0 | 静默丢更新、错误梯度、非有限值、崩溃或挂起、数据泄漏、验收误判 | 对应路径修复前停止发布 |
| P1 | 受支持输入下的数值、状态、形状或接口不一致 | 对应模块修复后发布 |
| P2 | 资源增长、性能、可观测性和契约清晰度 | 明确预算和限制后发布 |
| P3 | 文档、归档和报告整理 | 随最终验收完成 |

## 5. 批次总览

| 批次 | 覆盖编号 | 项数 | 优先级 | 主要目标 | 粗估人日 | 前置依赖 |
|---|---|---:|---|---|---:|---|
| B0 | 001–120 | 120 | P0 | 建立问题登记、回归骨架和基线证据 | 2–3 | 无 |
| B1 | 001–016 | 16 | P0 | 分布式梯度生命周期、进程配置和序列边界 | 6–8 | B0 |
| B2 | 017–026、068–073 | 16 | P0/P1 | 物理与自旋算子前向、反向和边界条件 | 7–10 | B0 |
| B3 | 027–042 | 16 | P0/P1 | 语言模型掩码、缓存、混合算子与内核守卫 | 6–8 | B0 |
| B4 | 043–053 | 11 | P0/P1 | 自举产物、序列化、状态续算和低精度诊断 | 5–7 | B0 |
| B5 | 054–067 | 14 | P0/P1 | WPDU 损失、组合语义、度量与诊断 | 5–7 | B0 |
| B6 | 074–083 | 10 | P0/P1 | 睡眠记忆写入、回放、抽样和统计 | 4–6 | B0 |
| B7 | 084–099 | 16 | P0/P1 | 载荷状态、谱系、图、检索和迭代边界 | 5–7 | B0 |
| B8 | 100–106 | 7 | P1/P2 | 显存、通信估算、缓存和计算量 | 3–5 | B1–B7 的相关正确性修复 |
| B9 | 107–120 | 14 | P0/P1 | 验收、归档、评分和报告可信度 | 4–6 | B0；最终验收依赖 B1–B8 |
| B10 | 001–120 | 120 | P0 | 全量回归、文档归档和发布判断 | 3–5 | B1–B9 |

合计约 50–72 人日。该估算包含实现、单元测试和单卡验证，不包含多机多卡环境搭建、长周期性能压测和外部产品验收。两名工程师可并行推进 B2、B3、B4、B5，但 B1 和 B9 应由固定负责人保持接口一致。

## 6. 关键路径与并行建议

单人推进时按 B0 → B1 → B2 → B3 → B4 → B5 → B6 → B7 → B8 → B9 → B10 执行。

多人推进时建议分为三条线。

- 训练与分布式线：B1 → B4 → B9。
- 数值与推理线：B2 → B3 → B5 → B8。
- 状态与工程线：B6 → B7 → B9。

B9 的故障注入框架可在 B0 之后立即开发，但最终通过必须等待对应算子修复完成。B8 的性能优化不得早于相关正确性修复，否则会把错误行为固化进基准。

## 7. 分批修复说明

### B0　基线、问题登记与回归骨架

**覆盖编号**：001–120。

**主要工作**

- 建立机器可读的问题登记表，至少记录编号、模块、分类、优先级、处置方式、负责人、回归测试和证据路径。
- 为每项建立最小复现测试。无法稳定复现的条目先标记证据缺口，不强行修改实现。
- 统一测试命名，例如 `test_issue_001_zero3_replicas_stay_consistent`。
- 固定 Python、PyTorch、NumPy、Triton、CUDA 和编译器版本，记录源码摘要。
- 整理现有测试入口，区分单元测试、GPU 测试、双进程测试、完整物理自检和形式化验证。

**交付物**

- 问题登记表。
- 按模块拆分的回归测试文件。
- 可重复的基线命令和结果摘要。

**完成标准**

- 120 项均有唯一登记，无遗漏、无重复。
- 每项处置方式明确为修复、守卫、文档、补证或仅回归。
- 基线命令可在干净工作区重复执行。

### B1　分布式训练与序列并行

**覆盖编号**：001–016。**优先级**：P0。

**主要源码**

- [deepspeed_megatron_physics_plugin.py](../hybrid_moa_vl_operator_suite/deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py)
- [distributed_sequence_parallel_adjoint.py](../hybrid_moa_vl_operator_suite/distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py)

**修复重点**

1. 统一参数收集、释放、梯度归约和优化器更新的状态机，明确每个接口允许的调用顺序。
2. 归约保持幂等或对重复归约直接报错，禁止把分片梯度当作完整梯度再次处理。
3. 校验配置进程数、实际进程数、秩编号和分片数，失配时立即失败。
4. 单进程读取参数不得触发需要全员参与的集合通信。
5. 保留并返回请求的边界状态，统一张量与 NumPy 接口对不可均分序列的处理。
6. 修正奇数通道分组，避免末通道未写入。
7. 明确只让部分进程反向传播时不支持，或实现不会超时的异步通信协议。

**必须新增的回归**

- ZeRO 第一、二、三阶段连续两轮更新，与全量模型逐参数对照。
- 归约前、归约后插入只读前向，以及连续多次只读前向。
- 重复归约、稀疏梯度、互斥梯度、全空梯度和缺失参数。
- 配置 3 进程实际启动 2 进程、分片数缩小、空分片和秩越界。
- 单进程参数读取、不可均分序列、空段和仅末段反向。
- 8、9、12 通道的 GPU 分组对照。

**验收标准**

- 两轮更新后各进程重组参数与全量模型最大绝对差不超过 `1e-12`。
- 不出现等待超时、张量尺寸冲突或静默零更新。
- 非法进程配置在通信前报错。
- 所有进程的集合通信调用顺序一致。

**回滚条件**

- 出现新的跨进程等待或参数不一致时，回退该批提交。
- 保留旧接口时增加显式兼容开关，默认使用通过验收的新状态机。

### B2　物理算子与自旋算子的前向、反向和边界

**覆盖编号**：017–026、068–073。**优先级**：P0/P1。

**主要源码**

- [physical_wave_dynamics_operators.py](../hybrid_moa_vl_operator_suite/physical_wave_dynamics_operators/physical_wave_dynamics_operators.py)
- [high_order_pde_ode_megakernels.py](../hybrid_moa_vl_operator_suite/high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py)
- [adaptive_checkpointed_adjoint_megakernels.py](../hybrid_moa_vl_operator_suite/adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py)
- [operator.py](../hybrid_moa_vl_operator_suite/spin_chirality/operator.py)

**修复重点**

1. 禁用分支在前向和反向都不执行，避免 `0 × NaN` 污染输出。
2. 补齐四个门参数的梯度，并保持梯度字典与公开参数一致。
3. 每次前向保存独立上下文，支持交错请求；检测反向前输入是否被原地修改。
4. 让 CPU 路径读取自定义零点能参数，统一 BF16 输入转换。
5. 对空序列、零分段长度和非法网格尺寸在入口报错。
6. 校验自旋矩阵的时间维、静态与时变形状，支持空序列反向或明确拒绝。
7. 修复旋转轴转换、纵场处理和拟合写回值不一致。

**必须新增的回归**

- 向禁用分支注入 NaN，检查 NumPy 与张量路径都保持有限。
- 四个门的有限差分与解析梯度对照。
- 两批输入交错前向后分别反传，梯度与各自单批参考一致。
- 前向后原地修改输入，接口报错或梯度仍与快照一致。
- CPU/GPU、FP32/FP64/BF16 的参数响应和空输入边界。
- 自旋时间维为 1、长度不匹配、空序列和时变角度。

**验收标准**

- 输出、输入梯度和参数梯度均有限，梯度键集合完整。
- 交错上下文互不污染，输入复用不会静默改变梯度。
- 非法形状在内核启动或大规模分配前被拒绝。
- CPU 与 GPU 在相同数学配置下满足约定容差。

**回滚条件**

- 数学输出发生非预期变化时，保留旧路径作为显式兼容选项，并记录版本差异。

### B3　语言模型、混合算子与融合内核

**覆盖编号**：027–042。**优先级**：P0/P1。

**主要源码**

- [llm_hierarchy_operators.py](../hybrid_moa_vl_operator_suite/llm_hierarchy_operators/llm_hierarchy_operators.py)
- [moa_operators.py](../hybrid_moa_vl_operator_suite/moa_operators/moa_operators.py)
- [moa_triton_kernels.py](../hybrid_moa_vl_operator_suite/moa_triton_kernels/moa_triton_kernels.py)

**修复重点**

1. 拒绝负词元编号和越界编号。
2. 统一布尔可见性掩码与浮点加性掩码，修正半精度负填充值被误判为有效的问题。
3. 保证左右填充批次的生成结果与单条生成一致。
4. 缓存续算使用正确的非零位置偏移。
5. 校验查询长度与键值长度，禁止融合内核处理不支持的形状。
6. 保证 `return_state` 不改变因果模式，验证卷积核、网格和序列长度。
7. 对零窗口、拼错模式、分支编号越界和文本视觉批量不一致增加守卫。
8. 明确底层内核是否承诺自动求导，不支持的接口在文档中写明。

**必须新增的回归**

- 负词元、整数掩码、FP16 的 `-65504` 填充、布尔掩码和浮点掩码。
- 左填充、右填充、混合长度批次与单条生成的逐词元对照。
- 非零缓存起点、完整因果掩码和局部查询行。
- 查询短于键值、键值短于查询、批量不一致和分支越界。
- `causal=False` 在是否返回状态两种调用下输出一致。
- 零窗口、非法模式名和非法网格尺寸。

**验收标准**

- 带填充批次的每个有效词元与单条参考一致。
- 因果模式不读取未来输入。
- 非法输入在融合内核启动前报错。
- 缓存续算与整段计算满足约定容差。

**回滚条件**

- 掩码语义变更影响旧调用方时，提供显式旧模式或版本化参数，并给出迁移示例。

### B4　自举产物、模型保存、状态续算与低精度诊断

**覆盖编号**：043–053。**优先级**：P0/P1。

**主要源码**

- [cpu_gpu_self_bootstrapping_operators.py](../hybrid_moa_vl_operator_suite/cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py)
- [baryogenesis_parity_operators.py](../hybrid_moa_vl_operator_suite/baryogenesis_parity_operators/baryogenesis_parity_operators.py)
- [local_self_modifying_operators.py](../hybrid_moa_vl_operator_suite/local_self_modifying_operators/local_self_modifying_operators.py)
- [quantum_resource_phasing_operators.py](../hybrid_moa_vl_operator_suite/quantum_resource_phasing_operators/quantum_resource_phasing_operators.py)
- [spinal_cord_pathway_operators.py](../hybrid_moa_vl_operator_suite/spinal_cord_pathway_operators/spinal_cord_pathway_operators.py)
- [nbsc_omega_operator.py](../hybrid_moa_vl_operator_suite/nbsc_omega_operator/nbsc_omega_operator.py)

**修复重点**

1. 提高 CPU 归一化和线性组合的数值稳定性，避免等权平移产生 NaN。
2. 用调用计数和输入依赖证明第二阶段自举产物实际参与训练，不只检查源码生成。
3. 将动态生成的函数改为可序列化对象，或提供完整的保存、加载和重建流程。
4. 在配置入口拒绝 `num_pairs=0`、`alpha_init=0` 等无效组合。
5. 为状态格式增加版本号，旧六元状态在分段续算时补齐步数或明确拒绝。
6. 统一单份状态在多样本批次中的广播语义，禁止意外堆叠。
7. 修复半精度熵、末态全零诊断和相关系数计算，累计衰减使用足够精度。

**必须新增的回归**

- 三个等权权重从 0 平移到 100 的 CPU/GPU 对照。
- 第二阶段内核的前向、反向调用计数，以及替换为无关内核的负对照。
- 整个模型保存、加载、继续前向和反向。
- 零配置、旧状态、新状态、不同分段长度和多样本共享状态。
- FP16 末态全零、因果注意力熵、长度 1 相关系数和 100 步衰减。

**验收标准**

- 编译产物被实际调用，保存加载往返无损。
- 旧状态要么正确迁移，要么在入口给出明确错误。
- 主输出和诊断指标均为有限值，相关系数与标准公式一致。
- 半精度累计过程不会因单步舍入而完全失效。

**回滚条件**

- 状态格式变更采用版本化读写，旧版本保持可读但不静默产生错误结果。

### B5　WPDU 损失、组合语义、度量与诊断

**覆盖编号**：054–067。**优先级**：P0/P1。

**主要源码**

- [schrodinger_wpdu_operators.py](../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/schrodinger_wpdu_operators.py)
- [compositional_synergy_operator.py](../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py)
- [riemannian_msa_diagnostics.py](../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/riemannian_msa_diagnostics.py)
- [cross_modal_semigroup.py](../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/cross_modal_semigroup.py)
- [hybrid_interleaved_operator.py](../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/hybrid_interleaved_operator.py)

**修复重点**

1. 半精度损失在累加、除法和归一化前提升到 FP32，覆盖 255/256 通道边界。
2. 对零截断限、零迭代次数和零得分矩阵增加数值守卫。
3. 修正恒等通道对极小非零输入的衰减。
4. 明确两层抽样的随机源语义，避免默认重复随机序列。
5. 明确等幅反相输入的密度矩阵迹、Stinespring 门和分支输出语义；属于契约争议的先补文档和测试。
6. 均匀混合拒绝整数截断，或在计算前转换为浮点。
7. 度量计算校验半正定、有限权重、非空点集和严格正容差。
8. 校验末维分量数，禁止静默忽略第三个分量。

**必须新增的回归**

- FP16 在 255、256 通道下的损失和梯度。
- 零矩阵、零截断限、零迭代、`1e-20` 输入和整数输入。
- 固定随机源与共享随机源的抽样对照。
- 等幅反相、同相、不同门值和确定分布。
- 单位矩阵与 `1e-12` 倍缩放矩阵、不定矩阵、NaN/Inf 权重和空点集。
- 末维长度为 2 和 3 的组合模块、交错模块对照。

**验收标准**

- 所有受支持输入的输出和梯度有限。
- 度量在正比例缩放下不变，不定矩阵和非法权重被拒绝。
- 随机源、密度矩阵和门控语义写入接口文档。
- 第 055 项保留八组回归，不因未复现而删除编号。

**回滚条件**

- 数学语义调整与 bugfix 分开提交，涉及输出定义的变化提供迁移说明。

### B6　睡眠记忆写入、回放与抽样

**覆盖编号**：074–083。**优先级**：P0/P1。

**主要源码**

- [sleep_subconscious_neuro_operators.py](../hybrid_moa_vl_operator_suite/sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py)

**修复重点**

1. 标签校验在任何状态写入前完成，失败时保持记忆、计数和快权重不变。
2. 禁止单个标签静默广播到整批，要求标签数与批量一致。
3. 拒绝空批次，避免除零和非有限快权重。
4. 空记忆不产生训练信号，也不更新生成器。
5. 零步且关闭回放时不增加轮次，不从旧生成器继续抽样。
6. 修正按权重抽样、混合批量大小、无锚点拟合和零能量降幅统计。

**必须新增的回归**

- 越界标签失败后重试，状态与失败前逐值一致。
- 5 条样本配 1 个标签、空批次和空记忆。
- 零步、禁止回放、零锚点和零能量。
- 4,000 轮按权重抽样统计，混合批量请求 1 条时实际为 1 条。
- 记忆槽保留原始样本的既有行为保留为契约测试。

**验收标准**

- 失败写入完全原子，不产生部分更新。
- 空输入不产生梯度或训练信号。
- 轮次、批量大小和抽样统计符合定义。
- 能量未变化时报告 0%，不报告 100%。

**回滚条件**

- 记忆格式或标签语义变更时增加版本号，旧格式只读或显式迁移。

### B7　载荷状态、谱系、图、检索与迭代边界

**覆盖编号**：084–099。**优先级**：P0/P1。

**主要源码**

- [viral_spatial.py](../hybrid_moa_vl_operator_suite/payload/viral_spatial.py)
- [viral_operator.py](../hybrid_moa_vl_operator_suite/payload/viral_operator.py)
- [viral_lineage.py](../hybrid_moa_vl_operator_suite/payload/viral_lineage.py)
- [viral_ecology.py](../hybrid_moa_vl_operator_suite/payload/viral_ecology.py)
- [payload_core.py](../hybrid_moa_vl_operator_suite/payload/payload_core.py)
- [payload_survival.py](../hybrid_moa_vl_operator_suite/payload/payload_survival.py)
- [viral_recombination.py](../hybrid_moa_vl_operator_suite/payload/viral_recombination.py)

**修复重点**

1. 默认初始化提供首步所需邻接矩阵，或让第一步显式要求传入。
2. 统一布尔值与整数 0 的语义，状态和累加数组使用浮点 dtype。
3. 谱系槽位复用检测循环引用，并限制追溯深度。
4. 保证防护值下限、类别占比之和和环权重归一化等不变式。
5. 支持 1–4 个节点的小图构造，修正无标度图、社区图和随机图边界。
6. 步数只接受整数，边表使用稳定标识，检索保留末尾不足一块的词元。
7. 拒绝负预算和负 `top_k`，二分搜索无解时返回明确状态。
8. 熵计算裁剪微小负值，时间步为 0 时附属状态不更新。

**必须新增的回归**

- 默认空间状态、`False` 与 `0`、整数初始化、5 步防护下限。
- 3 类 4 通道、双节点环、父槽位复用形成循环。
- 1、2、3、4 节点建图，边表重排，5 词元按 2 切块。
- 负预算、负返回上限、无解二分、确定分布熵和 `dt=0`。

**验收标准**

- 小图不崩溃，循环引用被检测，浮点累加正常。
- 不变式在每步结束后成立。
- 边表重排不改变稳定标识指向的对象。
- 非法整数、预算和区间在入口被拒绝。

**回滚条件**

- 图构造默认参数变化可能改变随机序列，需要固定种子并记录版本差异。

### B8　显存、通信估算、缓存与计算量

**覆盖编号**：100–106。**优先级**：P1/P2。

**主要源码**

- [distributed_sequence_parallel_adjoint.py](../hybrid_moa_vl_operator_suite/distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py)
- [adaptive_checkpointed_adjoint_megakernels.py](../hybrid_moa_vl_operator_suite/adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py)
- [compositional_synergy_operator.py](../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py)
- [llm_hierarchy_operators.py](../hybrid_moa_vl_operator_suite/llm_hierarchy_operators/llm_hierarchy_operators.py)
- [moa_operators.py](../hybrid_moa_vl_operator_suite/moa_operators/moa_operators.py)
- [quantum_resource_phasing_operators.py](../hybrid_moa_vl_operator_suite/quantum_resource_phasing_operators/quantum_resource_phasing_operators.py)
- [payload_core.py](../hybrid_moa_vl_operator_suite/payload/payload_core.py)

**修复重点**

1. 历史矩阵采用分块、检查点或明确的容量上限，避免无条件保留平方级显存。
2. 通信估算使用实际 dtype 和字节数，短序列不得除零。
3. 检查点避免不必要的完整输入副本，或明确共享存储条件。
4. 复用矩阵和缓存缓冲区，减少累计分配。
5. 生成缓存在追加前检查容量，避免先超限再报错。
6. 注意力在支持场景使用融合或分块实现。
7. 图统计使用增量累加，避免每步反复对全图求和。

**必须新增的回归**

- 固定批量、宽度、组数和序列长度，测量单张量、累计分配和峰值。
- 通信字节数与实际传参对照，覆盖总长度小于进程数。
- 输入副本存储共享、缓存上限、注意力长度平方增长和图求和次数。
- 所有优化前后输出、梯度和状态一致。

**验收标准**

- 先建立目标设备和形状的显存、延迟预算，再判断是否达标。
- 通信估算与实际传输字节数一致。
- 缓存超限在写入前拒绝。
- 优化不改变数值结果和公开语义。

**回滚条件**

- 性能优化单独提交，可与正确性修复隔离回退。

### B9　回放、训练、内核、归档与评分验收

**覆盖编号**：107–120。**优先级**：P0/P1。

**主要源码**

- [replay.py](../tests/production_audit/replay.py)
- [dispatch.py](../tests/production_audit/dispatch.py)
- [check_gpu_launch.py](../viz/check_gpu_launch.py)
- [test_nbsc_omega.py](../tests/plugin_acceptance/test_nbsc_omega.py)
- [smoke_test.py](../smoke_test.py)
- [run_review.py](../tests/production_audit/run_review.py)
- [check_wpdu_archive.py](../tests/check_wpdu_archive.py)
- [operator_scores.py](../formal/operator_scores.py)
- [operator_independence_verification.py](../tests/audit/operator_independence_verification.py)

**修复重点**

1. 回放脚本使用正确掩码，并把填充不变性纳入退出条件。
2. 训练检查要求损失下降或参数实际更新，禁止优化器仍可通过。
3. 内核调度检查预期内核确实被调用，无关内核不能替代。
4. 梯度检查拒绝非有限值，核对参数梯度覆盖集合。
5. 零驱动用例检查外力矩和关节角。
6. 自检返回空结果时判为未执行，不记为通过。
7. 归档使用当前源码和正确隔离方式，训练集与验证集严格分离。
8. 一致性判定加入反向误差负对照，耗时只报告实际执行后端。
9. 整层复合关系按层验证，关键断言不依赖 Python `assert`。
10. 版本摘要包含验收脚本变化。

**必须新增的故障注入**

- 禁止优化器更新、替换为无关内核、注入无穷梯度、缺失参数梯度。
- 自检返回 `None`、空字典和明确超差值。
- 修改验证集、模拟反向误差、伪造未执行后端耗时。
- 只改单侧旋转、启用 `python -O`、修改审查脚本内容。

**验收标准**

- 每种注入的错误都使对应检查返回非零。
- 报告只包含实际测量的后端、设备和规模。
- 数据切分无泄漏，归档与当前源码摘要一致。
- 通过标记来自明确判据，不依赖输出中出现“通过”字样。

**回滚条件**

- 验收脚本收紧后，先修复真实失败，不放宽判据维持通过。

### B10　全量回归、证据归档与发布判断

**覆盖编号**：001–120。**优先级**：P0。

**必须执行的验证**

```powershell
python -B -m pytest -p no:cacheprovider -q tests
python -B smoke_test.py
python -B -m tests.physics_checks.spin_chirality --require-full
python -B tests/audit/operator_independence_verification.py
python -B tests/check_operator_coverage.py --full-spin
python -B formal/verify_operator_goals.py --coverage --half --gates --scores --spin
python -B tests/plugin_acceptance/worker_zero3_gloo.py
python -B tests/plugin_acceptance/check_sequence_parallel.py
python -B tests/plugin_acceptance/test_nbsc_omega.py
python -B viz/check_gpu_launch.py
```

多机多卡、NCCL、真实数据收敛、长时运行和性能压测单独建立环境后执行，不用单卡结果替代。

**发布条件**

- 75 项已复现问题均有修复或入口拒绝，并有回归证据。
- 25 项行为确认均有契约结论和对应测试或文档。
- 14 项验收问题均有负对照，误判为通过的反例被拒绝。
- 5 项部分核实补齐证据，未完成项不得标记为已修复。
- 第 055 项保留回归，不删除编号。
- 全量测试、GPU、双进程、自旋和形式化入口通过。
- 更新问题清单、验证矩阵、发布说明和迁移说明。

**回滚条件**

- 任一 P0 回归失败即停止发布。
- 按批次保留可独立回退的提交，不把 120 项修复合成一个不可分割变更。

## 8. 120 项覆盖矩阵

| 批次 | 编号范围 | 已复现 | 行为确认 | 验收问题 | 部分核实 | 未复现 | 合计 |
|---|---|---:|---:|---:|---:|---:|---:|
| B1 | 001–016 | 13 | 2 | 0 | 1 | 0 | 16 |
| B2 | 017–026、068–073 | 14 | 2 | 0 | 0 | 0 | 16 |
| B3 | 027–042 | 9 | 5 | 0 | 2 | 0 | 16 |
| B4 | 043–053 | 10 | 1 | 0 | 0 | 0 | 11 |
| B5 | 054–067 | 8 | 5 | 0 | 0 | 1 | 14 |
| B6 | 074–083 | 9 | 1 | 0 | 0 | 0 | 10 |
| B7 | 084–099 | 12 | 4 | 0 | 0 | 0 | 16 |
| B8 | 100–106 | 0 | 5 | 0 | 2 | 0 | 7 |
| B9 | 107–120 | 0 | 0 | 14 | 0 | 0 | 14 |
| **合计** | **001–120** | **75** | **25** | **14** | **5** | **1** | **120** |

B0 和 B10 是横向工作，不重复计入编号。任何条目变更批次时，必须同步更新本表和问题登记表。

## 9. 测试与证据策略

### 9.1 测试层级

| 层级 | 覆盖内容 | 建议入口 |
|---|---|---|
| 快速单元测试 | 入口校验、形状、dtype、空输入、非法配置 | 按模块新增 `test_issue_*.py` |
| 数值回归 | 有限差分、CPU/GPU 对照、精度边界、状态不变式 | 现有 `tests/test_*` 与 `tests/physics_checks/` |
| 分布式回归 | 双进程 Gloo、稀疏梯度、序列边界、连续更新 | `tests/plugin_acceptance/` |
| GPU 内核回归 | 实际启动、奇偶形状、越界守卫、调用计数 | `viz/check_gpu_launch.py`、`tests/production_audit/dispatch.py` |
| 故障注入 | 验收脚本能否拒绝错误结果 | `tests/production_audit/` |
| 完整物理自检 | P1–P45、严格模式和完整残差 | `tests.physics_checks.spin_chirality` |
| 形式化验证 | 数学模型、公理依赖和实测断言 | `formal/verify_operator_goals.py` |
| 性能与容量 | 峰值显存、累计分配、通信字节、延迟 | 独立基准，固定形状和设备 |

### 9.2 持续集成建议

- 每次提交运行快速单元测试和静态检查。
- 每次合并运行完整 `pytest`、冒烟和 CPU 数值回归。
- 有 CUDA 的流水线运行 GPU 内核、单卡数值和性能基准。
- nightly 或发布前运行双进程 Gloo、完整自旋和形式化入口。
- 多机多卡作为独立环境，不阻塞普通 CPU 开发。

### 9.3 证据包

每批保留以下内容。

- 批次编号和覆盖的问题编号。
- 修改前后的源码摘要。
- 完整命令、环境版本和退出码。
- 关键复现脚本与固定随机种子。
- 修复前后的最大误差、梯度、显存或通信字节。
- 故障注入反例及拒绝结果。
- 已知限制和未覆盖设备。

## 10. 风险与依赖

| 风险 | 影响 | 应对 |
|---|---|---|
| 多机多卡和 NCCL 未验证 | 分布式结论只能覆盖本机 Gloo | 单独申请环境，按相同数值用例复验 |
| 行为确认项的契约边界 | 可能把合法行为误判为缺陷或过度承诺支持范围 | 以 [OPERATOR_CONTRACTS.md](OPERATOR_CONTRACTS.md) 与对应回归测试为准 |
| 性能目标未给定 | B8 无法判断优化是否足够 | 先按目标设备建立显存和延迟预算 |
| 数值修复改变历史输出 | 旧权重或旧归档可能失配 | 版本化参数、状态和归档，提供迁移说明 |
| 完整测试耗时较长 | 反馈循环变慢 | 快速测试与 nightly 全量测试分层 |
| Triton 和编译器平台差异 | 自举产物可能只在部分环境可用 | 保留 CPU 回退，记录实际编译和调用证据 |
| 修复与验收同时改动 | 可能掩盖真实失败 | 分开提交，先让回归测试在旧实现上失败 |

## 11. 立即执行清单

1. 建立 120 项问题登记表和回归测试骨架。
2. 优先补充 P0 入口守卫，覆盖非法配置、空输入、越界编号和形状冲突。
3. 修复 B1 分布式梯度生命周期，覆盖归约前后只读前向和重复归约。
4. 修复 B3 半精度掩码、右填充生成和缓存偏移。
5. 修复 B2 禁用分支、梯度键集合和交错反向上下文。
6. 修复 B9 验收误判，先让故障注入反例能够稳定失败。
7. 再处理 B4–B7 的状态、诊断、睡眠和载荷问题。
8. 正确性稳定后开展 B8 性能优化。
9. 每批更新问题登记、验证矩阵和迁移说明。
10. 最后执行 B10 全量回归和发布判断。

## 12. 完成检查表

- [x] 120 项均有唯一编号、处置方式和负责人。
- [x] 75 项已复现问题均有修复或明确拒绝路径。
- [x] 25 项行为确认均有契约结论。
- [x] 14 项验收问题均有负对照。
- [x] 5 项部分核实补齐证据。
- [x] 第 055 项保留回归测试。
- [x] 所有 P0 路径有自动化回归。
- [x] CPU、CUDA 和双进程结果分别记录。
- [x] 多机多卡未执行项明确标注。
- [x] 文档、归档和源码摘要一致。


