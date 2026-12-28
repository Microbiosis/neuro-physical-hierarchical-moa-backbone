# 算子行为契约

本文记录 120 项存量问题中需要明确支持范围的行为确认项。契约测试位于
[tests/test_b10_contract_regressions.py](../tests/test_b10_contract_regressions.py)。
这些结论只覆盖所列接口和配置，不把未测试的硬件、精度或分布式拓扑视为已支持。

## 参数、分片与封装

### 010　ZeRO 分片状态不是完整检查点

`DeepSpeedZeROCompatibleWrapper` 在 `PARTITIONED` 状态下暴露的是本地参数分片。
分片 `state_dict` 不能直接载入完整模型；保存完整检查点前必须调用
`all_gather_parameters()`，或使用 `gather_params_numpy()` 聚合所有分片。
回归测试验证分片载入失败、聚合后可以载入。

### 011　普通前向是本地计算

`MegatronSequenceParallelPlugin.forward()` 只调用本地 block，不启动 P2P 或梯度归约。
跨秩序列并行必须显式使用 `forward_distributed_step()`；普通前向与分布式接口的
输出不同是接口分工，不是静默错误。

### 026　`to_torch()` 返回快照，`forward(torch)` 是便捷转换

`UnifiedPhysicalWaveDynamicsLayer`、`UnifiedHighOrderPhysicsMegakernelLayer` 和
`DistributedSequenceParallelEngine` 的 `to_torch()` 都创建并返回新的模块快照。
后续修改原 NumPy 状态不会反向更新已返回模块；反过来，修改已返回模块也不会改变
原封装对象。需要持久训练模块时应显式保留 `to_torch()` 的返回值。

## 语言模型与混合算子

### 032　共享词嵌入只保留一份参数

`tie_embeddings=True` 时，`LLMHierarchyOperator.head.weight` 与
`embedding.weight` 是同一个 `nn.Parameter`。输入嵌入和输出头的梯度累加到同一参数，
不再保留无梯度的额外词表参数。NumPy 参考路径继续返回共享权重及其合并梯度。

### 034　RoPE 频率是结构常量，`omega` 才是可训练参数

`_inv_freq_torch()` 生成的频率由 `rope_base` 和 `head_dim` 决定，是确定性缓存，
不要求梯度。改变 `rope_base` 会改变输出；需要学习旋转频率时使用
`RMSNormPositionOp(positional=True).omega`。

### 040　关闭自适应停止时停止门故意不参与计算

`enable_adaptive_halting=False` 时，`halting_gate` 不进入前向图，因此其权重和偏置
无梯度是预期行为。主任务的输入投影和细化投影仍应获得梯度。需要训练停止门时必须
启用自适应停止，并可传入 `halting_target` 获取辅助损失。

### 042　底层 Triton 启动器不连接自动求导图

`launch_fused_cross_modal_vl_bilinear_triton()` 和
`launch_persistent_moa_megakernel_triton()` 是原始核启动接口，输出 `requires_grad=False`。
调用方应使用模块级 `autograd.Function` 包装，或显式调用对应的反向启动器；不能对
原始启动器的输出直接执行 `backward()`。

## 自举、世界模型与组合通道

### 044　源码相同不是自举成功证据

两阶段生成相同 C 源码只说明固定点源码一致。自举验收还必须核对第二阶段产物被实际
调用，以及前向/反向数值漂移和原生二进制固定点。AST 回退路径使用
`ast_fixed_point_match`，原生路径使用 `binary_fixed_point_match`。

### 057　世界模型中的无梯度参数由布局和状态入口决定

双层 `MultimodalSchrodingerWorldModel` 中，第一层没有 `psi_prev`，所以第一层视觉/
文本 `state_carry_gate` 不参与计算；第二层接收前一层状态，门控应获得梯度。文本分支
是 1D 布局，`raw_mass_y` 不进入动能项；视觉分支是 2D 布局，`raw_mass_y` 应获得梯度。

### 059　默认 MCWF 堆栈共享一个持续推进的随机源

`compositional_synergy_stack_np()` 在未显式传入 `rng` 时创建一个随机源，并让所有层
持续使用该随机源。显式传入 `rng` 时保持调用方控制。每层重新创建同种子随机源会导致
跨层重复抽样，已由回归测试禁止。

### 060　零均值波函数的密度矩阵迹可以为零

Stinespring 密度诊断使用各位置平均波函数构造纯态密度矩阵。等幅反相输入的平均波函数
为零，因此密度矩阵为零矩阵、迹为零；同相输入归一化后迹为一。这是平均态诊断的定义，
不代表波函数分支能量丢失；Stinespring 波函数分支保持输入不变。

### 061　Stinespring 分支相同，门值只改变凸组合概率

Stinespring 无损 dilation 的系统波函数分支与混合前分支相同，因此 Stage 4 凸组合的
输出在数学上不随门值改变；改变 `mollifier_beta` 会改变 `gate_prob`，但分支输出保持一致。
需要产生分支差异时应选择 Kraus、MCWF 或 Lindblad 模式。

## 记忆槽与谱系初始槽位

### 074　CA3 记忆槽逐值保留原始样本

`HippocampalCA3Engram.observe_wake_batch()` 在槽位充足时直接把输入样本写入对应槽位均值
`means[:n]`，不附加扰动或压缩。写入 5 条样本至 8 槽位后可逐值还原原样本（误差为 0）。

### 086　谱系世界初始化至少启用 5 个活动槽位

`viral_lineage.initial_world(pool_size=...)` 在 `pool_size` 小于等于 5（如 1、2、5）时
默认播种 5 个活动槽位；`pool_size` 大于 5（如 8）时启用 `pool_size` 个槽位。
