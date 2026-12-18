# 算子问题清单、修复方案与复验记录

2026 年 12 月 12 日至 18 日，以 `d7168a5` 为基线，跟踪 **8 项算子与训练接口问题、5 项验证问题**。修复前的记录来自排查时的开发环境，包含当时尚未提交的实现。修复后使用独立导出的源码复验，源码链接指向对应版本。

**复验结果**　66 项单元测试、16 项冒烟测试、45 项严格自旋自检和五维审计均通过。Lean 基础规格含 57 条定理，加上补充规格共 95 条。文末列出复验命令。

**补查与修复**　[验证缺口与补充复验](OPERATOR_VERIFICATION_GAPS.md)记录了半精度回退的适用范围、P42 全表重算、严格模式的完整性和隔离自检反例。下文的修复结论限于各条列出的条件。

| 条目 | 修复目标 | 复验入口 |
|---|---|---|
| [OP-01](#op-01) | 训练、改写或载入参数后，两条求值路径一致 | [门控及分片回归](../tests/test_operator_numerics.py) |
| [OP-02](#op-02)、[OP-03](#op-03) | 零轴和零偏振时前向、输入梯度及参数梯度有限 | [零点与双侧微扰](../tests/test_operator_numerics.py) |
| [OP-04](#op-04)、[OP-05](#op-05)、[OP-06](#op-06) | 停止门可学习，分区配置有效，五个模块支持 CPU 低精度回退 | [训练接口回归](../tests/test_operator_training.py) |
| [OP-07](#op-07) | 分片归约后可连续更新，与全量模型一致 | [双进程验收](../tests/plugin_acceptance/worker_zero3_gloo.py) |
| [OP-08](#op-08) | 长延迟模型的七组共享参数梯度可重复，且接近主机参照 | [重复反向回归](../tests/test_operator_numerics.py#L349-L390) |
| [V-01](#v-01)、[V-02](#v-02) | 拒绝非有限值、内部异常和被跳过项掩盖的失败 | [自旋手性回归](../tests/test_spin_chirality_cli.py) |
| [V-03](#v-03)、[V-04](#v-04)、[V-05](#v-05) | 区分扰动与导数，增加合成目标负对照，归档能追溯源码和验证方式 | [审计回归](../tests/test_operator_audit.py) |

**兼容性提示**　旧解离算子的每头屏障权重按 `num_compartments=n_heads` 载入。分片训练时，各进程应按相同顺序读取 NumPy 快照。零偏振采用指定回退梯度，接近原点仍可能出现很大的有限梯度。

## Lean 形式化验收

Lean 4.37.1 已检查下列 5 个独立文件中的 **57 条定理**。各文件只导入标准库 `Std`，逐条运行 `#print axioms` 仅见 `propext`、`Quot.sound` 和 `Classical.choice`。

**证明范围**　定理刻画一阶导数、分片更新、判定规则等数学模型。实际张量程序、浮点舍入、子进程、通信和日志解析另由运行测试覆盖。OP-01、OP-03、V-01、V-02、V-04 和 V-05 还可把实测值与归档记录代入 Lean，由内核检查具体样本是否满足验收谓词。

| 条目 | Lean 入口（命名空间 `OperatorGoals`） | 验证目标与适用条件 |
|---|---|---|
| OP-01 | [`OP01.four_probes_iff`](../formal/OperatorConsistency.lean#L55)、[`Acceptance`](../formal/OperatorConsistency.lean#L85) | 固定分支值和局部导数，逐路隔离读数一致等价于混合层对所有样本的结果一致。实测规格另要求逐门改写、优化器更新和载入权重后，输出及两类梯度最大绝对差都在 `1e-10` 内。 |
| OP-02 | [`OP02.zero_axis`、`probe_gradient`、`centered_difference`](../formal/OperatorGeometry.lean#L36-L64) | 在一阶双数模型中，旋转系数满足 `α(0)=1` 时，指定探针的零轴梯度为 `(1,0,0)`。非零步长的中心差分为 `α(h²)`，取极限还需要连续性。 |
| OP-03 | [`OP03.zero_fallback`、`direction_unit`、`squeeze_determinant`](../formal/OperatorGeometry.lean#L95-L142) | 选择原点方向 `(1,0)`、回退梯度为零。给定满足平方关系的正半径及双曲恒等式，证明方向为单位向量、行列式为 1，并验证切向导数。 |
| OP-04 | [`OP04.both_change`、`all_stop`、`stopped_stays`](../formal/OperatorTraining.lean#L30-L96) | 线性门控得分可配平方辅助损失。特征、误差非零且学习率为正时权重和偏置均更新。推理中全部停止则无额外计算，已停止位置保持原值。 |
| OP-05 | [`OP05.Valid`、`every_barrier_used`](../formal/OperatorTraining.lean#L107-L151) | 采用连续等分方案，头数整除宽度，分区数整除头数，三者均为正。证明覆盖所有头且每个分区对都可达。 |
| OP-06 | [`OP06.promoted_conversion`、`restore_iff`、`exact_embedding`](../formal/OperatorTraining.lean#L183-L226) | 给定转换入口支持的类型，证明先升精度可避免 BF16 转换失败，形状一致时恢复目标类型。位串往返证明仅覆盖未经计算的输入。 |
| OP-07 | [`OP07.two_rounds`、`odd_padding`](../formal/OperatorTraining.lean#L272-L299) | 双进程梯度求和、无动量和权重衰减的随机梯度下降。对任意长度，两轮更新逐轮等价于全量更新，奇数长度的补齐位保持为零。 |
| OP-08 | [时滞梯度的三条定理](../formal/OperatorCoverage.lean#L497-L534) | 补充规格证明连续缓冲区地址合法且互不冲突，精确求和对样本排列不变。浮点计算的重复性另在同一设备实测。 |
| V-01 | [`V01.reject_nonfinite`、`order_independent`](../formal/OperatorChecks.lean#L35-L60) | 对已解析的残差，任何非有限值或绝对值达到阈值都触发失败。重排不改变结论和失败项集合。 |
| V-02 | [`V02.partial_skip_cannot_mask`、`internal_error_fails`](../formal/OperatorChecks.lean#L88-L128) | 已执行项失败或内部错误都令退出码为 1。只有普通模式可以跳过允许表中的缺失依赖。 |
| V-03 | [`V03.Acceptance`、`response_is_not_slope`](../formal/OperatorMetrics.lean#L23-L63) | 区分固定扰动量与局部导数。对二次截面证明中心差分公式，用 `t²` 给出响应值 25、原点斜率 0 的反例。 |
| V-04 | [`V04.best_without_second`、`target_changes_contribution`](../formal/OperatorMetrics.lean#L84-L115) | 两列正交特征保持不变，仅改变生成目标的权重就能使删列损失从 `1/2` 变为 0。以此限定合成目标的结论范围。 |
| V-05 | [`V05.complete_iff`、`count_alone_insufficient`](../formal/OperatorChecks.lean#L168-L205) | 给定版本与预期路径，要求版本匹配、路径无遗漏且无重复、结果有记录。归档完整也可能含失败或跳过项。 |

运行[复验脚本](../formal/verify_operator_goals.py)时，默认只检查上述五份规格和每条定理的公理依赖。完整命令另检查[补充规格](../formal/OperatorCoverage.lean)中的 38 条定理及下列 6 组实测断言。所有浮点读数在送入 Lean 前按实际二进制值转为有理数。

| 选项 | 实测核对 |
|---|---|
| `--gates` | 六种参数变更后的门控误差 |
| `--half` | [半精度范围、局部方向导数与反向梯度](OPERATOR_VERIFICATION_GAPS.md#half)，主机与可用显卡分别实测 |
| `--archive` | 源码摘要、模块路径及隔离状态 |
| `--coverage` 配合 `--archive` | 每个路径的自检标记与独立计划一致 |
| `--spin` | 实际执行 P1 至 P45，核对编号及每个有效残差 |
| `--scores` | [独立重算](../formal/operator_scores.py) 14 路四折分差和负对照，指定归档时还会比对第五维数值 |

```powershell
python -B formal/verify_operator_goals.py
python -B formal/verify_operator_goals.py --gates --half --coverage --spin --scores --archive docs/operator_independence_2026-12-18.log
```

亦可在仓库根目录用 PowerShell 逐文件检查五份基础规格，任一文件未通过时立即报错。

```powershell
foreach ($name in 'Consistency', 'Geometry', 'Training', 'Checks', 'Metrics') {
    $file = "formal/Operator$name.lean"
    lean -DwarningAsError=true $file
    if ($LASTEXITCODE -ne 0) { throw "验证失败 $file" }
    Write-Output "通过 $file"
}
```

## 算子与训练接口

<a id="op-01"></a>
### OP-01　训练插件更新门控后，NumPy 仍使用初值

**修复前**　四个门控各有一份 NumPy 初值和一份 PyTorch 参数。两条前向路径与解析反向可能读取不同的权重。

**复现**　每次新建 `HybridPhysicalMoABlock(8)`，输入全 1，形状为 `[1,4,8]`，CPU 双精度。初始输出和输入梯度最大绝对差均为 0。每次仅将一个 PyTorch 门控加 1，对输出求和反传，分别与 NumPy 前向和 `backward_analytical` 对照。

| 单独修改的参数 | 输出最大绝对差 | 输入梯度最大绝对差 |
|---|---:|---:|
| `gate_stage0` | 0.224740 | 0.240157 |
| `gate_stage1` | 0.332058 | 0.360107 |
| `gate_stage3` | 0.190778 | 0.217627 |
| `gate_stage6` | 0.105313 | 0.105313 |

**修复方案**　[统一参数来源](../hybrid_moa_vl_operator_suite/deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py#L1302-L1337)。有 PyTorch 时从当前注册参数读取，分片状态下只取快照。无 PyTorch 时保留纯 NumPy 数组。

**修复后复验**　四次逐门改写、一次随机梯度下降更新、一次载入权重，共六种变更。分别用全 1 和线性变化的上游梯度核对输出、输入梯度及全部 14 组参数梯度。上述双精度样例三类最大绝对差均为 **0**，验收上限为 `1e-10`。

<a id="op-02"></a>
### OP-02　Lindblad 算子的零旋转轴使 PyTorch 反向产生 NaN

**修复前**　[旋转函数](../hybrid_moa_vl_operator_suite/quantum_resource_phasing_operators/quantum_resource_phasing_operators.py#L1194-L1215) 先对轴长平方开方，再计算 `sinc`。取旋转向量 `v=(0,0,0)`、被旋转向量 `r=(0,1,0)`。前向保持 `r`，但输出第三分量对 `v` 的梯度为 `[NaN, NaN, NaN]`。沿第一轴微扰时第三分量为 `sin(vₓ)`，零点梯度应为 `[1,0,0]`。单精度和双精度都能复现。

**修复前影响**　[完整算子](../hybrid_moa_vl_operator_suite/quantum_resource_phasing_operators/quantum_resource_phasing_operators.py#L1432-L1475) 在三轴有效驱动同时为零时也会出现异常。下表中 Triton 的同一用例得到有限梯度，可用于交叉核对。

**修复方案**　对开方的输入先作零点保护，再把零轴的角度置零，保留 `sinc` 极限和叉乘项的一阶导数。

**修复后复验**　单、双精度的探针梯度均为 `[1,0,0]`，双精度中心差分通过。整块对照见下表。

<a id="op-03"></a>
### OP-03　高斯光学算子的零偏振与半精度近零梯度溢出

**修复前**　[方向归一化](../hybrid_moa_vl_operator_suite/vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py#L1819-L1857) 在选择零向量回退值前执行了第二次开方。令 `(sx,sy)=(0,0)`，前向返回 `(1,0)`，对两分量之和求导得到 `[NaN, NaN]`。在[压缩预处理](../hybrid_moa_vl_operator_suite/vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py#L1943-L1959) 中，投影输出 `(sxh_r,syh_r)=(-1e-4,0)` 会恰好抵消横向偏移。该步骤位于两条求解路径的共同入口。

**修复方案**　原点没有唯一方向。两处投影在求方向和相位前统一保护偏移后的坐标，回退时方向为 `(1,0)`、半角为 0，局部梯度为零。仅投影输出为 FP16 时，把回退区扩大到半径严格小于 `2⁻¹⁴`。其他精度只在原点回退。输入和权重为单精度且开启 FP16 自动混合精度时，[驱动投影](../hybrid_moa_vl_operator_suite/vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py#L1911-L1919)保留单精度，避免反向经过半精度写回。

**修复后复验**　[半精度及混合精度的整块测试](../tests/test_operator_numerics.py#L98-L159)覆盖两处偏振投影、抵消点和双侧扰动，36 例的输出、输入梯度及所有参数梯度均有限。双精度在 `(1e-6,0)` 处保留 `1e6` 的横向导数。双精度整块主机示例中，偏移 `1e-6` 时第一项输入梯度约为 `65598.32`。

**Lean 上界**　[回退条件](../formal/OperatorCoverage.lean#L207-L256)要求偏移后为零向量，或投影为 FP16 且半径严格小于 `2⁻¹⁴`。在 FP16 投影的精确算术模型下，[局部上界定理](../formal/OperatorCoverage.lean#L76-L205)证明，对长度至多为 1 的扰动，所选分支的单位方向导数范数至多为 16384，半角相位导数绝对值至多为 8192。在 `(2⁻¹⁴,0)` 沿纵轴扰动时同时达到两个上界。沿纵轴越过阈值时前向方向发生跳变。

**反向传播**　[两路上游梯度](OPERATOR_VERIFICATION_GAPS.md#half-backward)的长度分别不超过 `2047/512` 和 `2047/256` 时，精确算术下的局部反向梯度长度均不超过 65504。分量写回半精度后，向量长度可能略大于对应的精确上界。[写回误差定理](../formal/OperatorCoverage.lean#L258-L353)在横向单位扰动的方向导数和半角梯度各分量误差分别不超过 5 和 3 时，给出长度上界 16394 和 8198。任意损失放大或累加后的梯度仍可能超过半精度上限，详见[公式、反例与逐点核验](OPERATOR_VERIFICATION_GAPS.md#half)。

#### OP-02 与 OP-03 的整块对照

两例均固定 `torch.manual_seed(0)`，输入为双精度全零张量 `[1,1,2]`，损失为输出之和。下表记录零点输入梯度，保留六位小数。三列前向输出均有限。

| 阶段与条件 | CPU · PyTorch | 显卡 · PyTorch | 显卡 · Triton |
|---|---|---|---|
| 修复前 OP-02 | 两项均为 NaN | 两项均为 NaN | `[5.187255, 10.894471]` |
| 修复后 OP-02 | `[5.187255, 10.894471]` | `[5.187255, 10.894471]` | `[5.187255, 10.894471]` |
| 修复前 OP-03 | 两项均为 NaN | 两项均为 NaN | 两项均为 NaN |
| 修复后 OP-03 | `[2.192819, -1.758304]` | `[2.192819, -1.758303]` | `[2.192819, -1.758303]` |

回归测试还覆盖 `offset=±1e-6`。三条路径上输出、输入梯度和参数梯度均有限。显卡上的两种实现按相对、绝对容差各 `1e-9` 比较。

<details>
<summary>展开整块复现代码，可在仓库根目录运行</summary>

```python
import torch
import hybrid_moa_vl_operator_suite as op
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import quantum_resource_phasing_operators as q
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import vacuum_zpe_fluctuation_operators as v

has_triton = q.HAS_TRITON and v.HAS_TRITON

def probe(kind, offset, device, triton):
    torch.manual_seed(0)
    x = torch.zeros(1, 1, 2, dtype=torch.float64, device=device, requires_grad=True)
    with torch.no_grad():
        if kind == "Bloch":
            m = op.LindbladBlochResourceBlock(op.LindbladBlochResourceConfig(d_model=2)).double()
            m.in_proj.bias.zero_()
            m.omega0_z.fill_(offset)
        else:
            m = op.GaussianQuantumOpticsZPEBlock(op.GaussianQuantumOpticsConfig(d_model=2)).double()
            b = m.drive_proj.bias.fill_(0.5)
            b[8], b[9] = -1e-4 + offset, 0
    y, _ = m.to(device)(x, use_triton=triton)
    y.sum().backward()
    print(kind, offset, device, triton, torch.isfinite(y).all().item(), x.grad.flatten().tolist())

for kind in ("Bloch", "Stokes"):
    for offset in (0., 1e-6):
        probe(kind, offset, "cpu", False)
        if torch.cuda.is_available() and has_triton:
            probe(kind, offset, "cuda", False)
            probe(kind, offset, "cuda", True)
```

</details>

<a id="op-04"></a>
### OP-04　异构提议算子的停止门收不到梯度，全部停止后仍重算

**修复前**　[HeterogeneousProposerOp](../hybrid_moa_vl_operator_suite/moa_operators/moa_operators.py#L1599-L1641) 用硬阈值产生布尔掩码。掩码只控制细化增量，切断了损失到停止门的梯度，后续仍调用 `_single_pass`。

**复现**　依次执行 `torch.manual_seed(0)`、`x=torch.randn(1,4,8)`，再用 `MoAOperatorConfig(d_model=8,n_heads=2,d_ffn=16)` 创建算子。对 `m(x).sum()` 反传，`halting_gate` 的权重和偏置梯度均为 `None`，同轮 `refinement_projs[0].weight` 的梯度范数为 `6.675683`。把停止门权重清零、偏置设为 100 后，所有位置均达到停止阈值，默认两轮仍调用两次 `_single_pass`。

**修复方案**　训练时累乘继续细化的概率作为插值权重。默认仍只返回提议张量。需要监督停止门时，可调用 `proposals, loss = m(x, halting_target=target)`，其中 `target` 是形状 `[B,L,1]` 的线性得分目标。辅助项为各轮均方误差，调用方决定加入总损失的权重。推理时使用累积硬掩码，全部停止后提前返回。

**修复后复验**　仅用主任务损失即可更新权重与偏置。得分为 2、目标为 −1 的辅助损失为 9，偏置梯度为 6。四轮配置全部停止时只执行一次初始提议，混合停止时已停止位置逐位保持，其他位置继续细化。

<a id="op-05"></a>
### OP-05　解离算子的分区数配置不生效

**修复前**　[配置](../hybrid_moa_vl_operator_suite/dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py#L46-L64) 暴露 `num_compartments`，但 [DissociativeTraumaNeuroOp](../hybrid_moa_vl_operator_suite/dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py#L997-L1070) 按 `n_heads` 构造屏障和混合各头。只改分区数做消融实验，实际结构保持不变。

**复现**　每次构造前重置 `torch.manual_seed(0)`，设置 `d_model=8`、`n_heads=2`，分区数依次取 1、4、0。用双精度模块处理 `torch.arange(24,dtype=torch.float64).view(1,3,8)/24`。三次均接受配置，屏障均为 `2×2`，输出逐位相同，非对角平均通透率均为 `0.09121267`。

**修复方案**　令 `D` 为宽度、`H` 为头数、`C` 为分区数。三者为正，要求 `H` 整除 `D` 且 `C` 整除 `H`。连续等分各头，通过 `C×C` 屏障混合不同分区中相同位置的头。[NumPy 路径](../hybrid_moa_vl_operator_suite/dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py#L796-L812) 采用同一映射。非对角平均值仅除以非对角元素的数量。

**修复后复验**　上述双头配置取 `C=1` 和 `C=2` 时，屏障分别为 `1×1` 与 `2×2`，前向结果不同，屏障梯度非零，非对角平均通透率分别为 0 与 `0.18242534`。`C=4` 和 `C=0` 均抛出 `ValueError`。四头两分区的手算样例验证了区内对应关系。

**载入旧权重**　旧版每头一分区的权重形状为 `H×H`，请按 `num_compartments=n_heads` 重建算子后载入。默认八头四分区的新屏障为 `4×4`，不会自动合并旧权重。

<a id="op-06"></a>
### OP-06　五个伴随与并行模块在 CPU 上无法接收 BF16 输入

**修复前**　五个模块直接将 BF16 张量转为 NumPy 数组。对每个类 `C`，令 `x=torch.ones(1,4,8,dtype=dt,requires_grad=True)`，执行 `C(8).to(dt)(x).sum().backward()`。单精度均通过，BF16 均在前向报 `TypeError: Got unsupported ScalarType BFloat16`。

**修复方案**　[检查点伴随](../hybrid_moa_vl_operator_suite/adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py#L1843-L1848) 和[序列并行](../hybrid_moa_vl_operator_suite/distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py#L1064-L1069) 在转换前将 BF16 输入、参数、边界值和上游梯度提升为单精度，返回时恢复所需类型。

**修复后复验**　下表为最大绝对差。固定种子 0，输入为 `[-1,1]` 上的 32 个等距点，形状 `[1,4,8]`。将相同的 BF16 权重和输入转为单精度作为参照，损失为输出之和。各模块形状和类型正确，全部结果有限，每个元素均满足 `|差| ≤ 0.002 + 0.01 × |参照值|`。

| 模块 | 输出 | 输入梯度 | 参数梯度 |
|---|---:|---:|---:|
| `CheckpointedAdaptiveStormerVerletModule` | 2.783e-3 | 4.873e-3 | 6.041e-3 |
| `AdaptiveCrankNicolsonIMEX2DModule` | 6.736e-4 | 1.937e-3 | 1.727e-4 |
| `AdaptiveEmbeddedRK21ZPEWaveModule` | 1.936e-3 | 3.809e-3 | 8.096e-4 |
| `AdaptiveDBIGaugeMembraneModule` | 1.785e-3 | 1.922e-3 | 1.556e-2 |
| `DistributedSequenceParallelModule` | 3.680e-3 | 3.859e-3 | 7.444e-3 |

<a id="op-07"></a>
### OP-07　ZeRO-3 默认释放参数后，标准优化器读到全量梯度

**修复前**　[梯度归约与参数释放](../hybrid_moa_vl_operator_suite/deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py#L1665-L1712) 把局部梯度写到 `p.ds_grad_shard`，同时将 `p.data` 恢复为分片，`p.grad` 仍是全量。直接调用绑定在原参数上的 `torch.optim.SGD` 会遇到尺寸冲突。

**复现**　沿用[双进程 Gloo 验收](../tests/plugin_acceptance/worker_zero3_gloo.py#L26-L127) 的模型、种子和输入。在参数分片后创建 `torch.optim.SGD(block.parameters(),lr=0.1)`，反传并调用默认 `reduce_scatter_gradients()`，再调用 `step()`。两个进程的 `s0_omega_raw` 参数、`grad`、`ds_grad_shard` 长度分别为 4、8、4，两端均报 4 与 8 不匹配。

**修复方案**　默认 `reduce_scatter_gradients()` 按进程求和，释放全量参数时令 `p.grad` 指向同形状的局部梯度，可直接调用 `optimizer.step()`。下一次全量反传前清除旧分片梯度。传入 `release_params=False` 时保留全量参数及原始梯度，调用方负责使用返回的分片。NumPy 路径[读取分片快照](../hybrid_moa_vl_operator_suite/deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py#L1621-L1635)时，所有进程必须按同一顺序参与通信。

**修复后复验**　[双进程 Gloo 验收](../tests/plugin_acceptance/README.md)使用不同输入，对照模型全量求和。每进程参数从 60 个元素降至 32 个，14 组参数均有梯度。有效分片与参照的最大差为 0，梯度总和之差为 `1.332e-15`。学习率 `0.01`，无动量和权重衰减。两轮更新前均能用 NumPy 复核，更新后重组参数的最大绝对差均为 `1.735e-18`，补齐位保持为零。此处覆盖 CPU 双进程，未覆盖多卡通信。

<a id="op-08"></a>
### OP-08　长延迟模型的共享参数梯度在相同输入下波动

**复现**　固定输入重复执行显卡反向计算，原实现的 91 个参数梯度分量中有 77 个发生变化，最大绝对差约为 `7.63e-6`。独立运行三次长延迟任务，其中一次超过原有的误差比上限。

**修复方案**　[反向核](../hybrid_moa_vl_operator_suite/corticospinal_chaotic_operators/corticospinal_chaotic_operators.py#L799-L810)按批样本独立写入七组参数梯度。[调用方](../hybrid_moa_vl_operator_suite/corticospinal_chaotic_operators/corticospinal_chaotic_operators.py#L1601-L1619)沿批次维求和，避免不同样本对同一地址执行浮点原子加法。临时存储从 `7 × D` 个累加元素增加至 `7 × B × D` 个，其中 `B` 为批大小，`D` 为通道数。

**修复后复验**　[固定输入测试](../tests/test_operator_numerics.py#L349-L390)比较五次显卡计算，七组梯度逐值一致，并通过主机参照检查。三次独立训练测得的误差比均约为 `0.6897`，低于原阈值 `0.70`。[参数、重复测量与证明边界](OPERATOR_VERIFICATION_GAPS.md#control)另列。

## 自检与审计

V-01、V-02 用受控返回值或异常检查判定逻辑。下列残差由测试注入，不能据此判定 P42 的实际物理计算超差。

<a id="v-01"></a>
### V-01　自旋手性自检可能忽略 NaN，严格模式也会通过

**修复前**　[单项残差汇总](../hybrid_moa_vl_operator_suite/spin_chirality/operator.py#L3799-L3815) 与[命令行汇总](../hybrid_moa_vl_operator_suite/spin_chirality/__main__.py#L21-L86) 直接取最大值。将检查表限制为 P42，让 `_check_ks_omega` 按顺序返回 `{"a": 0.0, "b": float("nan")}`。实测单项最大残差为 0，默认模式与 `--require-full` 均返回 0。仅调整指标顺序就可能改变结论。

**修复方案**　先逐项检验有限性，再取绝对值和最大值。出现非有限残差时按失败处理，并在详细报告中保留项名、指标名和值。后缀为 `_magnitude` 的展示量继续排除在判定外。

**修复后复验**　`NaN`、正无穷和负无穷分别放在首位与末位，两种模式均返回 1。残差恰为 `1e-5` 时也返回 1。

<a id="v-02"></a>
### V-02　一个可选子检查被跳过，会掩盖同项中已执行的失败

**修复前**　[P42](../hybrid_moa_vl_operator_suite/spin_chirality/ks_omega.py#L533-L545) 可在其他指标旁标记 `skipped_no_ks_lanczos`。[总审计](../hybrid_moa_vl_operator_suite/spin_chirality/operator.py#L3765-L3859) 将整项标成跳过，[默认命令行](../hybrid_moa_vl_operator_suite/spin_chirality/__main__.py#L21-L86) 随后排除整项。总审计还会将内部依赖导入异常统一归为可跳过。

**修复方案**　单独记录跳过原因与已执行的残差。允许缺失的依赖按检查项列出。内部错误和未列入允许表的跳过原因均报错。默认模式保留已执行项，严格模式另核对注册表和报告各含一次 P1 至 P45。严格模式拒绝空明细、只有展示量、含跳过标记或异常的条目，并从原始明细重算最大绝对残差。

**可选依赖**　只缺 Triton 时，P13、P45 和 P44 的主机部分仍实际执行。P12、P14 和 P44 的显卡部分准确记录缺少的依赖。详见[独立加载回归](OPERATOR_VERIFICATION_GAPS.md#strict)。

**P42 内部复验**　修正第三个动量标签为 `π/4`。检查扇区、动量、形状和有限性后，逐点比较整张色散表与能隙表。[独立复算](OPERATOR_VERIFICATION_GAPS.md#dispersion)的 30 个色散值最大差为 0，42 个能隙值最大差为 `4.956e-13`。截短、乱序或非有限读数会触发失败。

**修复后复验**　表中每格依次列出默认模式和 `--require-full` 的退出码，0 表示成功，1 表示失败。

| 仅保留 P42 的受控输入 | 修复前 | 修复后 |
|---|---|---|
| `{"residual": 1e-3}` | 1 / 1 | 1 / 1 |
| 同上，另加 `"skipped_no_ks_lanczos": 0.0` | 0 / 1 | 1 / 1 |
| 抛出内部依赖 `p35_required_dependency` 的 `ModuleNotFoundError` | 0 / 1 | 1 / 1 |
| 合法可选项缺失，其余残差为 0 | 0 / 1 | 0 / 1 |

**完整自检发现的 P17 问题**　四维格点在第一次收紧阈值时将核心从 192 个站点扩至 751 个，越过 640 的上限，最终尝试展开 `32768×32768` 复数矩阵，单份占用 16 GiB，导致内存不足。[修复后的分块计算](../hybrid_moa_vl_operator_suite/spin_chirality/lattice4d.py#L257-L368) 按链接谱范数分批纳入弱链接，并在超出上限前显式报错。复验保留 `N=8`、`R=2.5`、初始阈值 `0.18`。两种背景均使用 559 个核心站点，指标区间上下界一致，瞬子与反瞬子指标分别为 −1、+1，γ⁵ 厄米性残差为 0。`N=2` 的两种背景另与直接求谱对照。

<details>
<summary>展开 V-01 和 V-02 的判定复现代码</summary>

```python
from unittest.mock import patch
from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin, __main__ as cli

cases = [
    {"return_value": {"a": 0.0, "b": float("nan")}},
    {"return_value": {"residual": 1e-3}},
    {"return_value": {"residual": 1e-3, "skipped_no_ks_lanczos": 0.0}},
    {"side_effect": ModuleNotFoundError("missing", name="p35_required_dependency")},
]
with patch.object(spin, "_AUDIT_CHECKS", [("P42", "_check_ks_omega")]):
    for case in cases:
        with patch.object(spin, "_check_ks_omega", **case):
            print(cli.main([]), cli.main(["--require-full"]))
```

</details>

### 独立性审计的对照条件

V-03、V-04 使用[原审计的输入和归一化方式](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L771-L788)，NumPy 双精度、随机种子 2026、输入形状 `[8,24,32]`，对象为 14 路独立求值的解析算子。

<a id="v-03"></a>
### V-03　第四维把固定扰动后的输出差标成了导数

**修复前**　[扰动函数](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L218) 给选中的参数加 5，[统计与打印](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L845-L859) 直接取最大绝对输出差。以[第 4 路的 `dv_q`](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L277-L289) 为例，整体加 5 得 `0.08156249`，除以步长得 `0.01631250`。沿同一方向用 `h=1e-5` 和 `1e-6` 做中心差分，两次均得 `0.06333496`。

**修复方案**　保留固定扰动量，输出名称改为“参数扰动 +5 后，各路最大绝对输出差的最小值”。

**修复后复验**　14 个对角项中的最小值为 `8.1562e-02`。非对角项最大值为 0，这是各路独立求值的直接结果，无法据此推断组合模型的交叉导数。

<a id="v-04"></a>
### V-04　第五维用全部候选算子生成目标，无法据此推出实际任务中每路都必需

**修复前**　[四折留一试验](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L863-L912) 用 14 路特征等权求和再加噪声生成目标。删除第 14 路后的分数下降，反映该路对重建这个合成目标的贡献。

**负对照**　保持特征、噪声与四折划分不变，拟合时仍提供全部 14 列。仅在生成目标时把 `true_w[-1]` 改成 0，其余权重仍为 `1/√14`。下表取 ΔR² 为完整模型得分减去删除第 14 路后的得分。

| 生成目标时第 14 路的权重 | 完整模型 R² | 删除第 14 路的 ΔR² |
|---|---:|---:|
| `1/√14` | 0.99972508 | +0.04190906 |
| 0 | 0.99968113 | −0.0000000862 |

**修复方案**　四折试验只报告给定合成目标的特征恢复。保留零权重负对照，按实际符号打印差值。真实任务的删减影响需用独立目标和留出数据另行评估。

**修复后复验**　等权目标移除第 14 路后 `ΔR²=+0.04190906`，负对照得到 `−8.61551986e-08`，满足绝对值小于 `1e-3` 的判据。

<a id="v-05"></a>
### V-05　独立性审计归档无法追溯当前 46 个模块

**修复前**　[清单](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L66-L113) 有 46 个模块。[早期审计日志](operator_independence_audit.log) 记录 15 条通过，[早期标准输出](operator_independence_kernel_stdout.log) 只有 13 条。两者有重叠，缺少可匹配当前源码的摘要，作为历史资料保留。

**修复方案**　[归档校验](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L585-L626) 对算子包中各 Python 文件的相对路径和统一换行后的内容计算 SHA-256。每个路径记录单文件导入或整族导入，实际执行自检时另加 `+self-test`。拒绝版本变化、清单重复、记录遗漏、多余路径、未知验证方式、导入方式与分组不符、失败或跳过。Lean 的 `complete` 允许如实记录失败和跳过，`allPassed` 才表示全部通过。

**执行和归档**　[普通脚本的输出判定](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L557-L583)拒绝显式失败标记和零通过数，对带逐项统计的输出另核对数量。归档按每个路径的执行计划检查 `+self-test`，Lean 的 `matchesPlan` 另以独立清单复验。

**修复后复验**　[时滞基准的重复测量](OPERATOR_VERIFICATION_GAPS.md#control)单独记录了原版波动与修复后的对照结果。[本次归档](operator_independence_2026-12-18.log) 按复验日期命名，源码摘要为 `24e81afed8a4be6e892d53448dec7c3edfc6ef1ca6dbc3217880dc2731940f68`。46 个唯一路径均已核对，未出现跳过、重复或漏项。

| 验证方式 | 路径数 | 覆盖范围 |
|---|---:|---|
| `standalone-import+self-test` | 22 | 单文件导入并执行自检 |
| `family-import+self-test` | 15 | 整族导入并执行相应自检 |
| `family-import` | 9 | 整族导入，不据此判断数值结果 |

这里的“自检”指实际执行模块自检入口或选定检查，覆盖范围因模块而异。例如 `lattice4d` 的隔离检查只测自由核，完整 P17 由严格自旋自检覆盖。[六个自旋模块的隔离自检](../hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L530-L555)逐组解析 14 组输出，空报告、漏组、跳过、非有限值或绝对残差达到 `1e-5` 都会失败。

`--check-log` 只验证源码和隔离记录的一致性。Lean 复验脚本的 `--scores` 另核对第五维，重新计算第二至第四维需运行完整审计。本次 14 路前向与输入梯度样本矩阵均满秩，其非对角绝对余弦最大值分别为 0.5696、0.5803。审计按实际余弦和方差膨胀因子判断是否达标，满秩不能推出严格正交。

## 仓库复验

在仓库根目录运行以下各命令。Windows 下可先设 `$env:PYTHONUTF8='1'`。耗时较长的隔离审计和自旋格点自检宜分开运行。

| 命令 | 本次结果 |
|---|---|
| `python -B -m unittest discover -s tests -p "test_*.py" -v` | 66 项通过，包含[输入及参数梯度差分](../tests/test_operator_gradients.py)和[第五维日志异常对照](../tests/test_operator_audit.py) |
| `python -B tests/check_operator_coverage.py --full-spin` | [四组补充复验](OPERATOR_VERIFICATION_GAPS.md)均通过，未再出现此前的 19 个反例 |
| `python -B tests/check_spin_tables.py` | 30 个色散值、42 个能隙值及动量标签通过 |
| `python -B formal/verify_operator_goals.py --half` | 95 条定理、20 组精确对照、8 组写回误差样本、8 组反向梯度对照和 6 组其他精度对照通过 |
| `python -B tests/plugin_acceptance/worker_zero3_gloo.py` | 双进程两轮通过 |
| `python -B -m hybrid_moa_vl_operator_suite.spin_chirality --require-full` | 45 项通过，跳过 0 项，最大残差 `9.58e-07` |
| `python -B smoke_test.py` | 16 项通过，46 个实现模块均可导入 |
| `python -B hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py` | 五维审计通过 |
| `python -B hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py --check-log docs/operator_independence_2026-12-18.log` | 46 条记录与当前源码一致 |
| `python -B tests/plugin_acceptance/test_nbsc_omega.py` | 8 项通过 |

额外用导入拦截器模拟缺少 PyTorch、Triton 和 SciPy。46 个实现模块全部可在包内导入，纯 NumPy 插件改写门控后输出随之改变，14 组参数梯度均有限。选取受影响的 9 个自检时，默认模式和严格模式分别返回 0 和 1。

环境为 Windows、Python 3.12.10、NumPy 2.5.1、PyTorch 2.14.1+cu132、RTX 5070 Laptop GPU、Triton 3.9.0、Lean 4.37.1。其他模块的历史结果见[验证矩阵](VERIFICATION_MATRIX.md)。
