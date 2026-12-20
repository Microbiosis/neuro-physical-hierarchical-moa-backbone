# 薛定谔 WPDU 算子族完备性审查

2026 年 12 月 19 至 20 日审查 [合并请求 #1](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/pull/1) 的合并提交 [8f7bddb](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/commit/8f7bddb88928341800664e18fbe40547acb8a3bd)，合并前对照为 `d59a65f`。范围包括 5 个实现模块、子包入口、5 份原有测试、15 份 Lean 文件和项目级验证入口。

**合并版的 13 项问题均已修复，CPU 和 CUDA 分别通过 13 项专项检查。** 两处逐通道门控在原始反例中的能量比分别为 1.960198 和 1.783951，修复后均约为 1。全部 5 个新增模块已纳入隔离自检。自动混合精度、块内因果性和抽样梯度仍有[适用范围](#limits)。

**阅读说明**　下文 01 至 13 和带行号的 Python 源码链接记录合并版 `8f7bddb` 的行为。[修复与复验](#repair)列出本次处理、对照结果和主分支的验收命令。

## 合并版检查结果

| 证据 | 实测 | 适用范围 |
|---|---|---|
| 原有 5 份测试 | pytest 收集到 22 项，全部通过。另单独运行 5 项符号及数值检查，全部通过 | 5 份文件都没有直接运行 PyTorch 实现。项目原有的 unittest 发现命令从这 5 份文件中收集到 0 项 |
| 仓库测试 | `107 passed, 235 subtests passed`，其中含本次新增的 9 项 | 运行 `tests` 下的 pytest 发现集。下方专项检查需要单独运行 |
| 冒烟检查 | 16/16 项通过，主包导出 520 个名称 | 实际隔离清单为 46/51，漏掉本族 5 个文件，见 02 |
| [新增运行测试](../tests/test_wpdu_runtime.py) | 9 项全部通过 | 两种复数表示、外势、中心差分、替代梯度、状态传递、图文训练、整块因果、Kraus 完备关系、SNN–LNN 和几何对照 |
| [专项反例](../tests/check_wpdu_completeness.py) | CPU 与 CUDA 两次运行均为 12 项断言失败、1 项运行异常 | 以下 13 项检查，前两项为相同的主机环境检查。其余 11 项在各自设备运行。失败退出是实际验收结果 |
| 单独导入 | 临时目录只复制本族 6 个 Python 文件，在 SciPy 可用、有或无 PyTorch 两种情况下，5 个实现模块均可导入，子包 75 个公开名称均可解析 | 屏蔽 SciPy 后结果不同，见 01 |
| [原有 Lean 证明链](lean/schrodinger_wpdu) | 15 个文件编译通过，逐条核对 158 条定理和 9 条引理 | 仅用到 `propext`、`Classical.choice`、`Quot.sound`。定理成立还需检查程序是否满足其前提 |
| [补充 Lean 模型](../formal/WPDUAudit.lean) | 7 条定理通过 | 有理数上的 4 条反例或对照，另有 3 条修复目标，覆盖逐块投影、任意前缀的能量界及去掉偏移后的归一化。与原证明链分开计数 |

**统计口径**　以下反例足以否定无条件保证。通过数值测试只说明所列场景中未再观察到问题。下文能量为平方范数，能量比为输出平方范数除以输入平方范数。只对非零输入计算该比值。对零输入直接比较输出范数。不同测试组覆盖范围交叉，不能相加得到覆盖率。

## 原有证明覆盖到了哪一步

按主要主题将原目录中的 15 个文件分组，每份只计一次。167 是定理与引理的声明数，包含代数辅助引理，如加法和乘法恒等式。没有对所有浮点输入或整个训练实现进行端到端证明。

| 主题 | Lean 文件与声明数 | 能从证明推出的结论及仍需检查的条件 |
|---|---|---|
| 波演化与互补性 | [基础代数](lean/schrodinger_wpdu/SchrodingerWPDUProofs.lean)、[矩阵结论](lean/schrodinger_wpdu/SchrodingerWPDUMathlib.lean)、[误差界](lean/schrodinger_wpdu/NonIdealizedErrorBounds.lean)、[连续演化](lean/schrodinger_wpdu/PhysicalAxiomsCalculus.lean)，共 55 条 | 精确相位旋转与 Cayley 变换可保持范数。检查 07 专门验证迹为 1 的前提。有限步双随机归一化存在误差，硬阈值在跳变点没有经典导数 |
| 交插与检索 | [两条路径](lean/schrodinger_wpdu/PathABFeasibility.lean)、[寻址界](lean/schrodinger_wpdu/SpectralAddressingBounds.lean)、[分块因果](lean/schrodinger_wpdu/HybridInterleavedFeasibility.lean)、[低秩变换与多层界](lean/schrodinger_wpdu/ThreeSolutionsVerification.lean)，共 40 条 | 分块因果可以复合，非扩张还要求正确的门控假设。检查 03 和 04 分别核对门值和实际候选集合 |
| 四阶段协同 | [精确传播](lean/schrodinger_wpdu/ExactRemediationsVerification.lean)、[通道与随机轨迹](lean/schrodinger_wpdu/AdvancedMathToolsAnalysis.lean)、[复合过程](lean/schrodinger_wpdu/CompositionalSynergyVerification.lean)，共 37 条 | 保迹、系综平均和波函数能量界是不同命题。检查 05、06 分别核对模式分派和末端门控。抽样后的非线性门控不能直接套用系综等式 |
| 脉冲和液态网络 | [切换稳定性](lean/schrodinger_wpdu/SNNLNNHybridStability.lean)，共 12 条 | 状态有界和静默收缩可以分别证明。检查 09、10 还需核对实际整层读出与跳过运算的承诺 |
| 几何诊断 | [度量几何](lean/schrodinger_wpdu/RiemannianMSAGeometry.lean)、[定义前提](lean/schrodinger_wpdu/RiemannianMSAOriAxioms.lean)、[退化情形](lean/schrodinger_wpdu/RiemannianMSAThryRemedies.lean)，共 23 条 | 复数等距映射要求同时计入实部、虚部。正定性、公共支撑和正则项也影响结果。检查 08 固定同一组参数比较实现 |

## 合并版阻断项

### 01　缺少 SciPy 时主包导入回归

在相同解释器中分别导出合并前后的源文件，先只屏蔽 SciPy，再同时屏蔽 SciPy、PyTorch 和 Triton。两种环境中，合并前均可导入主包，合并后均在[诊断模块第 29 行](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/riemannian_msa_diagnostics.py#L29)失败。[子包初始化](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/__init__.py#L37)会加载该模块，影响使用其他算子的调用方。

建议把 SciPy 依赖移到实际求广义特征值的函数内，或实现数值等价的回退。验收时在新进程分别导入主包、WPDU 配置和纯 NumPy 接口，同时用可解的广义特征值例子检查谱比距离。缺失依赖模拟在导入系统查找 `scipy` 时抛出带正确模块名的异常，避免错误触发已有的 `scipy.sparse` 损坏安装检查。

### 03、06　两处逐通道门控都能放大能量

| 检查 | 实际输入和参数 | 结果与证明边界 |
|---|---|---|
| 03 [混合交插](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/hybrid_interleaved_operator.py#L475-L483) | 输入 `(1, 0)`，幺正支路为恒等映射，读出支路交换两轴，门值 `(0.01, 0.99)` | 两支各自能量都不超过 1，NumPy 和 PyTorch 的输出能量均为 **1.960198**。[单层定理](lean/schrodinger_wpdu/HybridInterleavedFeasibility.lean#L215-L221)假定所有坐标共享一个门值，[多层定理](lean/schrodinger_wpdu/ThreeSolutionsVerification.lean#L249-L258)也仅按层改变门值 |
| 06 [四阶段协同](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py#L1059-L1074) | 输入 `(2, 0)`，一个 Kraus 算子交换两轴，蝶形混合的对数权重取 30 | NumPy 和 PyTorch 的能量比均为 **1.783951**。[多层能量定理](lean/schrodinger_wpdu/CompositionalSynergyVerification.lean#L195-L204)把每层非扩张列为前提。通道保迹不能推出门控后的向量也非扩张 |

两组结果均由实际前向计算得到。[有理数证明](../formal/WPDUAudit.lean#L17-L46)保留了 03 中的分母修正。修复方案可以采用每个独立守恒块共享一个门值，或为逐通道混合另加能量约束。选择后必须同时复测分块边界的因果性，不能用依赖未来输入的整序列缩放来掩盖放大。

### 05　PyTorch 层忽略三种耗散分支

[配置](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py#L84-L92)允许四种模式。[NumPy 路径](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py#L771-L812)按模式分支，[PyTorch 路径](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py#L1007-L1010)始终只用第一个 Kraus 算子。用相同参数和只有一种轨迹的交换矩阵排除抽样差异。

| 模式 | NumPy 能量比 | PyTorch 能量比 | 输出最大绝对差 |
|---|---:|---:|---:|
| kraus | 1.783951 | 1.783951 | 0 |
| mcwf | 1.783951 | 1.783951 | 0 |
| lindblad | 0.976704 | 1.783951 | 1.888889 |
| stinespring | 1.000000 | 1.783951 | 1.888889 |

前两行相同是本例的设计。多算子时还需逐项验证概率、轨迹归一化及系综平均。建议先明确波函数输出与密度矩阵输出的区别，对未实现的模式显式报错。用退相干率变化、两个以上 Kraus 算子和固定随机源做进一步验收。

## 合并版其余检查及验收条件

| 编号 | 可复现现象 | 建议与复验 |
|---|---|---|
| 02 | [冒烟清单](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/smoke_test.py#L45-L94)和[隔离清单](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py#L66-L118)均为 46 个模块。目录实际有 51 个实现模块，漏列本族全部 5 个 | 按同族依赖隔离导入，对每个实现分配自检并核对实际执行记录。第二至第五维仍限于原有 14 路解析算子，扩展前需定义等价比较接口 |
| 04 | [NumPy 按能量选候选](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/hybrid_interleaved_operator.py#L217-L232)，[PyTorch 按综合得分选候选](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/hybrid_interleaved_operator.py#L401-L427)。输入 `[2, −1]`，查询、键、值均为恒等变换，取一个候选，末位置结果约为 `+1` 与 `−1` | 统一候选集合、偏置和归一化定义。比较候选索引与输出，并检查同分和掩码边界 |
| 07 | [互补损失](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/schrodinger_wpdu_operators.py#L470-L487)直接给平方范数加 `1e-6`。两位置单通道纯态的振幅均为 `1e-3` 时，迹为 `2/3`，指标为 `4/9`，偏离纯态应有的 1 | [原定理](lean/schrodinger_wpdu/SchrodingerWPDUMathlib.lean#L258-L266)要求迹为 1。区分零向量和非零归一化，对整体缩放复测，并约定零向量与单位置的语义。[精确反例](../formal/WPDUAudit.lean#L48-L65) |
| 08 | [PyTorch 拉回度量](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/riemannian_msa_diagnostics.py#L605-L620)对实输入、复输出 `f(x)=i x` 得到零矩阵，[NumPy](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/riemannian_msa_diagnostics.py#L100-L109)得到单位阵 | 分别对实部、虚部求雅可比后合并，或明确拒绝复输出。NumPy 和 PyTorch 均关闭对角正则化，与解析单位阵和数值差分交叉核对 |
| 09 | [SNN–LNN 实际融合](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py#L570-L601)把分母取成两个内部状态能量的最大值。将势场偏置设为 1、导通偏置设为 0，六步全零输入的输出范数为 `0.0677884`，报告比值为 `0.534447` | 区分状态有界、融合相对两支不放大、整层相对输入非扩张。[定理](lean/schrodinger_wpdu/SNNLNNHybridStability.lean#L388-L401)要求支路收缩，[NumPy 堆叠](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py#L424-L456)采用缩放双曲正切替代实际递推。应对真实堆叠单独验收 |
| 10 | [静默更新](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py#L486-L495)中硬门全部关闭，六个时间步仍执行六次导通投影 | 若承诺跳过稠密计算，验证无事件时调用次数为零，同时保持静默衰减和诊断量的语义 |
| 11 | [协同层](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py#L1083)及 [SNN–LNN 层](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py#L601)把双随机误差固定填为 0。注入 NaN 后输出非有限，报告仍为 0 | 计算实际残差，或标记未测。故障注入只检验报告是否可信，不代表普通输入一定会产生 NaN |
| 12 | 训练态的 [SchrodingerOutput](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/schrodinger_wpdu_operators.py#L252-L254) 和 [WPDUBlockOutput](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/schrodinger_wpdu_operators.py#L273-L275) 调用 `to_dict()` 时深拷贝非叶张量抛出运行异常 | 用浅层字段映射，验证张量对象及梯度链保留 |
| 13 | [图像分块与重建](https://github.com/Microbiosis/neuro-physical-hierarchical-moa-backbone/blob/8f7bddb88928341800664e18fbe40547acb8a3bd/hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/schrodinger_wpdu_operators.py#L1110-L1145)使用 2×2 分块时，5×7 输入静默缩成 4×6 | 明确选择拒绝非整块输入，或先补齐再裁回原尺寸。若产品需要裁剪，必须显式约定输出区域 |

## 合并版运行边界

- **因果性**　逐块测试在整块边界扰动未来，且反向检查了未来输入的梯度。块内的幺正混合允许双向作用，不能据此声称逐位置自回归。合并版的稀疏读出构造完整得分和掩码矩阵。修复后先计算前缀候选，再对候选计算得分。
- **自动混合精度**　额外用形状 `[2,5,4]` 的 FP32 输入和权重测试 `SchrodingerWPDUBlock`。CPU 的实虚双通道表示在 FP16、BF16 自动混合精度下可前反向。CPU 原生复数和 CUDA 的两种表示均在该输入的 FP16、BF16 自动混合精度下报错。错误涉及复数构造、类型支持和半精度 FFT 的长度约束。此为额外兼容性探测，未列入上面 13 项。
- **归档**　12 月 18 日归档摘要前缀为 `24e81afed8a4`，合并前已为 `8f644ec5a613`，合并后为 `93e97146a793`。旧归档无法验证合并版。该差异在本次合并前已经存在。
- **测试入口**　在没有设置项目 `PYTHONPATH` 时，直接运行 `python -B tests/test_hybrid_interleaved_operator.py` 找不到主包，用仓库根目录下的 `python -m pytest` 可运行。独立的 5 项符号检查使用 `verify_theorem_*` 命名，需另行运行。
- **配置和接口**　当前 PyTorch 环境可通过主包访问 `HybridInterleavedBlock`、`CompositionalSynergyBlock`、`SNNLNNHybridBlock` 和 `PullbackMSADiagnostic`。WPDU 子包的公开清单没有重新导出这四个类，也可从对应实现模块导入。可选依赖改变可用名称集合。
- **指标定义域**　公共子空间函数要求两个半正定矩阵。超出定义域的 `diag(1, -1)` 与自身比较会得到距离 0，不能据此认为输入合法。PyTorch 的批量几何诊断收到形状为 `(0, 2)` 的空点集时返回 NaN。调用方应保证点集非空、矩阵有限且满足正定性前提。这些额外边界不计入 13 项验收。

## 对照与复现

在仓库根目录执行，运行环境为 Python 3.12、NumPy、SciPy、SymPy、PyTorch 2.14.1 和 pytest。使用 CUDA 的命令需要可用显卡。当前版本的专项检查应全部通过。要复现原版失败，可在 `8f7bddb` 的独立检出目录中复制本次新增的 [运行测试](../tests/test_wpdu_runtime.py) 和 [专项检查](../tests/check_wpdu_completeness.py) 到 `tests/` 下再执行。该版本预期有 12 项断言失败、1 项运行异常。

```powershell
python -B -m pytest -p no:cacheprovider -q --disable-warnings tests
python -B smoke_test.py
python -B tests/test_schrodinger_wpdu_formal.py
python -B tests/check_wpdu_completeness.py --device cpu
python -B tests/check_wpdu_completeness.py --device cuda
```

Lean 复验使用 Lean 4.37.0 和 Mathlib v4.37.0（`b19a33db3379`）。[验证脚本](../formal/verify_wpdu.py)按依赖顺序编译，开启警告即错误，并逐条执行 `#print axioms`。临时编译产物不会写入仓库。补充模型可单独执行 `python -B formal/verify_wpdu.py --audit-only`，只需 Lean 标准库。完整模式也会核对这 7 条定理。

以下命令从本仓库根目录开始。若已有这个版本的 Mathlib，可直接指定 `$mathlib`，跳过下载。请确认 `lake env lean --version` 输出 4.37.0。

```powershell
$repo = (Get-Location).Path
$mathlib = Join-Path $env:TEMP "wpdu-mathlib-v4.37.0"
if (-not (Test-Path -LiteralPath $mathlib)) {
    git clone --depth 1 --branch v4.37.0 https://github.com/leanprover-community/mathlib4.git $mathlib
}
$imports = python -B formal/verify_wpdu.py --imports
Push-Location -LiteralPath $mathlib
try {
    lake env lean --version
    lake exe cache get @imports
    lake env python -B "$repo/formal/verify_wpdu.py"
} finally {
    Pop-Location
}
```

<a id="repair"></a>
## 修复与复验

修复已应用到主分支。合并版和修复版使用相同的 13 项检查，在同一环境下分别启动 CPU 和 CUDA 进程。前两项是主机依赖与清单检查。

| 编号 | 采取的处理 | 修复版实测 |
|---|---|---|
| 01、02 | 对称广义特征值问题先做 Cholesky 分解，再用两次线性求解化为标准问题。把 5 个实现文件按子包纳入隔离和逐项自检 | 屏蔽 PyTorch、Triton、SciPy 后 51 个实现模块均能导入，WPDU 子包 75 个公开名称均可解析。冒烟 16/16，其中 51/51 通过隔离导入 |
| 03、04 | 在每个块内单独按输入范数限制混合结果。按前缀能量选候选，能量相同保留较早位置，再计算相位相关性及对数偏置 | 原 03 能量比从 1.960198 降至 1，04 末位置两端均为 0.9999995。新增并列、全零前缀、候选数超过长度、非整块尾部和未来梯度检查 |
| 05、06 | 按配置执行四种通道。Kraus 模式用全部算子计算密度矩阵，波函数读出保留首个分支。MCWF 按 Born 权重抽取轨迹。逐通道门控后按本位置混合态范数限制输出 | 原 06 能量比从 1.783951 降至 1。05 中 kraus、mcwf、lindblad、stinespring 两端能量比分别约为 1、1、0.976704、1。另在两个设备各用 8,192 条非零轨迹检验抽样系综，比较的是门控前的通道 |
| 07、08 | 每个非零通道先消除共同振幅，再单独归一化，等权平均有效通道。复输出将实部、虚部一起送入雅可比计算 | 幅值 `1e-3` 的纯态指标恢复为 1，加入零通道和极端振幅仍有有限梯度。`x ↦ i x` 的拉回度量恢复为单位阵 |
| 09、10 | 对每个样本按时间顺序累计可用能量，超限时缩放可见输出，内部状态不变。硬门静默样本跳过两次投影 | 09 原例零输入的输出范数降至 0。10 六步全静默时投影调用数从 6 降至 0。混合批次与四层逐前缀能量检查通过 |
| 11 | 实测各蝶形因子以及三阶混合矩阵的行列和与非负性残差，遇到非有限值明确拒绝 | 人为把三阶置换基每项增加 0.1，报告误差 0.3。两个模块均覆盖 NaN 注入。局部因子误差不能代替浮点矩阵连乘的整体误差 |
| 12、13 | 输出对象转浅层字段映射，保留张量身份。明确拒绝不完整分块，拒绝空序列和跨批次状态广播 | 两类输出均能从字典中的张量反传。5×7 输入配 2×2 分块时明确抛出 `ValueError`，整块图文重建与训练通过 |

<a id="limits"></a>
### 使用范围

- `mcwf` 是配置默认模式。修复后实际抽样，重复执行时需要管理随机种子。梯度沿抽中的分支传播，未证明离散抽样的梯度估计无偏。非随机模式的密度矩阵按样本返回，标量诊断取批次中最小的迹与最小特征值。平均波函数为零时保留零矩阵。
- 块内投影和按时间前缀结算是本次选择的能量约束，可能改变已训练模型的结果。能量非扩张仅相对零点而言，不能由此推出任意两输入之间的距离不扩大。零态及单位置的互补指标约定为零。
- 7 条新增定理是有理数模型。`projected_energy_bound` 证明按范数投影后不超限，`prefix_budget` 证明任意前缀的总支出不超过输入总和加初始余额，`trace_unshifted` 证明非零归一化的迹恢复为 1。浮点舍入、自动微分、随机分布与实际程序的对应关系另由运行测试检查。
- **混合精度**　副本中保持模块参数为 FP32，在外部自动混合精度环境中单独对 `SchrodingerWPDUBlock` 关闭自动转换并传入 FP32 张量。CPU/CUDA、FP16/BF16 环境、两种复数表示共 8 组，在 `[2,5,4]` 样本上输出和输入梯度均有限。未验证直接将模型参数转换为半精度的情形。可按以下方式隔离该模块。

```python
with torch.autocast(device_type=x.device.type, enabled=False):
    result = block(x.float())
```

### 验收结果与复验命令

本次修复包含 5 个实现模块、隔离审计与冒烟入口、回归测试、模块清单和 [12 月 20 日审计日志](operator_independence_2026-12-20.log)。原始历史日志保留。

| 验收项 | 合并版加审查文件 | 修复版 |
|---|---|---|
| 相同 13 项检查 | CPU、CUDA 各 12 项失败、1 项异常 | 两端各 13/13 通过 |
| 仓库 pytest | 107 项通过，235 个子测试通过 | 123 项通过，244 个子测试通过。增加的 16 项来自 5 个原本未收集的符号检查和 11 个新增回归 |
| 冒烟检查 | 16/16，含 46 项导入 | 16/16，含 51 项导入 |
| 独立性审计 | 旧归档与源码摘要不符，清单漏掉 WPDU | 五维判据通过。第一维 51 条记录，42 项自检、9 项仅导入，WPDU 的 5 个文件均实际执行自检。后四维仍只覆盖原有 14 路解析算子 |

补丁在新的合并版副本完成正向应用和反向预检。逐个核对 16 个变更文件与整个算子包的 Python 文件，得到与受测副本一致的内容，核对时统一了换行符。新归档的源码摘要为 `60785a8e03cc31869db6c9fa6e41e20e586e25373bfba20cfe79e5335e1d9ef8`。

**归档反向检查**　对 WPDU 的 5 条记录逐一执行删除、重复、去掉自检标记、误标为单文件隔离、写入失败状态、替换为未知路径这 6 种修改，再单独修改源码摘要。真实归档通过，31 份错误副本均被拒绝。检查使用内存中的记录，未改变归档原件。

**新检出副本的复验记录**　重新应用补丁后，隔离归档匹配，两种设备各通过 13 项检查。将多组检查并行运行时，另一次专项测试出现 CUDA 内存分配错误及 CPU 后端错误，报告 11 项失败。两项耗时自检也未生成退出码。改为串行运行同一组 7 份 WPDU 测试文件后，47 项测试和 25 个子测试全部通过。未修改源文件或误差阈值。该结果不能用于推断多任务同时运行时的资源需求。

以下命令在当前仓库根目录依次执行。用 [归档反向检查脚本](../tests/check_wpdu_archive.py) 可以重做 31 项错误记录检查。

```powershell
python -B tests/check_wpdu_archive.py
python -B formal/verify_wpdu.py --audit-only
python -B tests/check_wpdu_completeness.py --device cpu
python -B tests/check_wpdu_completeness.py --device cuda
python -B -m pytest -p no:cacheprovider -q --disable-warnings tests
python -B smoke_test.py
python -B hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py --check-log docs/operator_independence_2026-12-20.log
python -B formal/verify_operator_goals.py --coverage --gates --half --scores --spin --archive docs/operator_independence_2026-12-20.log
python -B tests/check_operator_coverage.py --full-spin
```

`--check-log` 只校验归档。重新执行五维审计时去掉 `--check-log` 和后面的路径。

### 与主项目已有验证的关系

新副本应用补丁后，主项目在 Lean 4.37.1 下通过 95 条定理和 6 组实测断言。P1 至 P45 的真实运行共得到 298 个残差。半精度部分在 CPU 和 CUDA 上取得 20 组精确对照、8 组写回误差样本、8 组反向梯度对照和 6 组其他精度对照。该组检查与前文 WPDU 的 167 条原有声明和 7 条补充定理独立计数。

主项目的 `--half` 针对光学算子的半精度偏振回退。按[分支定义](../formal/OperatorCoverage.lean#L28-L49)，半径小于 `1/16384` 时取固定方向和零切向量，等于阈值时进入正常分支。[单位方向与半角相位的局部导数上界](../formal/OperatorCoverage.lean#L173-L204)分别为输入扰动范数的 16384 倍和 8192 倍。[阈值处可能跳变](../formal/OperatorCoverage.lean#L69-L76)，上述分支内的界不能保证跨过阈值连续，也不能保证任意上游梯度都可写回半精度。这一结论不覆盖 WPDU 的混合精度傅里叶变换。

P42 的[内部检查](../hybrid_moa_vl_operator_suite/spin_chirality/ks_omega.py)会核对动量网格、6×5 个色散值和 7×6 个能隙值。严格模式还要拒绝漏项、重复项、无有效残差和非有限残差，详见[历史缺口和复验条件](OPERATOR_VERIFICATION_GAPS.md#dispersion)。这些项目用于确认新模块接入后原有检查仍有效，未计入 WPDU 的 167 条声明。

串行运行 `tests/check_operator_coverage.py --full-spin` 再次得到 45 项真实自检、298 个残差。半精度梯度、严格自检、隔离方式和子进程结果判定四组检查全部通过。删除 P42，或者把结果替换为空字典、仅含幅度的字典、达到阈值的残差或 NaN 时，严格模式均拒绝通过。
